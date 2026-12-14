import os
import gc
import sys
import time
import random
import logging
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torch.amp import autocast, GradScaler
import timm
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix
)

BASELINE_CNN_F1_MACRO = 0.97328

PROJ_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJ_ROOT / "Dataset_Split"
CHECKPOINT_DIR = PROJ_ROOT / "checkpoints_benchmark"
LOG_FILE = PROJ_ROOT / "logs" / "benchmark_log.txt"
RESULTS_FILE = PROJ_ROOT / "results" / "transformer_benchmark_results.xlsx"
REPORT_FILE = PROJ_ROOT / "logs" / "relatorio_final_transformers.txt"
PARTIAL_FILE = PROJ_ROOT / "results" / "partial_results.pkl"

for _dir in (CHECKPOINT_DIR, LOG_FILE.parent, RESULTS_FILE.parent,
             REPORT_FILE.parent, PARTIAL_FILE.parent):
    _dir.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_EPOCHS = 12
LR_HEAD = 1e-3
WEIGHT_DECAY = 0.01
BATCH_SIZE_DEFAULT = 32
BATCH_SIZE_FALLBACK = 16
GRAD_ACCUM_FALLBACK = 2
NUM_WORKERS = 4

ORIGINAL_MODEL_NAMES = [
    "deit3_small_patch16_224.fb_in22k_ft_in1k",
    "swin_tiny_patch4_window7_224",
    "cvt_13",
    "pit_s_224",
    "levit_192",
    "coatnet_0_rw_224",
    "convnext_tiny",
    "vit_base_patch16_224.augreg_in21k_ft_in1k",
]

FALLBACK_MAP = {
    "cvt_13": "crossvit_15_240.in1k",
}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def resolve_model_name(name):
    if timm.is_model(name):
        return name
    keyword = name.split("_")[0]
    candidates = timm.list_models(f"*{keyword}*", pretrained=True)
    if candidates:
        chosen = candidates[0]
        logger.warning(f"Modelo '{name}' nao encontrado. Substituindo por '{chosen}'")
        return chosen
    if name in FALLBACK_MAP:
        fb = FALLBACK_MAP[name]
        logger.warning(f"Modelo '{name}' nao encontrado (keyword='{keyword}' sem matches). Usando fallback manual '{fb}'")
        return resolve_model_name(fb)
    raise ValueError(f"Modelo '{name}' nao encontrado e nenhum fallback disponivel.")


def get_transforms(model, train=False):
    data_cfg = timm.data.resolve_model_data_config(model)
    logger.info(f"  Data config: input_size={data_cfg.get('input_size')}, "
                f"mean={data_cfg.get('mean')}, std={data_cfg.get('std')}")
    if train:
        transform = timm.data.create_transform(
            **data_cfg,
            is_training=True,
            auto_augment=None,
            re_prob=0.0,
            re_mode=None,
            re_count=None,
            hflip=0.5,
            vflip=0.5,
            color_jitter=None,
        )
    else:
        transform = timm.data.create_transform(
            **data_cfg,
            is_training=False,
        )
    return transform


def load_datasets(model):
    train_transform = get_transforms(model, train=True)
    eval_transform = get_transforms(model, train=False)

    train_dataset = ImageFolder(root=str(DATA_DIR / "train"), transform=train_transform)
    val_dataset = ImageFolder(root=str(DATA_DIR / "val"), transform=eval_transform)
    test_dataset = ImageFolder(root=str(DATA_DIR / "test"), transform=eval_transform)

    logger.info(f"  Classes: {train_dataset.class_to_idx}")
    logger.info(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    return train_dataset, val_dataset, test_dataset


def build_model(model_name, num_classes=5):
    resolved = resolve_model_name(model_name)
    logger.info(f"Carregando modelo: {resolved}")
    model = timm.create_model(resolved, pretrained=True, num_classes=num_classes)
    model.to(DEVICE)
    return model, resolved


def freeze_backbone(model):
    for name, param in model.named_parameters():
        param.requires_grad = False

    classifier_attrs = ["head", "fc", "classifier"]
    head_found = False
    for attr in classifier_attrs:
        if hasattr(model, attr):
            for p in getattr(model, attr).parameters():
                p.requires_grad = True
            head_found = True
            logger.info(f"  Descongelado: model.{attr}")
            break
    if not head_found:
        for name, param in model.named_parameters():
            if "head" in name or "fc" in name or "classifier" in name:
                param.requires_grad = True
                head_found = True
        if not head_found:
            logger.warning("  Nenhum head/fc/classifier encontrado via busca. "
                           "Verificando parametros finais do modelo...")
            all_names = [n for n, _ in model.named_parameters()]
            if all_names:
                last_layer_name = all_names[-1]
                logger.warning(f"  Descongelando manualmente: {last_layer_name}")
                for n, p in model.named_parameters():
                    if n == last_layer_name:
                        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"  Parametros treinaveis (head): {trainable:,} / {total:,}")

    if trainable == 0:
        logger.warning("  NENHUM parametro treinavel! Forcando ultimo layer.")
        all_params = list(model.parameters())
        if all_params:
            all_params[-1].requires_grad = True

    return model


def train_model(model, train_dataset, val_dataset, model_name, batch_size, grad_accum=None):
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.AdamW(trainable_params, lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler("cuda")
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_f1 = 0.0
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        all_train_labels, all_train_preds = [], []
        optimizer.zero_grad()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            try:
                if grad_accum:
                    is_accum_step = ((batch_idx + 1) % grad_accum != 0) and (batch_idx + 1 < len(train_loader))
                    with autocast(device_type="cuda"):
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                        loss = loss / grad_accum
                    scaler.scale(loss).backward()
                    if not is_accum_step:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()
                else:
                    with autocast(device_type="cuda"):
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                running_loss += loss.item() * images.size(0)
                preds = torch.argmax(outputs, dim=1)
                all_train_labels.extend(labels.cpu().numpy())
                all_train_preds.extend(preds.cpu().numpy())
            except torch.cuda.OutOfMemoryError:
                logger.error(f"  OOM no batch {batch_idx} da epoca {epoch}. Limpando cache...")
                torch.cuda.empty_cache()
                gc.collect()
                raise

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = accuracy_score(all_train_labels, all_train_preds)
        train_f1 = f1_score(all_train_labels, all_train_preds, average="macro", zero_division=0)

        model.eval()
        val_loss = 0.0
        all_val_labels, all_val_preds = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                with autocast(device_type="cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                preds = torch.argmax(outputs, dim=1)
                all_val_labels.extend(labels.cpu().numpy())
                all_val_preds.extend(preds.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(all_val_labels, all_val_preds)
        val_f1 = f1_score(all_val_labels, all_val_preds, average="macro", zero_division=0)

        logger.info(
            f"  Epoca {epoch:2d}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

        scheduler.step()

    elapsed = time.time() - start_time
    logger.info(f"  Treino concluido em {elapsed:.1f}s. Melhor Val F1 (macro): {best_val_f1:.4f}")

    return model, best_val_f1, elapsed


def evaluate_model(model, test_dataset, batch_size, model_name):
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            with autocast(device_type="cuda"):
                outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    precision_macro = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    logger.info(
        f"  Teste -> Acc: {accuracy:.4f} | F1-macro: {f1_macro:.4f} | "
        f"Prec: {precision_macro:.4f} | Recall: {recall_macro:.4f}"
    )

    return {
        "acuracia": accuracy,
        "f1_macro": f1_macro,
        "precisao": precision_macro,
        "recall": recall_macro,
        "confusion_matrix": cm,
        "y_true": all_labels,
        "y_pred": all_preds,
    }


def save_partial_results(results, partial_path=PARTIAL_FILE):
    import pickle
    with open(partial_path, "wb") as f:
        pickle.dump(results, f)
    logger.info(f"Resultados parciais salvos em {partial_path}")


def run_model_benchmark(model_name):
    logger.info(f"\n{'='*70}")
    logger.info(f"INICIANDO BENCHMARK: {model_name}")
    logger.info(f"{'='*70}")

    used_name = model_name
    batch_size = BATCH_SIZE_DEFAULT
    grad_accum = None
    peak_vram_mb = 0.0

    try:
        model, resolved_name = build_model(model_name)
        used_name = resolved_name
        model = freeze_backbone(model)

        train_dataset, val_dataset, test_dataset = load_datasets(model)

        model, best_val_f1, elapsed = train_model(
            model, train_dataset, val_dataset, used_name, batch_size, grad_accum
        )

        peak_vram_mb = torch.cuda.max_memory_allocated() / 1024**2

        test_results = evaluate_model(model, test_dataset, batch_size, used_name)

        result = {
            "Nome_Modelo": used_name,
            "Status": "OK",
            "Acuracia": test_results["acuracia"],
            "F1_Macro": test_results["f1_macro"],
            "Precisao": test_results["precisao"],
            "Recall": test_results["recall"],
            "Tempo_Treinamento_seg": elapsed,
            "Pico_VRAM_MB": round(peak_vram_mb, 1),
            "Motivo_Falha": "",
            "confusion_matrix": test_results["confusion_matrix"],
        }

        logger.info(f"\n>>> RESULTADO {used_name}: F1-macro={test_results['f1_macro']:.4f} | "
                    f"Acc={test_results['acuracia']:.4f}")
        return result

    except torch.cuda.OutOfMemoryError as e:
        if batch_size == BATCH_SIZE_DEFAULT:
            logger.warning(f"OOM com batch_size={batch_size} no modelo {model_name}. "
                          f"Tentando batch_size={BATCH_SIZE_FALLBACK} com grad_accum={GRAD_ACCUM_FALLBACK}...")
            torch.cuda.empty_cache()
            gc.collect()
            batch_size = BATCH_SIZE_FALLBACK
            grad_accum = GRAD_ACCUM_FALLBACK
            try:
                model, resolved_name = build_model(model_name)
                used_name = resolved_name
                model = freeze_backbone(model)
                train_dataset, val_dataset, test_dataset = load_datasets(model)
                model, best_val_f1, elapsed = train_model(
                    model, train_dataset, val_dataset, used_name, batch_size, grad_accum
                )
                peak_vram_mb = torch.cuda.max_memory_allocated() / 1024**2
                test_results = evaluate_model(model, test_dataset, batch_size, used_name)
                return {
                    "Nome_Modelo": used_name,
                    "Status": "OK (fallback batch16+gradaccum2)",
                    "Acuracia": test_results["acuracia"],
                    "F1_Macro": test_results["f1_macro"],
                    "Precisao": test_results["precisao"],
                    "Recall": test_results["recall"],
                    "Tempo_Treinamento_seg": elapsed,
                    "Pico_VRAM_MB": round(peak_vram_mb, 1),
                    "Motivo_Falha": "",
                    "confusion_matrix": test_results["confusion_matrix"],
                }
            except Exception as e2:
                torch.cuda.empty_cache()
                gc.collect()
                err_msg = f"OOM mesmo apos fallback: {traceback.format_exc()}"
                logger.error(f"  {err_msg}")
                return {
                    "Nome_Modelo": used_name,
                    "Status": "FALHOU",
                    "Acuracia": 0.0,
                    "F1_Macro": 0.0,
                    "Precisao": 0.0,
                    "Recall": 0.0,
                    "Tempo_Treinamento_seg": 0.0,
                    "Pico_VRAM_MB": 0.0,
                    "Motivo_Falha": err_msg[:200],
                }
        else:
            torch.cuda.empty_cache()
            gc.collect()
            err_msg = f"OOM: {traceback.format_exc()}"
            logger.error(f"  {err_msg}")
            return {
                "Nome_Modelo": used_name,
                "Status": "FALHOU",
                "Acuracia": 0.0,
                "F1_Macro": 0.0,
                "Precisao": 0.0,
                "Recall": 0.0,
                "Tempo_Treinamento_seg": 0.0,
                "Pico_VRAM_MB": 0.0,
                "Motivo_Falha": err_msg[:200],
            }

    except Exception as e:
        torch.cuda.empty_cache()
        gc.collect()
        err_msg = f"{type(e).__name__}: {str(e)}"
        logger.error(f"  ERRO no modelo {model_name}: {err_msg}")
        logger.error(traceback.format_exc())
        return {
            "Nome_Modelo": used_name,
            "Status": "FALHOU",
            "Acuracia": 0.0,
            "F1_Macro": 0.0,
            "Precisao": 0.0,
            "Recall": 0.0,
            "Tempo_Treinamento_seg": 0.0,
            "Pico_VRAM_MB": 0.0,
            "Motivo_Falha": err_msg[:200],
        }


def save_excel(results, path=RESULTS_FILE):
    df_rows = []
    for r in results:
        df_rows.append({
            "Nome_Modelo": r["Nome_Modelo"],
            "Status": r["Status"],
            "Acuracia": round(r["Acuracia"], 4),
            "F1_Macro": round(r["F1_Macro"], 4),
            "Precisao": round(r["Precisao"], 4),
            "Recall": round(r["Recall"], 4),
            "Tempo_Treinamento_seg": round(r["Tempo_Treinamento_seg"], 1),
            "Pico_VRAM_MB": r["Pico_VRAM_MB"],
            "Motivo_Falha": r["Motivo_Falha"],
        })
    df = pd.DataFrame(df_rows)
    df.to_excel(path, index=False, engine="openpyxl")
    logger.info(f"Planilha salva em {path}")
    return df


def generate_report(results, total_elapsed):
    ok_models = [r for r in results if r["Status"] != "FALHOU"]
    failed_models = [r for r in results if r["Status"] == "FALHOU"]

    ok_models.sort(key=lambda x: x["F1_Macro"], reverse=True)

    lines = []
    lines.append("=" * 70)
    lines.append("RELATORIO FINAL - BENCHMARK VISION TRANSFORMERS (ESTAGIO 0)")
    lines.append("=" * 70)
    lines.append(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Seed: {SEED} | Dispositivo: {DEVICE}")
    lines.append(f"Total de modelos testados: {len(results)}")
    lines.append(f"Modelos com sucesso: {len(ok_models)}")
    lines.append(f"Modelos com falha: {len(failed_models)}")
    lines.append(f"Tempo total de execucao: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    lines.append("")

    lines.append("-" * 70)
    lines.append("1. RANKING (ordenado por F1-Macro)")
    lines.append("-" * 70)
    lines.append(f"{'#':<4} {'Modelo':<50} {'F1-Macro':<10} {'Acuracia':<10} {'Precisao':<10} {'Recall':<10} {'Tempo(s)':<10}")
    lines.append("-" * 70)
    for i, r in enumerate(ok_models, 1):
        lines.append(
            f"{i:<4} {r['Nome_Modelo']:<50} {r['F1_Macro']:<10.4f} "
            f"{r['Acuracia']:<10.4f} {r['Precisao']:<10.4f} "
            f"{r['Recall']:<10.4f} {r['Tempo_Treinamento_seg']:<10.1f}"
        )
    lines.append("")

    lines.append("-" * 70)
    lines.append("2. MODELO CAMPEAO DO ESTAGIO 0")
    lines.append("-" * 70)
    if ok_models:
        champ = ok_models[0]
        lines.append(f"Campeao: {champ['Nome_Modelo']}")
        lines.append(f"  F1-Macro:     {champ['F1_Macro']:.4f}")
        lines.append(f"  Acuracia:     {champ['Acuracia']:.4f}")
        lines.append(f"  Precisao:     {champ['Precisao']:.4f}")
        lines.append(f"  Recall:       {champ['Recall']:.4f}")
        lines.append(f"  Tempo treino: {champ['Tempo_Treinamento_seg']:.1f}s")
        lines.append(f"  Pico VRAM:    {champ['Pico_VRAM_MB']:.1f} MB")
        lines.append("")

        diff = champ["F1_Macro"] - BASELINE_CNN_F1_MACRO
        pct_diff = (diff / BASELINE_CNN_F1_MACRO) * 100
        lines.append("-" * 70)
        lines.append("3. COMPARACAO vs BASELINE CNN (DenseNet121)")
        lines.append("-" * 70)
        lines.append(f"  F1-Macro da CNN de referencia (DenseNet121): {BASELINE_CNN_F1_MACRO:.5f}")
        lines.append(f"  F1-Macro do ViT campeao:                   {champ['F1_Macro']:.5f}")
        if diff > 0:
            lines.append(f"  >>> O ViT campeao SUPEROU a CNN em {diff:.5f} ({pct_diff:+.2f}%)")
        elif diff == 0:
            lines.append(f"  >>> O ViT campeao EMPATOU com a CNN")
        else:
            lines.append(f"  >>> O ViT campeao FICOU ABAIXO da CNN em {abs(diff):.5f} ({pct_diff:+.2f}%)")
        lines.append("")

    lines.append("-" * 70)
    lines.append("4. MODELOS QUE FALHARAM")
    lines.append("-" * 70)
    if failed_models:
        for r in failed_models:
            lines.append(f"  - {r['Nome_Modelo']}: {r['Motivo_Falha']}")
    else:
        lines.append("  Nenhum modelo falhou.")
    lines.append("")

    lines.append("-" * 70)
    lines.append("5. RECOMENDACAO AUTOMATICA - ESTAGIO 1 (Fine-Tuning LLRD)")
    lines.append("-" * 70)
    if len(ok_models) >= 4:
        recommendations = ok_models[:4]
    elif len(ok_models) > 0:
        recommendations = ok_models
    else:
        recommendations = []

    if recommendations:
        lines.append("Modelos recomendados para prosseguir ao Estagio 1 (Fine-Tuning com LLRD):")
        for i, r in enumerate(recommendations, 1):
            lines.append(f"  {i}. {r['Nome_Modelo']} (F1-Macro: {r['F1_Macro']:.4f})")
        lines.append("")
        lines.append("Criterio: top modelos por F1-Macro no Estagio 0 (Triagem/Linear Probing).")
    else:
        lines.append("Nenhum modelo obteve sucesso para recomendacao.")
    lines.append("=" * 70)

    report = "\n".join(lines)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"Relatorio salvo em {REPORT_FILE}")
    return report


def main():
    logger.info("=" * 70)
    logger.info("INICIANDO PIPELINE DE BENCHMARK - ESTAGIO 0 (TRIAGEM)")
    logger.info(f"Modelos: {ORIGINAL_MODEL_NAMES}")
    logger.info(f"Epocas: {NUM_EPOCHS} | Batch: {BATCH_SIZE_DEFAULT} | "
                f"LR: {LR_HEAD} | WeightDecay: {WEIGHT_DECAY}")
    logger.info("=" * 70)

    results = []
    pipeline_start = time.time()

    for i, model_name in enumerate(ORIGINAL_MODEL_NAMES, 1):
        logger.info(f"\n--- Modelo {i}/{len(ORIGINAL_MODEL_NAMES)} ---")
        try:
            result = run_model_benchmark(model_name)
        except Exception as e:
            logger.error(f"Erro catastrophico no modelo {model_name}: {traceback.format_exc()}")
            torch.cuda.empty_cache()
            gc.collect()
            result = {
                "Nome_Modelo": model_name,
                "Status": "FALHOU",
                "Acuracia": 0.0,
                "F1_Macro": 0.0,
                "Precisao": 0.0,
                "Recall": 0.0,
                "Tempo_Treinamento_seg": 0.0,
                "Pico_VRAM_MB": 0.0,
                "Motivo_Falha": f"Erro catastrophico: {str(e)[:100]}",
            }
        results.append(result)
        save_partial_results(results)
        logger.info(f"Progresso: {i}/{len(ORIGINAL_MODEL_NAMES)} modelos concluidos.")

    total_elapsed = time.time() - pipeline_start
    logger.info(f"\nPipeline concluido em {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")

    df = save_excel(results)
    report = generate_report(results, total_elapsed)

    logger.info("\n" + report)
    logger.info(f"\nArquivos gerados:")
    logger.info(f"  - {RESULTS_FILE}")
    logger.info(f"  - {REPORT_FILE}")
    logger.info(f"  - {LOG_FILE}")
    logger.info("Pipeline finalizado com sucesso.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"ERRO CATASTROFICO NO PIPELINE: {traceback.format_exc()}")
        if 'results' in dir():
            save_partial_results(results)
        torch.cuda.empty_cache()
        gc.collect()
        logger.critical("Pipeline interrompido. Resultados parciais salvos.")
        sys.exit(1)
