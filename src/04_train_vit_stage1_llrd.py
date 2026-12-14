import os
import gc
import sys
import re
import time
import math
import random
import logging
import traceback
import pickle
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
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix
)

BASELINE_CNN_F1_MACRO = 0.97328

PROJ_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJ_ROOT / "Dataset_Split"
CHECKPOINT_DIR = PROJ_ROOT / "checkpoints_stage1"
LOG_FILE = PROJ_ROOT / "logs" / "benchmark_log_stage1.txt"
RESULTS_STAGE1_FILE = PROJ_ROOT / "results" / "transformer_stage1_results.xlsx"
RESULTS_ALL_FILE = PROJ_ROOT / "results" / "transformer_results_all_stages.xlsx"
REPORT_FILE = PROJ_ROOT / "logs" / "relatorio_final_transformers_stage1.txt"
PARTIAL_FILE = PROJ_ROOT / "results" / "partial_results_stage1.pkl"
STAGE0_PKL = PROJ_ROOT / "results" / "partial_results.pkl"

for _dir in (CHECKPOINT_DIR, LOG_FILE.parent, RESULTS_STAGE1_FILE.parent,
             RESULTS_ALL_FILE.parent, REPORT_FILE.parent, PARTIAL_FILE.parent):
    _dir.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_EPOCHS = 30
BASE_LR = 1e-4
LLRD_DECAY = 0.75
WARMUP_EPOCHS = 5
WEIGHT_DECAY = 0.05
BATCH_SIZE_DEFAULT = 32
BATCH_SIZE_FALLBACK = 16
GRAD_ACCUM_FALLBACK = 2
NUM_WORKERS = 4
NUM_CLASSES = 5
LABEL_SMOOTHING = 0.1
MIXUP_ALPHA = 0.8
CUTMIX_ALPHA = 1.0
RE_PROB = 0.25
AUTO_AUG = "rand-m9-mstd0.5-inc1"
HFLIP = 0.5
COLOR_JITTER = 0.4

STAGE1_MODELS = [
    "vit_base_patch16_224.augreg_in21k_ft_in1k",
    "convnext_tiny",
    "swin_tiny_patch4_window7_224",
    "pit_s_224",
]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def verify_dataset():
    logger.info("=== VERIFICACAO DO DATASET (pre-treino) ===")
    for split in ["train", "val", "test"]:
        ds = ImageFolder(root=str(DATA_DIR / split))
        counts = {i: 0 for i in range(len(ds.classes))}
        for t in ds.targets:
            counts[t] += 1
        logger.info(f"[{split}] class_to_idx={ds.class_to_idx}")
        logger.info(f"[{split}] por_classe={counts} | TOTAL={len(ds)}")
        assert len(ds.classes) == NUM_CLASSES, "Numero de classes != 5"
        assert len(set(counts.values())) == 1, "Split desbalanceado!"
    logger.info("OK: 5 classes balanceadas (350/75/75 por classe).")


def get_transforms(model, train=False):
    data_cfg = timm.data.resolve_model_data_config(model)
    if train:
        transform = timm.data.create_transform(
            **data_cfg,
            is_training=True,
            auto_augment=AUTO_AUG,
            re_prob=RE_PROB,
            hflip=HFLIP,
            vflip=HFLIP,
            color_jitter=COLOR_JITTER,
        )
    else:
        transform = timm.data.create_transform(**data_cfg, is_training=False)
    return transform


def load_datasets(model):
    train_dataset = ImageFolder(root=str(DATA_DIR / "train"), transform=get_transforms(model, train=True))
    val_dataset = ImageFolder(root=str(DATA_DIR / "val"), transform=get_transforms(model, train=False))
    test_dataset = ImageFolder(root=str(DATA_DIR / "test"), transform=get_transforms(model, train=False))
    logger.info(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    return train_dataset, val_dataset, test_dataset


def build_model(model_name, num_classes=NUM_CLASSES):
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    model.to(DEVICE)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"  Parametros totais: {total:,}")
    return model


def build_llrd_param_groups(model, base_lr, decay, weight_decay):
    patterns = [
        re.compile(r"layers\.(\d+)"),
        re.compile(r"stages\.(\d+)"),
        re.compile(r"blocks\.(\d+)"),
    ]
    max_idx = -1
    for name, _ in model.named_parameters():
        for pat in patterns:
            m = pat.search(name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
                break
    n_groups = max_idx + 1

    def group_key(name):
        for pat in patterns:
            m = pat.search(name)
            if m:
                idx = int(m.group(1))
                lr = base_lr * (decay ** (n_groups - 1 - idx))
                no_wd = "bias" in name or "norm" in name
                return (round(lr, 12), not no_wd)
        no_wd = "bias" in name or "norm" in name
        return (round(base_lr, 12), not no_wd)

    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        key = group_key(name)
        groups.setdefault(key, []).append(param)

    param_groups = []
    for (lr, use_wd), params in groups.items():
        param_groups.append({
            "params": params,
            "lr": lr,
            "base_lr": lr,
            "weight_decay": weight_decay if use_wd else 0.0,
        })

    lrs = sorted(set(g["base_lr"] for g in param_groups))
    logger.info(f"  LLRD: {n_groups} grupos de bloco | LR min={min(lrs):.2e} | LR max={max(lrs):.2e} | "
                f"{len(param_groups)} grupos de parametro")
    return param_groups


def update_lr(optimizer, epoch):
    if epoch < WARMUP_EPOCHS:
        factor = (epoch + 1) / WARMUP_EPOCHS
    else:
        progress = (epoch - WARMUP_EPOCHS) / max(1, (NUM_EPOCHS - WARMUP_EPOCHS))
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    for g in optimizer.param_groups:
        g["lr"] = g["base_lr"] * factor


def train_model(model, train_dataset, val_dataset, model_name, batch_size, grad_accum=None):
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)

    param_groups = build_llrd_param_groups(model, BASE_LR, LLRD_DECAY, WEIGHT_DECAY)
    optimizer = optim.AdamW(param_groups)
    scaler = GradScaler("cuda")
    mixup_fn = Mixup(mixup_alpha=MIXUP_ALPHA, cutmix_alpha=CUTMIX_ALPHA, prob=1.0,
                     switch_prob=0.5, mode="batch", label_smoothing=LABEL_SMOOTHING,
                     num_classes=NUM_CLASSES)
    criterion = SoftTargetCrossEntropy()
    val_criterion = nn.CrossEntropyLoss()

    safe_name = re.sub(r"[^0-9a-zA-Z]+", "_", model_name)
    best_path = CHECKPOINT_DIR / f"{safe_name}_best.pth"
    best_val_f1 = 0.0
    best_epoch = -1
    start_time = time.time()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    epoch_logs = []
    for epoch in range(1, NUM_EPOCHS + 1):
        update_lr(optimizer, epoch - 1)
        current_lr = optimizer.param_groups[0]["lr"]

        model.train()
        running_loss = 0.0
        all_labels, all_preds = [], []
        optimizer.zero_grad()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if mixup_fn is not None:
                images, labels = mixup_fn(images, labels)
            with autocast(device_type="cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
                if grad_accum:
                    loss = loss / grad_accum
            scaler.scale(loss).backward()
            if grad_accum:
                is_last = (batch_idx + 1) == len(train_loader)
                if ((batch_idx + 1) % grad_accum == 0) or is_last:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * images.size(0) * (grad_accum or 1)
            preds = torch.argmax(outputs, dim=1)
            all_labels.extend(labels.argmax(dim=1).cpu().numpy() if labels.ndim > 1 else labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

        train_loss = running_loss / len(train_loader.dataset)
        train_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        model.eval()
        val_loss = 0.0
        v_labels, v_preds = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                with autocast(device_type="cuda"):
                    outputs = model(images)
                    loss = val_criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                v_labels.extend(labels.cpu().numpy())
                v_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
        val_loss /= len(val_loader.dataset)
        val_f1 = f1_score(v_labels, v_preds, average="macro", zero_division=0)
        val_acc = accuracy_score(v_labels, v_preds)

        logger.info(
            f"  Epoca {epoch:2d}/{NUM_EPOCHS} | LR {current_lr:.2e} | "
            f"TrainLoss {train_loss:.4f} TrainF1 {train_f1:.4f} | "
            f"ValLoss {val_loss:.4f} ValAcc {val_acc:.4f} ValF1 {val_f1:.4f}"
        )
        epoch_logs.append({
            "epoca": epoch, "lr": current_lr, "train_loss": train_loss,
            "train_f1": train_f1, "val_loss": val_loss,
            "val_acc": val_acc, "val_f1": val_f1,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_f1": best_val_f1}, best_path)

    elapsed = time.time() - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024**2

    if best_epoch != -1:
        ckpt = torch.load(best_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"  Melhor Val F1: {best_val_f1:.4f} (epoca {best_epoch}) | Tempo: {elapsed:.1f}s | "
                f"Pico VRAM (isolado): {peak_vram_mb:.1f} MB")

    return model, best_val_f1, best_epoch, elapsed, peak_vram_mb, epoch_logs


def evaluate_model(model, test_dataset, batch_size, model_name):
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            with autocast(device_type="cuda"):
                outputs = model(images)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())

    res = {
        "acuracia": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "precisao": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "recall": recall_score(all_labels, all_preds, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(all_labels, all_preds),
    }
    logger.info(f"  Teste -> Acc: {res['acuracia']:.4f} | F1-macro: {res['f1_macro']:.4f} | "
                f"Prec: {res['precisao']:.4f} | Recall: {res['recall']:.4f}")
    return res


def save_partial(results, path=PARTIAL_FILE):
    with open(path, "wb") as f:
        pickle.dump(results, f)
    logger.info(f"Resultados parciais salvos em {path}")


def run_model_stage1(model_name):
    logger.info(f"\n{'='*70}\nESTAGIO 1 (LLRD): {model_name}\n{'='*70}")
    batch_size = BATCH_SIZE_DEFAULT
    grad_accum = None
    try:
        model = build_model(model_name)
        train_dataset, val_dataset, test_dataset = load_datasets(model)
        model, best_val_f1, best_epoch, elapsed, peak_vram_mb, epoch_logs = train_model(
            model, train_dataset, val_dataset, model_name, batch_size, grad_accum)
        test_res = evaluate_model(model, test_dataset, batch_size, model_name)
        return {
            "Nome_Modelo": model_name, "Status": "OK",
            "Acuracia": test_res["acuracia"], "F1_Macro": test_res["f1_macro"],
            "Precisao": test_res["precisao"], "Recall": test_res["recall"],
            "Tempo_Treinamento_seg": elapsed, "Pico_VRAM_MB": round(peak_vram_mb, 1),
            "Melhor_Epoca": best_epoch, "Melhor_Val_F1": best_val_f1,
            "Motivo_Falha": "", "epoch_logs": epoch_logs,
            "confusion_matrix": test_res["confusion_matrix"],
        }
    except torch.cuda.OutOfMemoryError:
        logger.warning(f"OOM com batch={batch_size}. Tentando fallback batch={BATCH_SIZE_FALLBACK} + grad_accum={GRAD_ACCUM_FALLBACK}")
        torch.cuda.empty_cache(); gc.collect()
        batch_size, grad_accum = BATCH_SIZE_FALLBACK, GRAD_ACCUM_FALLBACK
        try:
            model = build_model(model_name)
            train_dataset, val_dataset, test_dataset = load_datasets(model)
            model, best_val_f1, best_epoch, elapsed, peak_vram_mb, epoch_logs = train_model(
                model, train_dataset, val_dataset, model_name, batch_size, grad_accum)
            test_res = evaluate_model(model, test_dataset, batch_size, model_name)
            return {
                "Nome_Modelo": model_name, "Status": "OK (fallback batch16+gradaccum2)",
                "Acuracia": test_res["acuracia"], "F1_Macro": test_res["f1_macro"],
                "Precisao": test_res["precisao"], "Recall": test_res["recall"],
                "Tempo_Treinamento_seg": elapsed, "Pico_VRAM_MB": round(peak_vram_mb, 1),
                "Melhor_Epoca": best_epoch, "Melhor_Val_F1": best_val_f1,
                "Motivo_Falha": "", "epoch_logs": epoch_logs,
                "confusion_matrix": test_res["confusion_matrix"],
            }
        except Exception as e:
            torch.cuda.empty_cache(); gc.collect()
            return {"Nome_Modelo": model_name, "Status": "FALHOU", "Acuracia": 0.0, "F1_Macro": 0.0,
                    "Precisao": 0.0, "Recall": 0.0, "Tempo_Treinamento_seg": 0.0, "Pico_VRAM_MB": 0.0,
                    "Melhor_Epoca": -1, "Melhor_Val_F1": 0.0, "Motivo_Falha": f"OOM pos fallback: {str(e)[:200]}",
                    "epoch_logs": [], "confusion_matrix": None}
    except Exception as e:
        torch.cuda.empty_cache(); gc.collect()
        return {"Nome_Modelo": model_name, "Status": "FALHOU", "Acuracia": 0.0, "F1_Macro": 0.0,
                "Precisao": 0.0, "Recall": 0.0, "Tempo_Treinamento_seg": 0.0, "Pico_VRAM_MB": 0.0,
                "Melhor_Epoca": -1, "Melhor_Val_F1": 0.0, "Motivo_Falha": f"{type(e).__name__}: {str(e)[:200]}",
                "epoch_logs": [], "confusion_matrix": None}


def load_stage0():
    with open(STAGE0_PKL, "rb") as f:
        results = pickle.load(f)
    return [r for r in results]


def save_excels(stage0, stage1):
    df0 = pd.DataFrame([{k: r[k] for k in ["Nome_Modelo", "Status", "Acuracia", "F1_Macro",
                                            "Precisao", "Recall", "Tempo_Treinamento_seg",
                                            "Pico_VRAM_MB", "Motivo_Falha"]} for r in stage0])
    df1 = pd.DataFrame([{k: r[k] for k in ["Nome_Modelo", "Status", "Acuracia", "F1_Macro",
                                            "Precisao", "Recall", "Tempo_Treinamento_seg",
                                            "Pico_VRAM_MB", "Melhor_Epoca", "Melhor_Val_F1",
                                            "Motivo_Falha"]} for r in stage1])

    stage0_map = {r["Nome_Modelo"]: r for r in stage0}
    comp = []
    for r in stage1:
        s0 = stage0_map.get(r["Nome_Modelo"])
        f0 = s0["F1_Macro"] if s0 else float("nan")
        f1 = r["F1_Macro"]
        comp.append({
            "Modelo": r["Nome_Modelo"],
            "F1_Estagio0_LinearProbe": round(f0, 4),
            "F1_Estagio1_LLRD": round(f1, 4),
            "Delta_F1": round(f1 - f0, 4),
            "Tempo_Estagio1_s": round(r["Tempo_Treinamento_seg"], 1),
            "Pico_VRAM_MB": r["Pico_VRAM_MB"],
        })
    df_comp = pd.DataFrame(comp)

    with pd.ExcelWriter(RESULTS_ALL_FILE, engine="openpyxl") as writer:
        df0.to_excel(writer, sheet_name="Estagio0_LinearProbe", index=False)
        df1.to_excel(writer, sheet_name="Estagio1_LLRD", index=False)
        df_comp.to_excel(writer, sheet_name="Comparativo_0_vs_1", index=False)
    df1.to_excel(RESULTS_STAGE1_FILE, index=False, engine="openpyxl")
    logger.info(f"Excel: {RESULTS_ALL_FILE} | {RESULTS_STAGE1_FILE}")


def fmt_epoch_table(epoch_logs):
    lines = ["     Ep  LR          TrLoss  TrF1   ValLoss ValAcc ValF1"]
    for e in epoch_logs:
        lines.append(f"     {e['epoca']:3d}  {e['lr']:.2e}  {e['train_loss']:.4f} "
                     f"{e['train_f1']:.4f} {e['val_loss']:.4f} {e['val_acc']:.4f} {e['val_f1']:.4f}")
    return "\n".join(lines)


def generate_report(stage0, stage1, total_elapsed, config_str):
    s0 = sorted(stage0, key=lambda x: x["F1_Macro"], reverse=True)
    s1 = sorted(stage1, key=lambda x: x["F1_Macro"], reverse=True)

    L = []
    L.append("=" * 78)
    L.append("RELATORIO FINAL - BENCHMARK VISION TRANSFORMERS (ESTAGIO 0 + ESTAGIO 1 LLRD)")
    L.append("=" * 78)
    L.append(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"Seed: {SEED} | Dispositivo: {DEVICE}")
    if DEVICE.type == "cuda":
        L.append(f"GPU: {torch.cuda.get_device_name(0)}")
    L.append(f"Tempo total Estagio 1: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    L.append("")
    L.append(config_str)
    L.append("")

    L.append("-" * 78)
    L.append("1. ESTAGIO 0 - TRIAGEM (Linear Probing, so a cabeca treinada)")
    L.append("-" * 78)
    L.append(f"{'#':<4}{'Modelo':<48}{'F1':<9}{'Acc':<9}{'Prec':<9}{'Recall':<9}{'Tempo(s)':<10}{'VRAM MB':<9}")
    L.append("-" * 78)
    for i, r in enumerate(s0, 1):
        L.append(f"{i:<4}{r['Nome_Modelo']:<48}{r['F1_Macro']:<9.4f}{r['Acuracia']:<9.4f}"
                 f"{r['Precisao']:<9.4f}{r['Recall']:<9.4f}{r['Tempo_Treinamento_seg']:<10.1f}{r['Pico_VRAM_MB']:<9.1f}")
    L.append("")

    L.append("-" * 78)
    L.append("2. ESTAGIO 1 - FINE-TUNING FULL COM LLRD (4 melhores)")
    L.append("-" * 78)
    L.append(f"{'#':<4}{'Modelo':<48}{'F1':<9}{'Acc':<9}{'Prec':<9}{'Recall':<9}{'Tempo(s)':<10}{'MelhEp':<8}")
    L.append("-" * 78)
    for i, r in enumerate(s1, 1):
        L.append(f"{i:<4}{r['Nome_Modelo']:<48}{r['F1_Macro']:<9.4f}{r['Acuracia']:<9.4f}"
                 f"{r['Precisao']:<9.4f}{r['Recall']:<9.4f}{r['Tempo_Treinamento_seg']:<10.1f}{r['Melhor_Epoca']:<8}")
    L.append("")

    L.append("-" * 78)
    L.append("3. DETALHAMENTO POR MODELO (curva de treino - Estagio 1)")
    L.append("-" * 78)
    for r in sorted(s1, key=lambda x: x["F1_Macro"], reverse=True):
        L.append(f"  >>> {r['Nome_Modelo']} | Status: {r['Status']}")
        if r["epoch_logs"]:
            L.append(fmt_epoch_table(r["epoch_logs"]))
        else:
            L.append("  (sem curvas - falha)")
        L.append("")

    L.append("-" * 78)
    L.append("4. COMPARATIVO ESTAGIO 0 vs ESTAGIO 1")
    L.append("-" * 78)
    s0_map = {r["Nome_Modelo"]: r for r in s0}
    L.append(f"{'Modelo':<48}{'F1 Est0':<10}{'F1 Est1':<10}{'Delta':<10}")
    L.append("-" * 78)
    for r in sorted(s1, key=lambda x: x["F1_Macro"], reverse=True):
        f0 = s0_map.get(r["Nome_Modelo"], {}).get("F1_Macro", float("nan"))
        delta = r["F1_Macro"] - f0
        L.append(f"{r['Nome_Modelo']:<48}{f0:<10.4f}{r['F1_Macro']:<10.4f}{delta:<+10.4f}")
    L.append("")

    L.append("-" * 78)
    L.append("5. COMPARACAO vs BASELINE CNN (DenseNet121)")
    L.append("-" * 78)
    if s1:
        champ = s1[0]
        diff = champ["F1_Macro"] - BASELINE_CNN_F1_MACRO
        pct = diff / BASELINE_CNN_F1_MACRO * 100
        L.append(f"  F1-Macro CNN de referencia: {BASELINE_CNN_F1_MACRO:.5f}")
        L.append(f"  F1-Macro melhor ViT (Estagio 1): {champ['F1_Macro']:.5f} ({champ['Nome_Modelo']})")
        if diff > 0:
            L.append(f"  >>> ViT SUPEROU a CNN em {diff:.5f} ({pct:+.2f}%)")
        elif diff == 0:
            L.append("  >>> ViT empatou com a CNN")
        else:
            L.append(f"  >>> ViT ficou ABAIXO da CNN em {abs(diff):.5f} ({pct:+.2f}%)")
    L.append("")

    L.append("-" * 78)
    L.append("6. CONCLUSAO / RECOMENDACAO")
    L.append("-" * 78)
    if s1:
        champ = s1[0]
        L.append(f"  Modelo campeao final: {champ['Nome_Modelo']}")
        L.append(f"  F1-Macro: {champ['F1_Macro']:.4f} | Acuracia: {champ['Acuracia']:.4f}")
        L.append(f"  Pico VRAM isolado: {champ['Pico_VRAM_MB']:.1f} MB")
    L.append("=" * 78)

    report = "\n".join(L)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"Relatorio salvo em {REPORT_FILE}")
    return report


def main():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 78)
    logger.info("ESTAGIO 1 - FINE-TUNING FULL COM LLRD (Vision Transformers)")
    logger.info(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
    logger.info(f"Epocas: {NUM_EPOCHS} | BaseLR: {BASE_LR} | LLRD decay: {LLRD_DECAY} | Warmup: {WARMUP_EPOCHS} | "
                f"WD: {WEIGHT_DECAY} | Batch: {BATCH_SIZE_DEFAULT} | Mixup: {MIXUP_ALPHA} | Cutmix: {CUTMIX_ALPHA} | "
                f"RandAug: {AUTO_AUG} | ReProb: {RE_PROB}")
    logger.info("=" * 78)

    verify_dataset()
    stage0 = load_stage0()
    logger.info(f"Estagio 0 carregado: {len(stage0)} modelos")

    results = []
    pipeline_start = time.time()
    for i, model_name in enumerate(STAGE1_MODELS, 1):
        logger.info(f"\n--- Modelo {i}/{len(STAGE1_MODELS)} ---")
        result = run_model_stage1(model_name)
        results.append(result)
        save_partial(results)
        logger.info(f"Progresso: {i}/{len(STAGE1_MODELS)} concluidos. "
                    f"F1 atual: {result['F1_Macro']:.4f}")

    total_elapsed = time.time() - pipeline_start

    config_str = (f"Config Estagio 1: epocas={NUM_EPOCHS}, base_lr={BASE_LR}, LLRD_decay={LLRD_DECAY}, "
                  f"warmup={WARMUP_EPOCHS}, weight_decay={WEIGHT_DECAY}, batch={BATCH_SIZE_DEFAULT}, "
                  f"mixup={MIXUP_ALPHA}, cutmix={CUTMIX_ALPHA}, randaug={AUTO_AUG}, re_prob={RE_PROB}, "
                  f"label_smoothing={LABEL_SMOOTHING}, optimizer=AdamW, scheduler=warmup+cosine")

    save_excels(stage0, results)
    report = generate_report(stage0, results, total_elapsed, config_str)
    logger.info("\n" + report)
    logger.info("\nPipeline Estagio 1 finalizado.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"ERRO CATASTROFICO: {traceback.format_exc()}")
        if "results" in dir():
            save_partial(results)
        sys.exit(1)
