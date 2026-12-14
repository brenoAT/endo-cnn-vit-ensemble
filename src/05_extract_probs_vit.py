"""
Script 2 - extract_probs_vit.py
================================
Estagio 2 - Ensemble CNN + ViT (Fusao de Paradigmas)

Roda no AMBIENTE PYTORCH (Python base com torch 2.6 + timm 1.0.28).
Carrega os 2 checkpoints ViT campeoes do Estagio 1 (LLRD):
  - pit_s_224 (F1-macro 0.9653)
  - swin_tiny_patch4_window7_224 (F1-macro 0.9518)
E roda inferencia nos splits de validacao (375) e teste (375), salvando as
probabilidades softmax em CSV com coluna `filename`.

Saidas:
  ensemble_stage2/probs/probs_val_pit_s_224.csv
  ensemble_stage2/probs/probs_test_pit_s_224.csv
  ensemble_stage2/probs/probs_val_swin_tiny_patch4_window7_224.csv
  ensemble_stage2/probs/probs_test_swin_tiny_patch4_window7_224.csv

Decisoes tecnicas:
  - Mesmo procedimento do run_transformer_stage1_llrd.py: timm.create_model
    com pretrained=True e num_classes=5; checkpoint contem model_state_dict.
  - Transform de inferencia identico ao treino: timm.data.create_transform
    com data_cfg do modelo e is_training=False.
  - torchvision ImageFolder -> classes em ordem alfabetica. IMPORTANTE: a
    ordem de classes do ImageFolder e ALFABETICA e difere da ordem usada na
    CNN (que era a ordem manual CLASSES do pipeline TensorFlow). Para nao
    quebrar o alinhamento, salvamos explicitamente o nome da classe em cada
    coluna e tambem a coluna label (indice alfabetico). No Script 3 o merge
    sera feito por filename + mapeamento de classes por NOME.
  - Se um checkpoint falhar, loga e segue para o proximo modelo.
"""

import os
import sys
import gc
import glob
import re
import logging
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import timm

# Fix de sementes
os.environ["PYTHONHASHSEED"] = "42"
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
# Dataset unico do repositorio (o split usado pelos ViTs e o mesmo das CNNs).
DATASET_DIR = os.path.join(PROJ_ROOT, "Dataset_Split")
CKPT_DIR = os.path.join(PROJ_ROOT, "checkpoints_stage1")
OUT_DIR = os.path.join(PROJ_ROOT, "probs")
LOG_FILE = os.path.join(PROJ_ROOT, "results", "extract_probs_vit.log")
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

NUM_CLASSES = 5
BATCH_SIZE = 32
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Nome do modelo timm -> (nome de arquivo, label curto para CSV)
MODEL_CONFIGS = {
    "pit_s_224": "pit_s_224_best.pth",
    "swin_tiny_patch4_window7_224": "swin_tiny_patch4_window7_224_best.pth",
}


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


def build_model(model_name):
    model = timm.create_model(model_name, pretrained=True, num_classes=NUM_CLASSES)
    model.to(DEVICE)
    model.eval()
    return model


def get_eval_transform(model):
    data_cfg = timm.data.resolve_model_data_config(model)
    return timm.data.create_transform(**data_cfg, is_training=False)


def extract_one_model(model_name, ckpt_filename, val_dir, test_dir):
    logger.info(f"\n===== ViT: {model_name} =====")
    ckpt_path = os.path.join(CKPT_DIR, ckpt_filename)
    if not os.path.exists(ckpt_path):
        logger.error(f"Checkpoint NAO ENCONTRADO: {ckpt_path} -- pulando {model_name}")
        return False

    logger.info(f"Checkpoint: {ckpt_path} | Device: {DEVICE}")
    torch.cuda.empty_cache()
    gc.collect()
    try:
        model = build_model(model_name)
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        logger.info(f"{model_name} carregado (epoca {ckpt.get('epoch')}, val_f1 {ckpt.get('val_f1'):.4f})")
    except Exception:
        torch.cuda.empty_cache()
        gc.collect()
        logger.error(f"Falha ao carregar {model_name}: {traceback.format_exc()}")
        return False

    transform = get_eval_transform(model)

    for split_name, split_dir in [("val", val_dir), ("test", test_dir)]:
        try:
            dataset = ImageFolder(root=str(split_dir), transform=transform)
            logger.info(f"[{model_name}][{split_name}] class_to_idx={dataset.class_to_idx}")
            loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=True)

            all_probs, all_fnames, all_labels = [], [], []
            with torch.no_grad():
                for images, labels in loader:
                    images = images.to(DEVICE)
                    logits = model(images)
                    probs = F.softmax(logits, dim=1).cpu().numpy()
                    all_probs.append(probs)
                    all_labels.extend(labels.numpy())
            all_probs = np.concatenate(all_probs, axis=0)

            # filenames preservando a ordem do loader (mesmo do dataset)
            for (path, _) in dataset.samples:
                all_fnames.append(os.path.basename(path))

            logger.info(f"[{model_name}][{split_name}] probs shape={all_probs.shape}")

            df = pd.DataFrame(all_probs, columns=dataset.classes)  # colunas = classes (alfabeticas)
            df.insert(0, "filename", all_fnames)
            df.insert(1, "label", all_labels)

            out_path = os.path.join(OUT_DIR, f"probs_{split_name}_{model_name}.csv")
            df.to_csv(out_path, index=False)
            logger.info(f"[{model_name}][{split_name}] salvo em {out_path} ({len(df)} linhas)")
        except Exception:
            logger.error(f"Falha na inferencia {model_name}/{split_name}: {traceback.format_exc()}")

    del model
    torch.cuda.empty_cache()
    gc.collect()
    return True


def main():
    global logger
    logger = setup_logging()

    logger.info("=" * 78)
    logger.info("SCRIPT 2 - EXTRACAO DE PROBABILIDADES ViT (PyTorch/timm)")
    logger.info(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"PROJ_ROOT={PROJ_ROOT}")
    logger.info(f"DATASET_DIR={DATASET_DIR}")
    logger.info(f"CKPT_DIR={CKPT_DIR}")
    logger.info(f"OUT_DIR={OUT_DIR}")
    logger.info(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info("=" * 78)

    os.makedirs(OUT_DIR, exist_ok=True)

    val_dir = os.path.join(DATASET_DIR, "val")
    test_dir = os.path.join(DATASET_DIR, "test")
    if not os.path.isdir(val_dir) or not os.path.isdir(test_dir):
        logger.error(f"Dataset_Split nao encontrado em {DATASET_DIR}")
        return

    logger.info("\n--- VARREDURA DE CHECKPOINTS ViT ---")
    for model_name, ckpt_filename in MODEL_CONFIGS.items():
        ckpt = os.path.join(CKPT_DIR, ckpt_filename)
        found = os.path.exists(ckpt)
        logger.info(f"  {model_name}: {'OK ' if found else 'FALTANDO'} {ckpt}")
        if not found:
            hits = glob.glob(os.path.join(CKPT_DIR, f"*{model_name}*"))
            logger.info(f"    Alternativas por glob: {hits}")

    results = {}
    for model_name, ckpt_filename in MODEL_CONFIGS.items():
        try:
            results[model_name] = extract_one_model(model_name, ckpt_filename, val_dir, test_dir)
        except Exception:
            logger.error(f"Erro critico no modelo {model_name}: {traceback.format_exc()}")
            results[model_name] = False

    logger.info("\n===== RESUMO SCRIPT 2 =====")
    for k, ok in results.items():
        logger.info(f"  {k}: {'OK' if ok else 'FALHOU'}")
    logger.info("Script 2 concluido.")


if __name__ == "__main__":
    main()
