"""
Script 1 - extract_probs_cnn.py
================================
Estagio 2 - Ensemble CNN + ViT (Fusao de Paradigmas)

Roda no AMBIENTE TENSORFLOW (.venv com tensorflow-gpu 2.10 + keras 2.10).
Carrega os 2 checkpoints CNN campeoes:
  - DenseNet121 (trial #136, F1-macro 0.97328)
  - EfficientNetB1 (trial #29, F1-macro 0.97066)
  - EfficientNetB4 (trial #76, F1-macro 0.97066)
E roda inferencia nos splits de validação (375 imagens) e teste (375 imagens)
do Dataset_Split original, salvando as probabilidades softmax (5 classes) em
CSV com coluna `filename` (nome do arquivo de imagem original).

Saidas:
  ensemble_stage2/probs/probs_val_densenet121.csv
  ensemble_stage2/probs/probs_test_densenet121.csv
  ensemble_stage2/probs/probs_val_efficientnetb1.csv
  ensemble_stage2/probs/probs_test_efficientnetb1.csv

Decisoes tecnicas (documentadas):
  - Hiperparametros de arquitetura obtidos do banco Optuna (trial_params):
      DenseNet121 trial136: dense_units_1=256, dropout1=0.42493, dropout2=0.31635, wd=1.1657e-05
      EfficientNetB1 trial29: dense_units_1=512, dropout1=0.52864, dropout2=0.13378, wd=1.5713e-04
    Os valores batch_size/lr/gamma nao influenciam a inferencia (ja treinado).
  - Pre-processamento identico ao treino: cv2.imread -> BGR2RGB -> resize (224,224)
    -> preprocess_input especifico de cada backbone (DenseNet121 vs EfficientNet).
  - Ordem das classes = CLASSES do pipeline CNN (mesma usada no treino).
  - Se um checkpoint falhar, loga o erro completo e segue para o proximo modelo
    (resiliencia sem supervisao). O script nunca aborta por causa de 1 modelo.
"""

import os
import sys
import gc
import glob
import logging
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import cv2

# Fix de sementes (requisito: seeds = 42 em todos os scripts)
os.environ["PYTHONHASHSEED"] = "42"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
np.random.seed(42)

import tensorflow as tf
tf.random.set_seed(42)

from tensorflow.keras import backend as K
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Dropout
from tensorflow.keras.applications import (DenseNet121, EfficientNetB0, EfficientNetB1,
                                           EfficientNetB2, EfficientNetB3, EfficientNetB4,
                                           VGG19, ResNet50, ResNet101, MobileNetV2, InceptionV3)
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.vgg19 import preprocess_input as vgg19_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenetv2_preprocess
from tensorflow.keras.applications.inception_v3 import preprocess_input as inceptionv3_preprocess

# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATASET_DIR = os.path.join(PROJ_ROOT, "Dataset_Split")
WEIGHTS_DIR = os.path.join(PROJ_ROOT, "weights")
OUT_DIR = os.path.join(PROJ_ROOT, "probs")
LOG_FILE = os.path.join(PROJ_ROOT, "results", "extract_probs_cnn.log")
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

CLASSES = [
    "esophagitis",
    "dyed-resection-margins",
    "polyps",
    "dyed-lifted-polyps",
    "ulcerative-colitis",
]
IMG_SIZE = 224
BATCH_SIZE = 32

# Checkpoints CNN: nome -> (arquivo, hparams de arquitetura)
MODEL_CONFIGS = {
    "densenet121": {
        "checkpoint_name": "DenseNet121_trial136_multiclass.weights.h5",
        "backbone": DenseNet121,
        "preprocess": densenet_preprocess,
        "dense_units_1": 256,
        "dropout_rate_1": 0.4249344203651241,
        "dropout_rate_2": 0.3163535812682337,
        "weight_decay": 1.1657422092948203e-05,
    },
    "efficientnetb1": {
        "checkpoint_name": "EfficientNetB1_trial29_multiclass.weights.h5",
        "backbone": EfficientNetB1,
        "preprocess": efficientnet_preprocess,
        "dense_units_1": 512,
        "dropout_rate_1": 0.528641281649889,
        "dropout_rate_2": 0.1337795349440146,
        "weight_decay": 0.00015712791303060483,
    },
    "efficientnetb4": {
        "checkpoint_name": "EfficientNetB4_trial76_multiclass.weights.h5",
        "backbone": EfficientNetB4,
        "preprocess": efficientnet_preprocess,
        "dense_units_1": 512,
        "dropout_rate_1": 0.461749,
        "dropout_rate_2": 0.388531,
        "weight_decay": 0.000299,
    },
    "efficientnetb0": {
        "checkpoint_name": "EfficientNetB0_trial32_multiclass.weights.h5",
        "backbone": EfficientNetB0,
        "preprocess": efficientnet_preprocess,
        "dense_units_1": 128,
        "dropout_rate_1": 0.5607405964477445,
        "dropout_rate_2": 0.178907714813257,
        "weight_decay": 1.966540708687159e-05,
    },
    "efficientnetb2": {
        "checkpoint_name": "EfficientNetB2_trial13_multiclass.weights.h5",
        "backbone": EfficientNetB2,
        "preprocess": efficientnet_preprocess,
        "dense_units_1": 256,
        "dropout_rate_1": 0.3251193270135624,
        "dropout_rate_2": 0.1302163660163839,
        "weight_decay": 4.379057865130426e-05,
    },
    "efficientnetb3": {
        "checkpoint_name": "EfficientNetB3_trial16_multiclass.weights.h5",
        "backbone": EfficientNetB3,
        "preprocess": efficientnet_preprocess,
        "dense_units_1": 128,
        "dropout_rate_1": 0.4475978899657419,
        "dropout_rate_2": 0.1013585542518479,
        "weight_decay": 3.222553811629003e-05,
    },
    "vgg19": {
        "checkpoint_name": "VGG19_trial16_multiclass.weights.h5",
        "backbone": VGG19,
        "preprocess": vgg19_preprocess,
        "dense_units_1": 128,
        "dropout_rate_1": 0.4347329684490993,
        "dropout_rate_2": 0.2848271648165917,
        "weight_decay": 6.751382027686739e-05,
    },
    "resnet50": {
        "checkpoint_name": "ResNet50_trial2_multiclass.weights.h5",
        "backbone": ResNet50,
        "preprocess": resnet50_preprocess,
        "dense_units_1": 512,
        "dropout_rate_1": 0.4099085529881075,
        "dropout_rate_2": 0.2368209952651108,
        "weight_decay": 1.349283426801323e-05,
    },
    "resnet101": {
        "checkpoint_name": "ResNet101_trial11_multiclass.weights.h5",
        "backbone": ResNet101,
        "preprocess": resnet_preprocess,
        "dense_units_1": 512,
        "dropout_rate_1": 0.4949869266172086,
        "dropout_rate_2": 0.2913588835633957,
        "weight_decay": 1.410320732539037e-05,
    },
    "mobilenetv2": {
        "checkpoint_name": "MobileNetV2_trial24_multiclass.weights.h5",
        "backbone": MobileNetV2,
        "preprocess": mobilenetv2_preprocess,
        "dense_units_1": 512,
        "dropout_rate_1": 0.5216599755965802,
        "dropout_rate_2": 0.1626622685731078,
        "weight_decay": 0.0001837021433445422,
    },
    "inceptionv3": {
        "checkpoint_name": "InceptionV3_trial0_multiclass.weights.h5",
        "backbone": InceptionV3,
        "preprocess": inceptionv3_preprocess,
        "dense_units_1": 128,
        "dropout_rate_1": 0.5852142919229748,
        "dropout_rate_2": 0.3195981825434215,
        "weight_decay": 1.099433557476619e-05,
    },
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


def load_dataset_with_filenames(folder):
    """Carrega imagens no mesmo formato do treino CNN (BGR2RGB, resize 224).
    Retorna (imagens uint8, labels, lista de filenames)."""
    images, labels, fnames = [], [], []
    for label, classe in enumerate(CLASSES):
        path = os.path.join(folder, classe)
        if not os.path.isdir(path):
            logger.warning(f"Pasta inexistente: {path}")
            continue
        for img_name in sorted(os.listdir(path)):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                logger.warning(f"Falha ao ler imagem: {img_path}")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(label)
            fnames.append(img_name)
    return np.array(images), np.array(labels), fnames


def build_cnn_model(cfg):
    """Reconstroi exatamente a arquitetura usada no treino Optuna CNN."""
    l2 = tf.keras.regularizers.l2(cfg["weight_decay"]) if cfg["weight_decay"] > 0 else None
    base_model = cfg["backbone"](
        weights="imagenet", include_top=False,
        input_tensor=Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    )
    model = Sequential()
    model.add(base_model)
    model.add(GlobalAveragePooling2D())
    model.add(Dense(cfg["dense_units_1"], activation="relu", kernel_regularizer=l2))
    model.add(Dropout(cfg["dropout_rate_1"]))
    model.add(Dense(cfg["dense_units_1"] // 2, activation="relu", kernel_regularizer=l2))
    model.add(Dropout(cfg["dropout_rate_2"]))
    model.add(Dense(len(CLASSES), activation="softmax"))
    return model


def extract_one_model(model_key, cfg, val_dir, test_dir):
    """Extrai e salva probabilidades val/test de um modelo CNN."""
    logger.info(f"\n===== CNN: {model_key} =====")
    ckpt_path = os.path.join(WEIGHTS_DIR, cfg["checkpoint_name"])
    if not os.path.exists(ckpt_path):
        logger.error(f"Checkpoint NAO ENCONTRADO: {ckpt_path} -- pulando {model_key}")
        return False

    logger.info(f"Checkpoint: {ckpt_path}")

    # Limpeza de sessao antes de cada modelo (resiliencia TF)
    K.clear_session()
    gc.collect()
    try:
        model = build_cnn_model(cfg)
        model.load_weights(ckpt_path)
        logger.info(f"Modelo {model_key} carregado com sucesso.")
    except Exception as e:
        K.clear_session()
        gc.collect()
        logger.error(f"Falha ao carregar {model_key}: {traceback.format_exc()}")
        return False

    for split_name, split_dir in [("val", val_dir), ("test", test_dir)]:
        try:
            imgs, labels, fnames = load_dataset_with_filenames(split_dir)
            logger.info(f"[{model_key}][{split_name}] imagens={len(imgs)} labels={len(labels)}")
            if len(imgs) == 0:
                raise RuntimeError(f"Nenhuma imagem carregada para {split_name}")

            # Pre-processamento identico ao treino
            X = cfg["preprocess"](imgs.astype("float32"))
            probs = model.predict(X, batch_size=BATCH_SIZE, verbose=0)
            logger.info(f"[{model_key}][{split_name}] probs shape={probs.shape}")

            df = pd.DataFrame(probs, columns=CLASSES)
            df.insert(0, "filename", fnames)
            df.insert(1, "label", labels)

            out_path = os.path.join(OUT_DIR, f"probs_{split_name}_{model_key}.csv")
            df.to_csv(out_path, index=False)
            logger.info(f"[{model_key}][{split_name}] salvo em {out_path} ({len(df)} linhas)")
        except Exception as e:
            logger.error(f"Falha na inferencia {model_key}/{split_name}: {traceback.format_exc()}")

    del model
    K.clear_session()
    gc.collect()
    return True


def main():
    global logger
    logger = setup_logging()

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="Chaves de modelos a extrair (ex.: --only efficientnetb0 vgg19). Padrao: todos.")
    args = ap.parse_args()

    logger.info("=" * 78)
    logger.info("SCRIPT 1 - EXTRACAO DE PROBABILIDADES CNN (TensorFlow/Keras)")
    logger.info(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"PROJ_ROOT={PROJ_ROOT}")
    logger.info(f"DATASET_DIR={DATASET_DIR}")
    logger.info(f"WEIGHTS_DIR={WEIGHTS_DIR}")
    logger.info(f"OUT_DIR={OUT_DIR}")
    logger.info(f"GPU: {len(tf.config.list_physical_devices('GPU'))} dispositivo(s) TF")
    logger.info("=" * 78)

    os.makedirs(OUT_DIR, exist_ok=True)

    val_dir = os.path.join(DATASET_DIR, "val")
    test_dir = os.path.join(DATASET_DIR, "test")
    if not os.path.isdir(val_dir) or not os.path.isdir(test_dir):
        logger.error(f"Dataset_Split nao encontrado em {DATASET_DIR}")
        return

    # Localizacao dos checkpoints (Etapa 0)
    logger.info("\n--- VARREDURA DE CHECKPOINTS CNN ---")
    for model_key, cfg in MODEL_CONFIGS.items():
        ckpt = os.path.join(WEIGHTS_DIR, cfg["checkpoint_name"])
        found = os.path.exists(ckpt)
        logger.info(f"  {model_key}: {'OK ' if found else 'FALTANDO'} {ckpt}")
        if not found:
            # Busca alternativa por glob
            hits = glob.glob(os.path.join(WEIGHTS_DIR, f"*{model_key}*trial136*")) + \
                   glob.glob(os.path.join(WEIGHTS_DIR, f"*{model_key}*trial29*"))
            logger.info(f"    Alternativas por glob: {hits}")

    # Executa extracao (cada modelo em try/except amplo)
    results = {}
    models_to_run = dict(MODEL_CONFIGS)
    if args.only:
        models_to_run = {k: cfg for k, cfg in MODEL_CONFIGS.items() if k in args.only}
        logger.info(f"\n--- FILTRO --only aplicado: {list(models_to_run.keys())} ---")
    for model_key, cfg in models_to_run.items():
        try:
            results[model_key] = extract_one_model(model_key, cfg, val_dir, test_dir)
        except Exception as e:
            logger.error(f"Erro critico no modelo {model_key}: {traceback.format_exc()}")
            results[model_key] = False

    logger.info("\n===== RESUMO SCRIPT 1 =====")
    for k, ok in results.items():
        logger.info(f"  {k}: {'OK' if ok else 'FALHOU'}")
    logger.info("Script 1 concluido.")


if __name__ == "__main__":
    main()
