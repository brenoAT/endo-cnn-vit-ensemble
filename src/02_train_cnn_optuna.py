"""
Optuna Multiclass - Resultado Oficial Geral
============================================
Dataset: Dataset_Split (raw, sem Retinex)
Backbones: InceptionV3, ResNet50, ResNet101, MobileNetV2,
           EfficientNetB0-B4, VGG19 (50 trials cada)
           DenseNet121 (150 trials ao final)
Reprodutibilidade: seeds fixos em todas as camadas
"""

import os
os.environ['PYTHONHASHSEED'] = '42'
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

import random
random.seed(42)

import numpy as np
np.random.seed(42)

import tensorflow as tf
tf.random.set_seed(42)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

import optuna
import pandas as pd
import cv2
import gc
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras import backend as K
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    confusion_matrix, roc_auc_score, average_precision_score
)
from sklearn.preprocessing import label_binarize

optuna.logging.set_verbosity(optuna.logging.WARNING)

CLASSES = [
    "esophagitis",
    "dyed-resection-margins",
    "polyps",
    "dyed-lifted-polyps",
    "ulcerative-colitis",
]
BASE_DIR = "Dataset_Split"
MELHOR_CANAIS = ["rgb_r", "rgb_g", "rgb_b"]
N_TRIALS_PADRAO = 50
N_TRIALS_DENSENET = 150
EPOCHS = 50
OUTPUT_XLSX = "RESULTADO_OFICIAL_OPTUNA_MULTICLASS.xlsx"

INPUT_SIZE = 224

BACKBONE_CATALOG = {
    "InceptionV3": {
        "module": "tensorflow.keras.applications",
        "class_name": "InceptionV3",
        "preprocess_module": "tensorflow.keras.applications.inception_v3",
    },
    "ResNet50": {
        "module": "tensorflow.keras.applications",
        "class_name": "ResNet50",
        "preprocess_module": "tensorflow.keras.applications.resnet50",
    },
    "ResNet101": {
        "module": "tensorflow.keras.applications",
        "class_name": "ResNet101",
        "preprocess_module": "tensorflow.keras.applications.resnet",
    },
    "MobileNetV2": {
        "module": "tensorflow.keras.applications",
        "class_name": "MobileNetV2",
        "preprocess_module": "tensorflow.keras.applications.mobilenet_v2",
    },
    "EfficientNetB0": {
        "module": "tensorflow.keras.applications",
        "class_name": "EfficientNetB0",
        "preprocess_module": "tensorflow.keras.applications.efficientnet",
    },
    "EfficientNetB1": {
        "module": "tensorflow.keras.applications",
        "class_name": "EfficientNetB1",
        "preprocess_module": "tensorflow.keras.applications.efficientnet",
    },
    "EfficientNetB2": {
        "module": "tensorflow.keras.applications",
        "class_name": "EfficientNetB2",
        "preprocess_module": "tensorflow.keras.applications.efficientnet",
    },
    "EfficientNetB3": {
        "module": "tensorflow.keras.applications",
        "class_name": "EfficientNetB3",
        "preprocess_module": "tensorflow.keras.applications.efficientnet",
    },
    "EfficientNetB4": {
        "module": "tensorflow.keras.applications",
        "class_name": "EfficientNetB4",
        "preprocess_module": "tensorflow.keras.applications.efficientnet",
    },
    "VGG19": {
        "module": "tensorflow.keras.applications",
        "class_name": "VGG19",
        "preprocess_module": "tensorflow.keras.applications.vgg19",
    },
}


def extract_selected_channels(images, canais):
    converted = []
    for img in images:
        chans = []
        if "rgb_r" in canais:
            chans.append(img[:, :, 0])
        if "rgb_g" in canais:
            chans.append(img[:, :, 1])
        if "rgb_b" in canais:
            chans.append(img[:, :, 2])
        if any(c in canais for c in ["hsv_h", "hsv_s", "hsv_v"]):
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            if "hsv_h" in canais:
                chans.append(hsv[:, :, 0])
            if "hsv_s" in canais:
                chans.append(hsv[:, :, 1])
            if "hsv_v" in canais:
                chans.append(hsv[:, :, 2])
        if any(c in canais for c in ["luv_l", "luv_u", "luv_v"]):
            luv = cv2.cvtColor(img, cv2.COLOR_RGB2LUV)
            if "luv_l" in canais:
                chans.append(luv[:, :, 0])
            if "luv_u" in canais:
                chans.append(luv[:, :, 1])
            if "luv_v" in canais:
                chans.append(luv[:, :, 2])
        converted.append(np.stack(chans, axis=-1))
    return np.array(converted)


def load_dataset(folder):
    images, labels = [], []
    if not os.path.exists(folder):
        print(f"ERRO: pasta nao encontrada: {folder}")
        return np.array(images), np.array(labels)
    for label, classe in enumerate(CLASSES):
        path = os.path.join(folder, classe)
        if not os.path.exists(path):
            print(f"AVISO: subpasta nao encontrada: {path}")
            continue
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)


def carregar_dados(base_dir):
    print("\nCarregando datasets...")
    X_train_raw, y_train = load_dataset(os.path.join(base_dir, "train"))
    X_val_raw, y_val = load_dataset(os.path.join(base_dir, "val"))
    X_test_raw, y_test = load_dataset(os.path.join(base_dir, "test"))
    if X_train_raw.shape[0] == 0:
        raise ValueError("Nenhuma imagem carregada para treino.")
    print(f"Treino: {X_train_raw.shape} | Val: {X_val_raw.shape} | Teste: {X_test_raw.shape}")
    print("Extraindo canais...")
    X_train = extract_selected_channels(X_train_raw, MELHOR_CANAIS)
    X_val = extract_selected_channels(X_val_raw, MELHOR_CANAIS)
    X_test = extract_selected_channels(X_test_raw, MELHOR_CANAIS)
    del X_train_raw, X_val_raw, X_test_raw
    return X_train, y_train, X_val, y_val, X_test, y_test


def get_backbone_and_preprocess(backbone_name):
    info = BACKBONE_CATALOG[backbone_name]
    model_module = __import__(info["module"], fromlist=[info["class_name"]])
    model_class = getattr(model_module, info["class_name"])
    preprocess_module = __import__(info["preprocess_module"], fromlist=["preprocess_input"])
    preprocess_fn = getattr(preprocess_module, "preprocess_input")
    return model_class, preprocess_fn


class SparseMulticlassFocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, class_weight=None, num_classes=5, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.num_classes = num_classes
        if class_weight is None:
            alpha = [1.0] * num_classes
        else:
            pesos = [class_weight[i] for i in range(num_classes)]
            total = sum(pesos)
            alpha = [p / total for p in pesos]
        self.alpha = tf.constant(alpha, dtype=tf.float32)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_true_one_hot = tf.one_hot(tf.squeeze(y_true), depth=self.num_classes)
        y_true_one_hot = tf.cast(y_true_one_hot, tf.float32)
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        pt = tf.reduce_sum(y_true_one_hot * y_pred, axis=-1)
        alpha_t = tf.reduce_sum(y_true_one_hot * self.alpha, axis=-1)
        return -K.mean(alpha_t * K.pow(1.0 - pt, self.gamma) * K.log(pt))


def build_model(backbone_class, input_shape, class_weights=None, hparams=None):
    if hparams is None:
        hparams = {
            "learning_rate": 1e-4,
            "dropout_rate_1": 0.5,
            "dropout_rate_2": 0.3,
            "gamma": 2.0,
            "dense_units_1": 256,
            "weight_decay": 0.0,
        }

    l2 = tf.keras.regularizers.l2(hparams["weight_decay"]) if hparams["weight_decay"] > 0 else None

    base_model = backbone_class(
        weights="imagenet", include_top=False,
        input_tensor=Input(shape=input_shape)
    )
    base_model.trainable = True

    model = Sequential()
    model.add(base_model)
    model.add(GlobalAveragePooling2D())
    model.add(Dense(hparams["dense_units_1"], activation="relu", kernel_regularizer=l2))
    model.add(Dropout(hparams["dropout_rate_1"]))
    model.add(Dense(hparams["dense_units_1"] // 2, activation="relu", kernel_regularizer=l2))
    model.add(Dropout(hparams["dropout_rate_2"]))
    model.add(Dense(len(CLASSES), activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=hparams["learning_rate"]),
        loss=SparseMulticlassFocalLoss(
            gamma=hparams["gamma"],
            class_weight=class_weights,
            num_classes=len(CLASSES),
        ),
        metrics=["accuracy"],
    )
    return model


class OptunaPruningCallback(tf.keras.callbacks.Callback):
    def __init__(self, trial, X_val, y_val, report_freq=1):
        super().__init__()
        self.trial = trial
        self.X_val = X_val
        self.y_val = y_val
        self.report_freq = report_freq
        self.best_f1 = 0.0

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.report_freq != 0:
            return
        try:
            y_pred_probs = self.model.predict(self.X_val, batch_size=16, verbose=0)
        except Exception as e:
            print(f"\n   [Optuna] ERRO na predicao (epoca {epoch+1}): {e}")
            raise optuna.exceptions.TrialPruned(f"Falha na predicao: {e}")
        y_pred_labels = np.argmax(y_pred_probs, axis=1)
        current_f1 = f1_score(self.y_val, y_pred_labels, average="macro", zero_division=0)
        if current_f1 > self.best_f1:
            self.best_f1 = current_f1
        self.trial.report(current_f1, step=epoch)
        print(f"\n   [Optuna] Epoca {epoch + 1} | F1-macro val: {current_f1:.4f} | Melhor: {self.best_f1:.4f}")
        if self.trial.should_prune():
            print(f"\n   Trial PODADO na epoca {epoch + 1} (F1={current_f1:.4f})")
            raise optuna.exceptions.TrialPruned(f"Podado na epoca {epoch + 1} com F1={current_f1:.4f}")


def evaluate_model(
    backbone_name, backbone_class, preprocess_fn,
    X_train, y_train, X_val, y_val, X_test, y_test,
    nome, epochs=50, hparams=None, trial=None
):
    K.clear_session()
    gc.collect()

    if hparams is None:
        hparams = {
            "learning_rate": 1e-4,
            "dropout_rate_1": 0.5,
            "dropout_rate_2": 0.3,
            "gamma": 2.0,
            "dense_units_1": 256,
            "batch_size": 32,
            "weight_decay": 0.0,
        }
    batch_size = hparams.get("batch_size", 32)

    class_weights_array = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = dict(zip(np.unique(y_train), class_weights_array))

    class_counts = np.bincount(y_train)
    majority_class = np.argmax(class_counts)
    max_count = class_counts[majority_class]

    datagen = ImageDataGenerator(
        rotation_range=20, width_shift_range=0.1, height_shift_range=0.1,
        zoom_range=0.2, horizontal_flip=True,
    )

    precisou_augmentation = False
    X_aug_blocos, y_aug_blocos = [], []

    for cls in range(len(CLASSES)):
        if cls >= len(class_counts):
            continue
        count = class_counts[cls]
        if count == 0 or cls == majority_class:
            continue
        if max_count / count >= 1.5:
            precisou_augmentation = True
            print(f"Augmentation na classe {CLASSES[cls]}...")
            X_cls = X_train[y_train == cls]
            y_cls = y_train[y_train == cls]
            n_to_generate = max_count - count
            X_temp = np.zeros(
                (n_to_generate, X_train.shape[1], X_train.shape[2], X_train.shape[3]),
                dtype=X_train.dtype,
            )
            y_temp = np.zeros((n_to_generate,), dtype=y_train.dtype)
            aug_gen = datagen.flow(X_cls, y_cls, batch_size=64, shuffle=True, seed=42)
            for i in range(n_to_generate):
                x_batch, y_batch = next(aug_gen)
                X_temp[i] = x_batch[0]
                y_temp[i] = y_batch[0]
            X_aug_blocos.append(X_temp)
            y_aug_blocos.append(y_temp)

    if precisou_augmentation:
        X_train_bal = np.concatenate([X_train] + X_aug_blocos, axis=0)
        y_train_bal = np.concatenate([y_train] + y_aug_blocos, axis=0)
        idx = np.arange(len(X_train_bal))
        np.random.shuffle(idx)
        X_train_bal = X_train_bal[idx]
        y_train_bal = y_train_bal[idx]
    else:
        X_train_bal = X_train
        y_train_bal = y_train

    os.makedirs("weights", exist_ok=True)
    checkpoint_path = f"weights/{nome}_multiclass.weights.h5"

    model = build_model(backbone_class, X_train.shape[1:], class_weights, hparams=hparams)

    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_accuracy", mode="max",
        save_best_only=True, save_weights_only=True, verbose=1,
    )
    callbacks_list = [checkpoint]
    if trial is not None:
        pruning_cb = OptunaPruningCallback(trial=trial, X_val=X_val, y_val=y_val)
        callbacks_list.append(pruning_cb)

    train_generator = ImageDataGenerator().flow(
        X_train_bal, y_train_bal, batch_size=batch_size, shuffle=True, seed=42,
    )
    val_generator = ImageDataGenerator().flow(
        X_val, y_val, batch_size=batch_size, shuffle=False,
    )

    model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=callbacks_list,
        class_weight=class_weights,
        verbose=1,
    )

    model.load_weights(checkpoint_path)

    y_pred_probs = model.predict(X_val, batch_size=64)
    y_test_probs = model.predict(X_test, batch_size=64)

    os.makedirs("probs", exist_ok=True)
    np.save(f"probs/{nome}_multiclass_val_probs.npy", y_pred_probs)
    np.save(f"probs/{nome}_multiclass_test_probs.npy", y_test_probs)

    y_pred_labels = np.argmax(y_pred_probs, axis=1)

    acc = accuracy_score(y_val, y_pred_labels)
    recall = recall_score(y_val, y_pred_labels, average="macro", zero_division=0)
    precision = precision_score(y_val, y_pred_labels, average="macro", zero_division=0)
    f1 = f1_score(y_val, y_pred_labels, average="macro", zero_division=0)

    cm = confusion_matrix(y_val, y_pred_labels)
    especificidades = []
    for i in range(len(CLASSES)):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        especificidades.append(spec)
    specificity = np.mean(especificidades) if especificidades else 0.0

    y_val_bin = label_binarize(y_val, classes=list(range(len(CLASSES))))
    auc_roc = roc_auc_score(y_val_bin, y_pred_probs, multi_class="ovr", average="macro")
    auc_pr = average_precision_score(y_val_bin, y_pred_probs, average="macro")

    del y_pred_probs, y_pred_labels, X_train_bal, y_train_bal
    K.clear_session()
    del model
    gc.collect()

    return {
        "accuracy": acc,
        "recall": recall,
        "precision": precision,
        "f1-score": f1,
        "specificity": specificity,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
    }


def make_objective(backbone_name, backbone_class, preprocess_fn, X_train, y_train, X_val, y_val, X_test, y_test):
    # Reduz batch_size para modelos grandes (EfficientNetB2+ e VGG19)
    modelos_pesados = ["EfficientNetB2", "EfficientNetB3", "EfficientNetB4", "VGG19"]
    batch_opts = [16, 32] if backbone_name in modelos_pesados else [16, 32, 64]

    def objective(trial: optuna.Trial) -> float:
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        dropout_rate_1 = trial.suggest_float("dropout_rate_1", 0.3, 0.6)
        dropout_rate_2 = trial.suggest_float("dropout_rate_2", 0.1, 0.4)
        gamma = trial.suggest_float("gamma", 1.0, 4.0)
        dense_units_1 = trial.suggest_categorical("dense_units_1", [128, 256, 512])
        batch_size = trial.suggest_categorical("batch_size", batch_opts)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)

        hparams = {
            "learning_rate": learning_rate,
            "dropout_rate_1": dropout_rate_1,
            "dropout_rate_2": dropout_rate_2,
            "gamma": gamma,
            "dense_units_1": dense_units_1,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
        }

        print(f"\n{'=' * 60}")
        print(f"Trial #{trial.number} | {backbone_name}")
        for k, v in hparams.items():
            print(f"   {k:<20}: {v}")
        print(f"{'=' * 60}")

        try:
            resultado = evaluate_model(
                backbone_name=backbone_name,
                backbone_class=backbone_class,
                preprocess_fn=preprocess_fn,
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test,
                nome=f"{backbone_name}_trial{trial.number}",
                epochs=EPOCHS,
                hparams=hparams,
                trial=trial,
            )
        except optuna.exceptions.TrialPruned:
            print(f"   Trial #{trial.number} foi podado pelo HyperbandPruner.")
            raise
        except Exception as e:
            print(f"   Trial #{trial.number} falhou: {e}")
            raise optuna.exceptions.TrialPruned(f"Trial falhou: {e}")

        f1_macro = resultado["f1-score"]
        print(f"\n   Trial #{trial.number} | {backbone_name} | F1-macro = {f1_macro:.4f}")

        trial.set_user_attr("accuracy", resultado["accuracy"])
        trial.set_user_attr("auc_roc", resultado["auc_roc"])
        trial.set_user_attr("auc_pr", resultado["auc_pr"])
        trial.set_user_attr("specificity", resultado["specificity"])
        trial.set_user_attr("recall", resultado["recall"])
        trial.set_user_attr("precision", resultado["precision"])

        return f1_macro

    return objective


def trial_to_row(t):
    state = getattr(t.state, "name", str(t.state))
    row = {
        "trial_number": t.number,
        "state": state,
        "f1_macro_val": t.value if state == "COMPLETE" else None,
    }
    for p in ["learning_rate", "dropout_rate_1", "dropout_rate_2",
              "gamma", "dense_units_1", "batch_size", "weight_decay"]:
        row[p] = t.params.get(p, None)
    for m in ["accuracy", "auc_roc", "auc_pr", "specificity", "recall", "precision"]:
        row[m] = t.user_attrs.get(m, None)
    return row


def salvar_resultado_parcial(backbone_name, study):
    """Salva/atualiza a planilha Excel com os resultados do backbone atual."""
    try:
        existing = pd.read_excel(OUTPUT_XLSX, sheet_name=None) if os.path.exists(OUTPUT_XLSX) else {}
    except Exception:
        existing = {}

    df_all = pd.DataFrame([trial_to_row(t) for t in study.trials])
    df_all = df_all.sort_values("f1_macro_val", ascending=False, na_position="last").reset_index(drop=True)

    complete = df_all[df_all["state"] == "COMPLETE"]

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        for sheet_name, df_old in existing.items():
            if sheet_name != backbone_name:
                df_old.to_excel(writer, sheet_name=sheet_name, index=False)

        df_all.to_excel(writer, sheet_name=backbone_name, index=False)

        if not complete.empty:
            f1_vals = complete["f1_macro_val"].astype(float)
            stats = pd.DataFrame([{
                "rede": backbone_name,
                "trials_complete": len(complete),
                "trials_pruned": int((df_all["state"] == "PRUNED").sum()),
                "trials_failed": int((df_all["state"] == "FAIL").sum()),
                "f1_medio": f1_vals.mean(),
                "f1_std": f1_vals.std(),
                "f1_max": f1_vals.max(),
                "f1_min": f1_vals.min(),
                "f1_mediana": f1_vals.median(),
            }])
            stats.to_excel(writer, sheet_name=f"estatisticas_{backbone_name}", index=False)

    print(f"  -> Resultados parciais salvos em '{OUTPUT_XLSX}' (aba: {backbone_name})")


def run_backbone_study(backbone_name, backbone_class, preprocess_fn,
                        X_train, y_train, X_val, y_val, X_test, y_test,
                        n_trials, is_final_densenet=False):
    print(f"\n{'#' * 70}")
    print(f"# INICIANDO OPTUNA: {backbone_name} ({n_trials} trials)")
    print(f"{'#' * 70}")

    study_name = f"{backbone_name.lower()}_dataset_split_oficial"
    db_name = f"optuna_{backbone_name.lower()}_oficial.db"
    db_path = f"sqlite:///{db_name}"

    sampler = optuna.samplers.TPESampler(
        multivariate=True, n_startup_trials=10, seed=42
    )
    pruner = optuna.pruners.HyperbandPruner(
        min_resource=3, max_resource=EPOCHS, reduction_factor=3
    )

    study = optuna.create_study(
        study_name=study_name,
        storage=db_path,
        load_if_exists=True,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"\nEstudo '{study_name}' | Trials completos existentes: {completed}/{n_trials}")

    objective_fn = make_objective(
        backbone_name, backbone_class, preprocess_fn,
        X_train, y_train, X_val, y_val, X_test, y_test,
    )

    try:
        study.optimize(
            objective_fn,
            n_trials=n_trials,
            gc_after_trial=True,
            show_progress_bar=True,
        )
    except Exception as e:
        print(f"ERRO durante otimizacao de {backbone_name}: {e}")

    try:
        best = study.best_trial
        print(f"\n{'=' * 60}")
        print(f"MELHOR TRIAL #{best.number} | {backbone_name}")
        print(f"   F1-macro = {best.value:.4f}")
        print(f"\n   Hiperparametros:")
        for k, v in best.params.items():
            print(f"   {k:<20}: {v}")
        print(f"\n   Metricas:")
        for k, v in best.user_attrs.items():
            print(f"   {k:<20}: {v:.4f}")

        print(f"\nImportancia dos hiperparametros:")
        try:
            importances = optuna.importance.get_param_importances(study)
            for param, imp in importances.items():
                print(f"   {param:<20}: {imp:.4f}")
        except Exception as e:
            print(f"   (Nao foi possivel calcular: {e})")
    except ValueError:
        print(f"\n   ATENCAO: Nenhum trial completou para {backbone_name}.")
        print(f"   Trials totais: {len(study.trials)}")
        for t in study.trials:
            print(f"      Trial #{t.number}: state={t.state}")

    salvar_resultado_parcial(backbone_name, study)

    return study


def salvar_consolidado(estudos, melhor_densenet150=None):
    """Salva planilha consolidada com melhor de cada rede."""
    linhas = []
    for backbone_name, study in estudos.items():
        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not complete:
            continue
        best = study.best_trial
        linha = {
            "rede": backbone_name,
            "trials": len(complete),
            "melhor_trial": best.number,
            "f1_macro": best.value,
        }
        for p in ["learning_rate", "dropout_rate_1", "dropout_rate_2",
                   "gamma", "dense_units_1", "batch_size", "weight_decay"]:
            linha[p] = best.params.get(p, None)
        for m in ["accuracy", "auc_roc", "auc_pr", "specificity", "recall", "precision"]:
            linha[m] = best.user_attrs.get(m, None)
        linhas.append(linha)

    if melhor_densenet150:
        d150_complete = [t for t in melhor_densenet150.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if d150_complete:
            best = melhor_densenet150.best_trial
            linha_d150 = {
                "rede": "DenseNet121_150trials",
                "trials": len(d150_complete),
                "melhor_trial": best.number,
                "f1_macro": best.value,
            }
            for p in ["learning_rate", "dropout_rate_1", "dropout_rate_2",
                       "gamma", "dense_units_1", "batch_size", "weight_decay"]:
                linha_d150[p] = best.params.get(p, None)
            for m in ["accuracy", "auc_roc", "auc_pr", "specificity", "recall", "precision"]:
                linha_d150[m] = best.user_attrs.get(m, None)
            linhas.append(linha_d150)

    df_consolidado = pd.DataFrame(linhas)
    df_consolidado = df_consolidado.sort_values("f1_macro", ascending=False).reset_index(drop=True)

    try:
        existing = pd.read_excel(OUTPUT_XLSX, sheet_name=None) if os.path.exists(OUTPUT_XLSX) else {}
    except Exception:
        existing = {}

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        for sheet_name, df_old in existing.items():
            if sheet_name != "consolidado_melhores":
                df_old.to_excel(writer, sheet_name=sheet_name, index=False)
        df_consolidado.to_excel(writer, sheet_name="consolidado_melhores", index=False)

    print(f"\nConsolidado salvo em '{OUTPUT_XLSX}' (aba: consolidado_melhores)")


def aplicar_preprocessamento(X_train, X_val, X_test, preprocess_fn, backbone_name):
    """Aplica o preprocess_input especifico de cada backbone."""
    print(f"\nAplicando preprocess_input do {backbone_name}...")
    X_train_p = preprocess_fn(X_train.astype('float32'))
    X_val_p = preprocess_fn(X_val.astype('float32'))
    X_test_p = preprocess_fn(X_test.astype('float32'))
    return X_train_p, X_val_p, X_test_p


def main():
    print("=" * 70)
    print("OPTUNA MULTICLASS - RESULTADO OFICIAL GERAL")
    print(f"Dataset: {BASE_DIR}  |  Epochs: {EPOCHS}")
    print("Backbones: InceptionV3, ResNet50, ResNet101, MobileNetV2,")
    print("           EfficientNetB0-B4, VGG19 (50 trials cada)")
    print("           DenseNet121 (150 trials ao final)")
    print("Seeds: PYTHONHASHSEED=42, random=42, np=42, tf=42")
    print("=" * 70)

    backbones_to_run = [
        "InceptionV3",
        "ResNet50",
        "ResNet101",
        "MobileNetV2",
        "EfficientNetB0",
        "EfficientNetB1",
        "EfficientNetB2",
        "EfficientNetB3",
        "EfficientNetB4",
        "VGG19",
    ]

    X_train, y_train, X_val, y_val, X_test, y_test = carregar_dados(BASE_DIR)

    estudos = {}

    for backbone_name in backbones_to_run:
        print(f"\n{'=' * 70}")
        print(f"PREPARANDO BACKBONE: {backbone_name}")
        print(f"{'=' * 70}")

        backbone_class, preprocess_fn = get_backbone_and_preprocess(backbone_name)

        X_train_p, X_val_p, X_test_p = aplicar_preprocessamento(
            X_train.copy(), X_val.copy(), X_test.copy(),
            preprocess_fn, backbone_name
        )

        study = run_backbone_study(
            backbone_name, backbone_class, preprocess_fn,
            X_train_p, y_train, X_val_p, y_val, X_test_p, y_test,
            n_trials=N_TRIALS_PADRAO,
        )

        estudos[backbone_name] = study

        salvar_consolidado(estudos)

        K.clear_session()
        gc.collect()

    del backbones_to_run

    print(f"\n{'=' * 70}")
    print(f"10 REDES CONCLUIDAS! INICIANDO DENSENET121 COM 150 TRIALS...")
    print(f"{'=' * 70}")

    backbone_class, preprocess_fn = get_backbone_and_preprocess("DenseNet121")

    X_train_d, X_val_d, X_test_d = aplicar_preprocessamento(
        X_train, X_val, X_test, preprocess_fn, "DenseNet121"
    )

    study_densenet150 = run_backbone_study(
        "DenseNet121", backbone_class, preprocess_fn,
        X_train_d, y_train, X_val_d, y_val, X_test_d, y_test,
        n_trials=N_TRIALS_DENSENET,
        is_final_densenet=True,
    )

    estudos["DenseNet121_150trials"] = study_densenet150
    salvar_consolidado(estudos, melhor_densenet150=study_densenet150)

    print(f"\n{'=' * 70}")
    print("ESTUDO OFICIAL GERAL CONCLUIDO!")
    print(f"Resultados finais salvos em '{OUTPUT_XLSX}'")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
