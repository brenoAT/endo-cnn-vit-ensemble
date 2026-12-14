"""
Script 3 - run_ensemble.py
===========================
Estagio 2 - Ensemble CNN + ViT (Fusao de Paradigmas)

Roda em ambiente PURO numpy/pandas/sklearn/scipy (SEM importar TensorFlow
nem PyTorch -- arquivos de probabilidade ja estao em disco).

Le os 8 CSVs gerados pelos Scripts 1 e 2 (4 modelos x val/test), faz a fusao
pelas 3 tecnicas de ensemble (soft voting, weighted voting, stacking), avalia
os 4 modelos individuais + 3 ensembles no conjunto de teste (uma unica vez),
executa os testes estatisticos (bootstrap pareado com 2000 reamostragens) e
gera os 3 entregaveis:
  - ensemble_benchmark_results.xlsx
  - relatorio_ensemble_resultados.txt
  - relatorio_logica_ensemble.txt

REQUISITOS CRITICOS:
  * Merge dos 4 conjuntos por filename (pandas.merge on='filename', how='inner').
  * assert do numero de linhas = 375 (teste) e 375 (validacao). Se divergir,
    para a etapa e registra no log a divergencia de splits entre pipelines.
  * Classes alinhadas por NOME (a CNN salvou colunas na ordem CLASSES do
    TensorFlow; os ViTs salvaram na ordem alfabetica do ImageFolder). Todas
    as probabilidades sao reordenadas para a ordem canonica CLASSES_CNN.
  * Seeds = 42 em folds de CV, GridSearchCV e bootstrap.
  * Resiliencia: se faltar algum CSV, roda com os modelos disponiveis.
"""

import os
import sys
import glob
import logging
import traceback
from datetime import datetime
from itertools import combinations_with_replacement
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from scipy.optimize import minimize

np.random.seed(42)
SEED = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATASET_DIR = os.path.join(PROJ_ROOT, "Dataset_Split")
PROBS_DIR = os.path.join(PROJ_ROOT, "probs")
RESULTS_DIR = os.path.join(PROJ_ROOT, "results")
LOG_FILE = os.path.join(RESULTS_DIR, "ensemble_log.txt")

XLSX_OUT = os.path.join(RESULTS_DIR, "ensemble_benchmark_results.xlsx")
REPORT_RESULTADOS = os.path.join(RESULTS_DIR, "relatorio_ensemble_resultados.txt")
REPORT_LOGICA = os.path.join(RESULTS_DIR, "relatorio_logica_ensemble.txt")

# Ordem canonica das classes (mesma do pipeline CNN, usada no relatorio final)
CLASSES_CNN = ["esophagitis", "dyed-resection-margins", "polyps",
               "dyed-lifted-polyps", "ulcerative-colitis"]

# Modelos esperados: nome CSV curto -> nome de exibicao
EXPECTED_MODELS = {
    "densenet121": "DenseNet121 (CNN)",
    "efficientnetb1": "EfficientNetB1 (CNN)",
    "pit_s_224": "pit_s_224 (ViT)",
    "swin_tiny_patch4_window7_224": "swin_tiny_patch4_window7_224 (ViT)",
}

N_BOOTSTRAP = 2000
K_FOLDS = 5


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


# ---------------------------------------------------------------------------
# Carregamento e alinhamento
# ---------------------------------------------------------------------------
def load_model_probs(split, model_key):
    """Le um CSV de probabilidades e devolve (df com filename, probs ordenadas
    na ordem canonica CLASSES_CNN, y_true derivado do label)."""
    path = os.path.join(PROBS_DIR, f"probs_{split}_{model_key}.csv")
    if not os.path.exists(path):
        logger.warning(f"  CSV ausente: {path}")
        return None
    df = pd.read_csv(path)
    if "filename" not in df.columns:
        logger.error(f"  CSV sem coluna filename: {path}")
        return None
    # Reordena colunas de classe para a ordem canonica (alinhamento por NOME)
    missing = [c for c in CLASSES_CNN if c not in df.columns]
    if missing:
        logger.error(f"  CSV {path} nao contem as classes canonicas: {missing}")
        return None
    df = df[["filename"] + CLASSES_CNN].copy()
    return df


def build_ground_truth(split):
    """Constroi y_true (indice na ordem canonica) para cada filename, lendo a
    estrutura de pastas do Dataset_Split original.

    Fallback (repositorio leve, sem imagens): se Dataset_Split/<split> nao
    existir, reconstroi y_true a partir da coluna `label` do CSV da CNN de
    referencia (gerada por extract_probs_cnn.py na ordem canonica CLASSES_CNN)."""
    base = os.path.join(DATASET_DIR, split)
    class_to_idx = {c: i for i, c in enumerate(CLASSES_CNN)}
    gt = {}
    if os.path.isdir(base):
        for classe in CLASSES_CNN:
            folder = os.path.join(base, classe)
            if not os.path.isdir(folder):
                continue
            for f in os.listdir(folder):
                gt[f] = class_to_idx[classe]
        if gt:
            return gt
    ref_csv = os.path.join(PROBS_DIR, f"probs_{split}_densenet121.csv")
    if os.path.exists(ref_csv):
        ref_df = pd.read_csv(ref_csv, usecols=["filename", "label"])
        return dict(zip(ref_df["filename"], ref_df["label"].astype(int)))
    raise FileNotFoundError(
        f"Ground truth indisponivel: Dataset_Split/{split} ausente e {ref_csv} nao encontrado."
    )


# ---------------------------------------------------------------------------
# Tecnicas de ensemble
# ---------------------------------------------------------------------------
def soft_voting(probs_list):
    """Media aritmetica simples das probabilidades. Sem parametros."""
    P = np.mean(probs_list, axis=0)
    return P


def _f1_macro_of_weights(w, probs_stack, y):
    """F1-macro da combinacao ponderada das probabilidades (softmax renormalizado)."""
    P = np.tensordot(probs_stack, w, axes=(0, 0))
    pred = np.argmax(P, axis=1)
    return f1_score(y, pred, average="macro", zero_division=0)


def _optimize_weights_on(probs_stack, y):
    """Otimiza pesos (soma=1, wi>=0) maximizando F1-macro.
    Estrategia: busca em grade grossa no simplex + refinamento local (Powell),
    que funciona bem com funcao-objetivo nao-suave (F1 e piecewise-constante)."""
    n_models = probs_stack.shape[0]
    best_w, best_f1 = None, -1.0

    # 1) Grade grossa: combos de pesos em passos de 0.2 no simplex
    steps = 5  # 0,0.2,0.4,0.6,0.8,1.0
    grid_values = np.arange(0, steps + 1) / steps
    for combo in combinations_with_replacement(range(steps + 1), n_models):
        if sum(combo) != steps:
            continue
        w = np.array(combo, dtype=float) / steps
        if w.sum() == 0:
            continue
        f1v = _f1_macro_of_weights(w, probs_stack, y)
        if f1v > best_f1:
            best_f1 = f1v
            best_w = w.copy()

    # 2) Refinamento local via Powell a partir do melhor ponto da grade
    def neg_f1(w):
        w = np.abs(w)
        w = w / w.sum()
        return -_f1_macro_of_weights(w, probs_stack, y)

    x0 = best_w.copy()
    res = minimize(neg_f1, x0, method="Powell",
                   options={"maxiter": 500, "xtol": 1e-4, "ftol": 1e-4})
    refined = np.abs(res.x)
    refined = refined / refined.sum()
    f1_ref = _f1_macro_of_weights(refined, probs_stack, y)
    if f1_ref >= best_f1:
        best_w, best_f1 = refined, f1_ref
    return best_w, best_f1


def weighted_voting_cv(probs_list, y):
    """Calibra pesos com k-fold CV dentro do conjunto de validacao.
    Em cada fold otimiza pesos nos 4/5 de treino e avalia no 1/5 restante.
    Pesos finais = media dos pesos otimizados nos 5 folds (normalizada)."""
    probs_stack = np.stack(probs_list, axis=0)  # (n_models, n, 5)
    n = len(y)
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    fold_weights, fold_f1 = [], []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n), y)):
        w_fold, f1_fold = _optimize_weights_on(probs_stack[:, tr_idx], y[tr_idx])
        fold_weights.append(w_fold)
        # F1 no fold de validacao (diagnostico de overfitting da calibracao)
        P_val = np.tensordot(probs_stack[:, va_idx], w_fold, axes=(0, 0))
        pred_val = np.argmax(P_val, axis=1)
        fold_f1.append(f1_score(y[va_idx], pred_val, average="macro", zero_division=0))
        logger.info(f"    Fold {fold_idx+1}: w={np.round(w_fold,4).tolist()} | F1_fold={fold_f1[-1]:.4f} | F1_treino={f1_fold:.4f}")

    final_w = np.mean(fold_weights, axis=0)
    final_w = final_w / final_w.sum()
    logger.info(f"    Pesos finais (media dos {K_FOLDS} folds): {np.round(final_w,4).tolist()}")
    return final_w, fold_weights, fold_f1


def stacking(probs_list, y, return_cv_f1=True):
    """Meta-learner: LogisticRegression L2 sobre as 20 features concatenadas
    (4 modelos x 5 classes). C escolhido por GridSearchCV (5-fold) na validacao.
    Retorna (modelo treinado no val inteiro, melhor C, F1 medio do CV interno)."""
    X = np.concatenate(probs_list, axis=1)  # (n, 20)
    param_grid = {"C": [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]}
    base = LogisticRegression(
        penalty="l2", solver="lbfgs", max_iter=5000,
        multi_class="multinomial", random_state=SEED
    )
    gs = GridSearchCV(
        base, param_grid, scoring="f1_macro", cv=StratifiedKFold(
            n_splits=K_FOLDS, shuffle=True, random_state=SEED),
        n_jobs=1, refit=True, verbose=0,
    )
    gs.fit(X, y)
    best_c = gs.best_params_["C"]
    cv_f1 = gs.best_score_
    logger.info(f"    Stacking: melhor C={best_c} | F1-macro CV interno (val)={cv_f1:.4f}")
    if return_cv_f1:
        return gs.best_estimator_, best_c, cv_f1
    return gs.best_estimator_, best_c


# ---------------------------------------------------------------------------
# Avaliacao e bootstrap
# ---------------------------------------------------------------------------
def evaluate_candidate(P_probs, y_true):
    """Metricas completas de um candidato sobre um conjunto."""
    pred = np.argmax(P_probs, axis=1)
    return {
        "acuracia": accuracy_score(y_true, pred),
        "f1_macro": f1_score(y_true, pred, average="macro", zero_division=0),
        "precisao": precision_score(y_true, pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, pred, average="macro", zero_division=0),
        "y_pred": pred,
        "cm": confusion_matrix(y_true, pred, labels=list(range(len(CLASSES_CNN)))),
    }


def bootstrap_ci_unpaired(P_probs, y_true, n_boot=N_BOOTSTRAP, seed=SEED):
    """IC95% (bootstrap nao-pareado) do F1-macro de um candidato isolado."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pred = np.argmax(P_probs, axis=1)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats.append(f1_score(y_true[idx], pred[idx], average="macro", zero_division=0))
    return np.percentile(stats, 2.5), np.percentile(stats, 97.5)


def paired_bootstrap(P_a, P_b, y_true, n_boot=N_BOOTSTRAP, seed=SEED):
    """Bootstrap pareado: reamostra os MESMOS indices para os dois lados.
    delta = F1_macro(A) - F1_macro(B) em cada reamostragem.
    Retorna (delta_medio, ic_low, ic_high, significativo)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pred_a = np.argmax(P_a, axis=1)
    pred_b = np.argmax(P_b, axis=1)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1a = f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
        f1b = f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
        deltas.append(f1a - f1b)
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    significant = not (lo <= 0 <= hi)
    return float(deltas.mean()), float(lo), float(hi), significant


def f1_per_class(P_probs, y_true):
    pred = np.argmax(P_probs, axis=1)
    return f1_score(y_true, pred, average=None, labels=list(range(len(CLASSES_CNN))), zero_division=0)


# ---------------------------------------------------------------------------
# Relatorios
# ---------------------------------------------------------------------------
def build_spreadsheet(rows):
    df = pd.DataFrame(rows, columns=[
        "Nome", "Tipo", "Tecnica", "Acuracia", "F1_Macro", "Precisao", "Recall",
        "F1_Macro_IC95_Lower", "F1_Macro_IC95_Upper",
        "Diferenca_Significativa_vs_DenseNet121",
    ])
    with pd.ExcelWriter(XLSX_OUT, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="benchmark_ensemble", index=False)
    logger.info(f"Planilha salva em {XLSX_OUT}")


def build_result_report(res, candidates, comparisons, per_class_best, conclusion):
    L = []
    L.append("=" * 78)
    L.append("RELATORIO DE RESULTADOS - ENSEMBLE CNN + ViT (ESTAGIO 2)")
    L.append("=" * 78)
    L.append(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"Seed: {SEED} | Bootstrap: {N_BOOTSTRAP} reamostragens | Teste: {len(res['y_true'])} imagens")
    L.append(f"Modelos no ensemble: {', '.join(res['model_keys_used'])}")
    if res["excluded_models"]:
        L.append(f"Modelos EXCLUIDOS (falha na extracao): {', '.join(res['excluded_models'])}")
    L.append("")

    L.append("-" * 78)
    L.append("1. RANKING COMPLETO DOS 7 CANDIDATOS POR F1-MACRO (TESTE)")
    L.append("-" * 78)
    L.append(f"{'#':<3}{'Candidato':<34}{'Tipo':<12}{'Tecnica':<12}{'Acc':<8}{'F1-macro':<10}{'Prec':<8}{'Recall':<8}")
    L.append("-" * 78)
    ranked = sorted(candidates, key=lambda c: c["metrics"]["f1_macro"], reverse=True)
    for i, c in enumerate(ranked, 1):
        m = c["metrics"]
        L.append(f"{i:<3}{c['nome'][:32]:<34}{c['tipo']:<12}{c['tecnica']:<12}"
                 f"{m['acuracia']:<8.4f}{m['f1_macro']:<10.4f}{m['precisao']:<8.4f}{m['recall']:<8.4f}")
    L.append("")

    L.append("-" * 78)
    L.append("2. TABELA COMPARATIVA: ENSEMBLE vs MELHOR COMPONENTE INDIVIDUAL")
    L.append("-" * 78)
    indiv = [c for c in candidates if c["tipo"] == "Individual"]
    ensem = [c for c in candidates if c["tipo"] == "Ensemble"]
    best_ind = max(indiv, key=lambda c: c["metrics"]["f1_macro"]) if indiv else None
    L.append(f"{'Ensemble':<34}{'F1':<10}{'MelhorIndividual':<30}{'F1':<10}{'Ganho':<10}")
    L.append("-" * 78)
    for e in ensem:
        ref = best_ind
        gain = e["metrics"]["f1_macro"] - ref["metrics"]["f1_macro"]
        L.append(f"{e['nome'][:32]:<34}{e['metrics']['f1_macro']:<10.4f}"
                 f"{ref['nome'][:28]:<30}{ref['metrics']['f1_macro']:<10.4f}{gain:<+10.4f}")
    L.append("")

    L.append("-" * 78)
    L.append("3. TESTES DE BOOTSTRAP PAREADO (delta = F1_A - F1_B, IC95%)")
    L.append("-" * 78)
    L.append(f"Numero de reamostragens: {N_BOOTSTRAP}. Significativo se 0 NAO pertencer ao IC95%.")
    L.append("")
    for comp in comparisons:
        L.append(f"  {comp['desc']}")
        L.append(f"    delta medio = {comp['delta']:+.5f} | IC95% = [{comp['lo']:.5f}, {comp['hi']:.5f}]")
        L.append(f"    -> {'SIGNIFICATIVO' if comp['significant'] else 'NAO-SIGNIFICATIVO'}"
                 f" (intervalo {'NAO contem' if comp['significant'] else 'contem'} zero)")
        L.append("")

    L.append("-" * 78)
    L.append("4. MATRIZ DE CONFUSAO E F1 POR CLASSE - MELHOR CANDIDATO GERAL")
    L.append("-" * 78)
    L.append(f"Melhor candidato geral: {conclusion['best']['nome']} (F1-macro {conclusion['best']['metrics']['f1_macro']:.4f})")
    L.append("")
    cm = conclusion["best"]["metrics"]["cm"]
    L.append(f"{'':<26}" + "".join(f"{c:<20}" for c in CLASSES_CNN))
    for i, row in enumerate(cm):
        L.append(f"{CLASSES_CNN[i]:<26}" + "".join(f"{v:<20}" for v in row))
    L.append("")
    L.append("F1 por classe:")
    for i, cl in enumerate(CLASSES_CNN):
        L.append(f"  {cl:<26} F1 = {per_class_best[i]:.4f}")
    L.append("")

    L.append("-" * 78)
    L.append("5. CONCLUSAO")
    L.append("-" * 78)
    L.extend(conclusion["texto"])
    L.append("")
    L.append("=" * 78)

    report = "\n".join(L)
    with open(REPORT_RESULTADOS, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"Relatorio de resultados salvo em {REPORT_RESULTADOS}")


def build_logic_report(extra_info):
    """Relatorio metodologico/didatico (documento separado)."""
    L = []
    L.append("=" * 78)
    L.append("RELATORIO METODOLOGICO - LOGICA DO ENSEMBLE CNN + ViT (ESTAGIO 2)")
    L.append("=" * 78)
    L.append(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append("")

    L.append("1. AS 3 TECNICAS DE ENSEMBLE")
    L.append("-" * 78)
    L.append("")
    L.append("1.1 SOFT VOTING (media aritmetica simples)")
    L.append("    Matematicamente: dado um conjunto de N modelos, cada um fornecendo um vetor")
    L.append("    de probabilidades p_i(x) = [p_i1, ..., p_i5], a media e:")
    L.append("        P_soft(x) = (1/N) * soma_i p_i(x)")
    L.append("    A classe predita e argmax_c P_soft(x)_c. Nao ha nenhum parametro a calibrar,")
    L.append("    portanto nao existe risco de overfitting de pesos. Funciona melhor quando os")
    L.append("    modelos tem desempenhos parecidos e erros razoavelmente independentes; se um")
    L.append("    modelo for claramente inferior, a media simples o superrepresenta.")
    L.append("")
    L.append("1.2 WEIGHTED VOTING (media ponderada com pesos calibrados)")
    L.append("    Matematicamente: P_w(x) = soma_i w_i * p_i(x), com soma_i w_i = 1 e w_i >= 0.")
    L.append("    A classe predita e argmax_c P_w(x)_c. Os pesos permitem dar mais importancia")
    L.append("    aos modelos mais fortes. O problema e que ajustar 4 pesos em apenas 375")
    L.append("    imagens de validacao pode overfittar. Por isso os pesos sao calibrados via")
    L.append("    5-fold CV dentro da propria validacao (otimiza em 4/5, avalia no 1/5) e o")
    L.append("    peso final e a MEDIA dos pesos dos 5 folds. Funciona bem quando ha um ranking")
    L.append("    claro de qualidade entre os modelos, mas adiciona uma pequena capacidade de")
    L.append("    ajuste que precisa ser controlada (daí o CV).")
    L.append("")
    L.append("1.3 STACKING (meta-learner regularizado)")
    L.append("    Matematicamente: concatena-se as probabilidades dos 4 modelos em um vetor de")
    L.append("    20 features (4 x 5 classes) e treina-se um classificador de segundo nivel")
    L.append("    (LogisticRegression com regularizacao L2) sobre essas features, usando as")
    L.append("    classes verdadeiras como alvo. A escolha do hiperparametro C e feita por")
    L.append("    GridSearchCV (5-fold) dentro da validacao, nunca arbitraria. E a tecnica de")
    L.append("    MAIOR risco de overfitting das tres: 375 amostras para estimar um modelo")
    L.append("    sobre 20 features e pouco; a regularizacao L2 e a CV interna mitigam isso.")
    L.append("    Funciona melhor quando as relacoes entre as probabilidades dos modelos sao")
    L.append("    nao-lineares ou quando modelos bons sabem coisas que os outros nao veem.")
    L.append("")

    L.append("2. POR QUE ENSEMBLE CNN + ViT TEM MAIOR POTENCIAL DE GANHO")
    L.append("-" * 78)
    L.append("    O ganho de um ensemble depende da DIVERSIDADE DE ERRO, nao apenas da")
    L.append("    qualidade individual. CNNs (DenseNet121, EfficientNetB1) e Vision")
    L.append("    Transformers (pit_s_224, swin) tem vieses indutivos muito diferentes:")
    L.append("    CNNs exploram principalmente correlacoes locais por convolucao, enquanto ViTs")
    L.append("    modelam atencao global entre patches. Modelos da MESMA familia tendem a errar")
    L.append("    nas mesmas imagens (erros correlacionados), o que limita o ganho do ensemble.")
    L.append("    Modelos de familias DIFERENTES erram em imagens distintas: onde a CNN hesita,")
    L.append("    o ViT pode acertar e vice-versa, fazendo a media/ponderacao compensar os erros.")
    L.append("    E exatamente isso que o Estagio 2 explora ao fundir 2 CNNs + 2 ViTs.")
    L.append("")

    L.append("3. SALVAGUARDAS METODOLOGICAS")
    L.append("-" * 78)
    L.append("    a) Cross-validation na calibracao dos pesos (weighted voting): com 375")
    L.append("       imagens de validacao, otimizar 4 pesos diretamente sobre todas elas")
    L.append("       overfitta. A CV de 5 folds separa otimizacao (4/5) e avaliacao (1/5) e a")
    L.append("       media dos pesos final reduz a variancia da escolha.")
    L.append("    b) Regularizacao no stacking: LogisticRegression L2 com C escolhido por")
    L.append("       GridSearchCV interna. A razao amostra/parametro (375 amostras para 20")
    L.append("       features + 5 classes) nao comportaria um meta-learner flexivel (MLP).")
    L.append("    c) Merge por filename: cada linha de probabilidade e identificada pelo nome")
    L.append("       do arquivo de imagem original (nao por posicao). A fusao usa")
    L.append("       pandas.merge(..., on='filename', how='inner') e valida com assert que o")
    L.append("       resultado tem exatamente 375 linhas em val e 375 em teste. Isso garante")
    L.append("       que os splits usados pelos dois frameworks sao os mesmos; se nao fossem,")
    L.append("       o pipeline pararia e registraria a divergencia.")
    L.append("    d) Classes alinhadas por NOME: a CNN salvou colunas na ordem de CLASSES do")
    L.append("       TensorFlow; os ViTs na ordem alfabetica do ImageFolder. Todas as colunas")
    L.append("       sao renomeadas para a ordem canonica antes de qualquer calculo, evitando")
    L.append("       desalinhamento silencioso de classes.")
    L.append("")

    L.append("4. BOOTSTRAP PAREADO x NAO-PAREADO")
    L.append("-" * 78)
    L.append("    O bootstrap NAO-pareado (usado no Estagio 1) reamostra as imagens e calcula a")
    L.append("    metrica de UM modelo de cada vez; o IC95% mede apenas a variancia de cada")
    L.append("    modelo isolado. O bootstrap PAREADO reamostra os MESMOS indices de imagem")
    L.append("    simultaneamente para os DOIS modelos comparados e calcula a DIFERENCA de")
    L.append("    F1-macro em cada reamostragem. Isso remove a correlacao entre os dois lados")
    L.append("    (as mesmas imagens entram nos dois lados), produzindo um IC95% da diferenca")
    L.append("    que e muito mais preciso para decidir se A e realmente melhor que B. O teste")
    L.append("    e dito significativo quando o IC95% da diferenca nao contem zero.")
    L.append("")

    L.append("5. LIMITACOES (discussao honesta)")
    L.append("-" * 78)
    L.append("    - Amostra de teste pequena (375 imagens, 75 por classe): o IC95% dos testes")
    L.append("      e relativamente largo; diferencas pequenas entre candidatos podem nao ser")
    L.append("      estatisticamente detectaveis com essa amostra.")
    L.append("    - Mesmo com CV, os pesos do weighted voting e o C do stacking sao calibrados")
    L.append("      na validacao (375 imagens); existe risco residual de que o ajuste pegue")
    L.append("      caracteristicas especificas desse split.")
    L.append("    - Comparacao pareada CNN x ViT: foi possivel neste Estagio porque extraimos as")
    L.append("      probabilidades brutas por imagem das CNNs (Script 1), viabilizando o")
    L.append("      bootstrap pareado. Caso essas predicoes nao estivessem disponiveis, a unica")
    L.append("      opcao seria comparar por bootstrap nao-pareado ou intervalos separados.")
    L.append("")
    L.append("=" * 78)

    report = "\n".join(L)
    with open(REPORT_LOGICA, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"Relatorio metodologico salvo em {REPORT_LOGICA}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    import argparse
    ap = argparse.ArgumentParser(
        description="Ensemble CNN + ViT (soft voting, weighted voting, stacking).")
    ap.add_argument("--probs-dir", default=PROBS_DIR,
                    help="Diretorio dos CSVs de probabilidades (default: probs/).")
    ap.add_argument("--results-dir", default=RESULTS_DIR,
                    help="Diretorio de saida (default: results/).")
    ap.add_argument("--dataset-dir", default=DATASET_DIR,
                    help="Dataset_Split opcional; se ausente, y_true vem do CSV da CNN.")
    return ap.parse_args()


def main():
    global logger, PROBS_DIR, RESULTS_DIR, DATASET_DIR
    global LOG_FILE, XLSX_OUT, REPORT_RESULTADOS, REPORT_LOGICA

    args = parse_args()
    PROBS_DIR = os.path.abspath(args.probs_dir)
    RESULTS_DIR = os.path.abspath(args.results_dir)
    DATASET_DIR = os.path.abspath(args.dataset_dir)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    LOG_FILE = os.path.join(RESULTS_DIR, "ensemble_log.txt")
    XLSX_OUT = os.path.join(RESULTS_DIR, "ensemble_benchmark_results.xlsx")
    REPORT_RESULTADOS = os.path.join(RESULTS_DIR, "relatorio_ensemble_resultados.txt")
    REPORT_LOGICA = os.path.join(RESULTS_DIR, "relatorio_logica_ensemble.txt")

    logger = setup_logging()

    logger.info("=" * 78)
    logger.info("SCRIPT 3 - FUSAO E AVALIACAO DO ENSEMBLE CNN + ViT")
    logger.info(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"PROBS_DIR={PROBS_DIR}")
    logger.info(f"DATASET_DIR={DATASET_DIR}")
    logger.info("=" * 78)

    # ----- 1. Localiza CSVs disponiveis (resiliencia a falhas) -----
    available = {}
    for split in ["val", "test"]:
        available[split] = {}
        for model_key in EXPECTED_MODELS:
            path = os.path.join(PROBS_DIR, f"probs_{split}_{model_key}.csv")
            available[split][model_key] = os.path.exists(path)

    models_found = [mk for mk in EXPECTED_MODELS
                    if available["val"].get(mk) and available["test"].get(mk)]
    excluded = [mk for mk in EXPECTED_MODELS if mk not in models_found]
    logger.info(f"Modelos disponiveis (val+test): {models_found}")
    if excluded:
        logger.warning(f"Modelos EXCLUIDOS por CSV faltante: {excluded}")

    if not models_found:
        logger.error("Nenhum modelo disponivel. Abortando Script 3.")
        return

    # ----- 2. Merge por filename + assert de alinhamento -----
    val_data = {}
    for mk in models_found:
        df = load_model_probs("val", mk)
        if df is None:
            continue
        val_data[mk] = df
    test_data = {}
    for mk in models_found:
        df = load_model_probs("test", mk)
        if df is None:
            continue
        test_data[mk] = df

    models_merged_val = list(val_data.keys())
    models_merged_test = list(test_data.keys())
    models_final = [mk for mk in models_found if mk in models_merged_val and mk in models_merged_test]
    logger.info(f"Modelos apos merge: {models_final}")

    # Merge val
    df_val = val_data[models_final[0]]
    for mk in models_final[1:]:
        df_val = pd.merge(df_val, val_data[mk], on="filename", how="inner",
                          suffixes=("", f"_{mk}"))
    # Merge test
    df_test = test_data[models_final[0]]
    for mk in models_final[1:]:
        df_test = pd.merge(df_test, test_data[mk], on="filename", how="inner",
                           suffixes=("", f"_{mk}"))

    n_val = len(df_val)
    n_test = len(df_test)
    logger.info(f"Linhas apos merge por filename -> val={n_val} | test={n_test}")

    if n_val != 375:
        logger.error(f"ALINHAMENTO QUEBRADO na validacao: {n_val} != 375. "
                     f"Os splits dos pipelines divergem. Parando a etapa de fusao.")
        # Continua gerando relatorios parciais mesmo assim (resiliencia)
        res_partial = {
            "y_true": None, "y_pred": None, "model_keys_used": [], "excluded_models": excluded,
        }
        build_logic_report({})
        return
    if n_test != 375:
        logger.error(f"ALINHAMENTO QUEBRADO no teste: {n_test} != 375. "
                     f"Os splits dos pipelines divergem. Parando a etapa de fusao.")
        build_logic_report({})
        return

    assert n_val == 375, "Merge de validacao != 375"
    assert n_test == 375, "Merge de teste != 375"
    logger.info("Merge por filename OK: 375 val + 375 test (splits dos pipelines idênticos).")

    # ----- 3. Monta matrizes de probabilidades alinhadas (ordem canonica) -----
    # IMPORTANTE: o merge acima usa suffixes e nao pode ser usado para extrair
    # as colunas de probabilidade (elas seriam sempre as do 1o modelo). Para
    # cada modelo, realinhamos as linhas do proprio df pelo filename na ordem
    # canonica definida pelo merge de referencia (df_val/df_test).
    probs_val, probs_test = {}, {}
    for mk in models_final:
        dfv = val_data[mk].set_index("filename").loc[df_val["filename"]].reset_index()
        dft = test_data[mk].set_index("filename").loc[df_test["filename"]].reset_index()
        probs_val[mk] = dfv[["filename"] + CLASSES_CNN].copy()
        probs_test[mk] = dft[["filename"] + CLASSES_CNN].copy()

    # y_true
    gt_val = build_ground_truth("val")
    gt_test = build_ground_truth("test")
    y_val = np.array([gt_val[f] for f in df_val["filename"]])
    y_test = np.array([gt_test[f] for f in df_test["filename"]])
    logger.info(f"y_val classes={np.unique(y_val, return_counts=True)[1].tolist()} | y_test classes={np.unique(y_test, return_counts=True)[1].tolist()}")

    # ----- 4. Candidatos: individuais -----
    candidates = []
    for mk in models_final:
        P_t = probs_test[mk][CLASSES_CNN].values
        metrics = evaluate_candidate(P_t, y_test)
        lo, hi = bootstrap_ci_unpaired(P_t, y_test)
        candidates.append({
            "nome": EXPECTED_MODELS[mk], "tipo": "Individual", "tecnica": "N/A",
            "metrics": metrics, "ic95": (lo, hi), "P_test": P_t,
        })

    if len(models_final) < 2:
        logger.warning("Menos de 2 modelos disponiveis: tecnicas de ensemble nao aplicaveis.")
        rows = []
        for c in candidates:
            rows.append([
                c["nome"], c["tipo"], c["tecnica"],
                c["metrics"]["acuracia"], c["metrics"]["f1_macro"],
                c["metrics"]["precisao"], c["metrics"]["recall"],
                c["ic95"][0], c["ic95"][1], "N-A",
            ])
        build_spreadsheet(rows)
        build_logic_report({})
        return

    # ----- 5. Tecnicas de ensemble -----
    P_list_val = [probs_val[mk][CLASSES_CNN].values for mk in models_final]
    P_list_test = [probs_test[mk][CLASSES_CNN].values for mk in models_final]

    # 5.1 Soft voting
    P_soft_val = soft_voting(P_list_val)
    P_soft_test = soft_voting(P_list_test)
    metrics_soft = evaluate_candidate(P_soft_test, y_test)
    lo, hi = bootstrap_ci_unpaired(P_soft_test, y_test)
    candidates.append({
        "nome": "Ensemble Soft Voting (media)", "tipo": "Ensemble", "tecnica": "Soft",
        "metrics": metrics_soft, "ic95": (lo, hi), "P_test": P_soft_test,
    })

    # 5.2 Weighted voting (calibracao via 5-fold CV na validacao)
    logger.info("\n[Weighted Voting] Calibrando pesos com 5-fold CV na validacao...")
    final_w, fold_weights, fold_f1 = weighted_voting_cv(P_list_val, y_val)
    P_wtest = np.tensordot(np.stack(P_list_test, axis=0), final_w, axes=(0, 0))
    metrics_w = evaluate_candidate(P_wtest, y_test)
    lo, hi = bootstrap_ci_unpaired(P_wtest, y_test)
    candidates.append({
        "nome": "Ensemble Weighted Voting (CV)", "tipo": "Ensemble", "tecnica": "Weighted",
        "metrics": metrics_w, "ic95": (lo, hi), "P_test": P_wtest,
        "weights": final_w, "fold_weights": fold_weights, "fold_f1": fold_f1,
    })

    # 5.3 Stacking (LogReg L2, C via GridSearchCV na validacao)
    logger.info("\n[Stacking] Treinando meta-learner LogisticRegression (L2)...")
    X_val_stack = np.concatenate(P_list_val, axis=1)
    X_test_stack = np.concatenate(P_list_test, axis=1)
    stack_model, best_c, cv_f1_stack = stacking(P_list_val, y_val)
    P_stack_test_probs = stack_model.predict_proba(X_test_stack)
    metrics_stack = evaluate_candidate(P_stack_test_probs, y_test)
    lo, hi = bootstrap_ci_unpaired(P_stack_test_probs, y_test)
    candidates.append({
        "nome": "Ensemble Stacking (LogReg)", "tipo": "Ensemble", "tecnica": "Stacking",
        "metrics": metrics_stack, "ic95": (lo, hi), "P_test": P_stack_test_probs,
        "best_C": best_c, "cv_f1": cv_f1_stack,
    })

    # ----- 6. Diagnostico de overfitting (val vs test) -----
    logger.info("\n[Diagnostico] F1 validacao vs teste por tecnica:")
    P_wval = np.tensordot(np.stack(P_list_val, axis=0), final_w, axes=(0, 0))
    f1_wval = f1_score(y_val, np.argmax(P_wval, axis=1), average="macro", zero_division=0)
    f1_soft_val = f1_score(y_val, np.argmax(P_soft_val, axis=1), average="macro", zero_division=0)
    P_stack_val_probs = stack_model.predict_proba(X_val_stack)
    f1_stack_val = f1_score(y_val, np.argmax(P_stack_val_probs, axis=1), average="macro", zero_division=0)
    logger.info(f"  Soft:    val={f1_soft_val:.4f} | test={metrics_soft['f1_macro']:.4f}")
    logger.info(f"  Weighted: val={f1_wval:.4f} (media folds) | test={metrics_w['f1_macro']:.4f}")
    logger.info(f"  Stacking: val(CV interno)={cv_f1_stack:.4f} / refit={f1_stack_val:.4f} | test={metrics_stack['f1_macro']:.4f}")
    logger.info("  -> Stacking e a tecnica de MAIOR risco de overfitting das tres.")

    # ----- 7. Bootstrap pareado -----
    by_name = {c["nome"]: c for c in candidates}
    indiv_map = {mk: by_name[EXPECTED_MODELS[mk]] for mk in models_final}

    best_ens = max([c for c in candidates if c["tipo"] == "Ensemble"],
                   key=lambda c: c["metrics"]["f1_macro"])
    second_ens = sorted([c for c in candidates if c["tipo"] == "Ensemble"],
                        key=lambda c: c["metrics"]["f1_macro"], reverse=True)

    champion = max(candidates, key=lambda c: c["metrics"]["f1_macro"])
    densenet = indiv_map.get("densenet121")
    pit = indiv_map.get("pit_s_224")

    comparisons = []
    if densenet is not None:
        delta, lo, hi, sig = paired_bootstrap(champion["P_test"], densenet["P_test"], y_test)
        comparisons.append({"desc": f"Melhor ensemble ({champion['nome']}) vs DenseNet121 (CNN)",
                            "delta": delta, "lo": lo, "hi": hi, "significant": sig})
    if pit is not None:
        delta, lo, hi, sig = paired_bootstrap(champion["P_test"], pit["P_test"], y_test)
        comparisons.append({"desc": f"Melhor ensemble ({champion['nome']}) vs pit_s_224 (ViT)",
                            "delta": delta, "lo": lo, "hi": hi, "significant": sig})
    if len(second_ens) >= 2:
        delta, lo, hi, sig = paired_bootstrap(second_ens[0]["P_test"], second_ens[1]["P_test"], y_test)
        comparisons.append({"desc": f"{second_ens[0]['nome']} vs {second_ens[1]['nome']}",
                            "delta": delta, "lo": lo, "hi": hi, "significant": sig})
    if densenet is not None and pit is not None:
        delta, lo, hi, sig = paired_bootstrap(densenet["P_test"], pit["P_test"], y_test)
        comparisons.append({"desc": "DenseNet121 (CNN) vs pit_s_224 (ViT) - pareado",
                            "delta": delta, "lo": lo, "hi": hi, "significant": sig})
    else:
        logger.warning("Nao foi possivel fazer o bootstrap pareado DenseNet121 vs pit_s_224 "
                       "(um dos dois nao esta disponivel).")

    # ----- 8. Planilha -----
    rows = []
    for c in candidates:
        sig_flag = "N-A"
        if densenet is not None and c["nome"] != densenet["nome"]:
            # reusa bootstrap pareado vs DenseNet se ja calculado
            found = [comp for comp in comparisons if comp["desc"].startswith("Melhor ensemble") and c["nome"] in comp["desc"]]
            if c is champion and found:
                sig_flag = "Sim" if found[0]["significant"] else "Nao"
            else:
                _, lo_d, hi_d, sig_d = paired_bootstrap(c["P_test"], densenet["P_test"], y_test)
                sig_flag = "Sim" if sig_d else "Nao"
        rows.append([
            c["nome"], c["tipo"], c["tecnica"],
            c["metrics"]["acuracia"], c["metrics"]["f1_macro"],
            c["metrics"]["precisao"], c["metrics"]["recall"],
            c["ic95"][0], c["ic95"][1], sig_flag,
        ])
    build_spreadsheet(rows)

    # ----- 9. Relatorios -----
    # Melhor candidato geral e suas metricas por classe
    per_class_best = f1_per_class(champion["P_test"], y_test)

    second = max([c for c in candidates if c is not champion],
                 key=lambda c: c["metrics"]["f1_macro"])
    diff_to_second = champion["metrics"]["f1_macro"] - second["metrics"]["f1_macro"]
    sig_to_second = False
    for comp in comparisons:
        if champion["nome"] in comp["desc"] and second["nome"] in comp["desc"]:
            sig_to_second = comp["significant"]
    # se a comparacao direta nao foi feita, faz agora
    if not sig_to_second and champion["nome"] != second["nome"]:
        if not any(champion["nome"] in comp["desc"] and second["nome"] in comp["desc"] for comp in comparisons):
            _, lo2, hi2, sig2 = paired_bootstrap(champion["P_test"], second["P_test"], y_test)
            comparisons.append({"desc": f"{champion['nome']} vs {second['nome']}",
                                "delta": champion["metrics"]["f1_macro"] - second["metrics"]["f1_macro"],
                                "lo": lo2, "hi": hi2, "significant": sig2})
            sig_to_second = sig2

    texto_conclusao = []
    texto_conclusao.append(f"  Candidato final recomendado: {champion['nome']}")
    texto_conclusao.append(f"  F1-macro no teste: {champion['metrics']['f1_macro']:.4f} | "
                           f"Acuracia: {champion['metrics']['acuracia']:.4f}")
    texto_conclusao.append(f"  Segundo colocado: {second['nome']} (F1 {second['metrics']['f1_macro']:.4f}, "
                           f"diferenca {diff_to_second:+.4f})")
    texto_conclusao.append(f"  Diferenca vs 2o colocado: {'estatisticamente SIGNIFICATIVA' if sig_to_second else 'NAO-significativa'}.")
    if diff_to_second > 0 and sig_to_second:
        texto_conclusao.append("  -> Como a vantagem sobre o 2o colocado e estatisticamente significativa,")
        texto_conclusao.append("     o candidato pode ser declarado vencedor com seguranca.")
    elif diff_to_second > 0 and not sig_to_second:
        texto_conclusao.append("  -> A vantagem sobre o 2o colocado NAO e estatisticamente significativa;")
        texto_conclusao.append("     a diferenca pode ser ruido. Na pratica, qualquer um dos dois pode ser")
        texto_conclusao.append("     considerado resultado final, mas recomenda-se reportar o de maior F1.")
    else:
        texto_conclusao.append("  -> O melhor por F1 e o 2o colocado; nao ha vantagem segura.")
    # Comparacao vs modelos individuais
    best_ind_c = max([c for c in candidates if c["tipo"] == "Individual"],
                     key=lambda c: c["metrics"]["f1_macro"])
    texto_conclusao.append(f"  vs melhor individual ({best_ind_c['nome']} F1 {best_ind_c['metrics']['f1_macro']:.4f}):")
    texto_conclusao.append(f"      ensemble ganha {champion['metrics']['f1_macro'] - best_ind_c['metrics']['f1_macro']:+.4f} de F1-macro.")

    conclusion = {"best": champion, "second": second, "texto": texto_conclusao}

    res = {
        "y_true": y_test,
        "model_keys_used": models_final,
        "excluded_models": excluded,
    }
    build_result_report(res, candidates, comparisons, per_class_best, conclusion)
    build_logic_report({})

    # ----- 10. Sanity check de reprodutibilidade (resultado oficial: 0.9733) -----
    EXPECTED_SOFT_F1 = 0.9733
    TOLERANCE = 0.005
    f1_soft = float(metrics_soft["f1_macro"])
    if abs(f1_soft - EXPECTED_SOFT_F1) <= TOLERANCE:
        logger.info(f"[SANITY CHECK OK] Soft Voting F1-macro = {f1_soft:.4f} "
                    f"(esperado {EXPECTED_SOFT_F1:.4f} +/- {TOLERANCE:.3f}).")
    else:
        logger.warning(f"[SANITY CHECK FALHOU] Soft Voting F1-macro = {f1_soft:.4f} "
                       f"diverge do esperado {EXPECTED_SOFT_F1:.4f} +/- {TOLERANCE:.3f} "
                       f"(delta = {f1_soft - EXPECTED_SOFT_F1:+.4f}). "
                       f"Verifique os CSVs em {PROBS_DIR}.")

    logger.info("\n" + "=" * 78)
    logger.info("SCRIPT 3 CONCLUIDO COM SUCESSO.")
    logger.info("=" * 78)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.getLogger(__name__).error(f"ERRO GLOBAL: {traceback.format_exc()}")
        raise
