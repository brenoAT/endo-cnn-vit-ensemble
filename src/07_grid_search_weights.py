#!/usr/bin/env python
"""
Script 5 - grid_search_weighted.py
===================================
Estagio 2 - Ensemble CNN + ViT

Varre de forma EXAUSTIVA o simplex de pesos do Weighted Voting (4 modelos,
pesos >= 0, soma = 1) em uma grade fina (default passo 0.01), avaliando CADA
combinacao tanto na VALIDACAO quanto no TESTE.

Objetivos:
  1. Encontrar o conjunto de pesos que maximiza F1-macro na VALIDACAO
     (selecao honesta) e ver o F1 correspondente no TESTE.
  2. Diagnosticar overfitting de calibracao: correlacao entre F1_val e F1_test
     e a diferenca entre o melhor-por-val e o melhor-por-test (este ultimo e
     vazamento de dados - apenas diagnostico).
  3. Comparar com Soft Voting (pesos uniformes) e com a calibracao por 5-fold CV.

Saidas:
  - ensemble_stage2/grid_weighted_resultados.csv  (todas as combinacoes)
  - ensemble_stage2/relatorio_grid_weighted.txt    (resumo e top-N)

Uso:
  tf_gpu\\Scripts\\python.exe grid_search_weighted.py [--step 0.01] [--top 20]
"""

import os
import sys
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

import importlib.util

_ENSEMBLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_run_ensemble.py")
_spec = importlib.util.spec_from_file_location("run_ensemble", _ENSEMBLE_PATH)
RE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RE)

MODELS = list(RE.EXPECTED_MODELS.keys())
N_CLASSES = len(RE.CLASSES_CNN)

CSV_OUT = os.path.join(RE.RESULTS_DIR, "grid_weighted_resultados.csv")
REPORT_OUT = os.path.join(RE.RESULTS_DIR, "relatorio_grid_weighted.txt")


def build_weight_grid(step):
    """Todas as combinacoes (w1,w2,w3,w4) multiplas de `step`, soma=1, wi>=0."""
    N = int(round(1.0 / step))
    combs = []
    for w1 in range(N + 1):
        r1 = N - w1
        for w2 in range(r1 + 1):
            r2 = r1 - w2
            for w3 in range(r2 + 1):
                w4 = r2 - w3
                combs.append((w1, w2, w3, w4))
    W = np.array(combs, dtype=float) / N
    return W


def f1_macro_batch(preds, y):
    """F1-macro (zero_division=0) para B linhas de predicao de uma vez.
    Equivale a sklearn f1_score(average='macro', zero_division=0) por linha."""
    B, n = preds.shape
    yoh = (np.arange(N_CLASSES)[None, :] == y[:, None]).astype(np.float64)
    predoh = (preds[:, :, None] == np.arange(N_CLASSES)).astype(np.float64)
    cm = np.einsum("bsc,sp->bcp", predoh, yoh)          # (B, pred, true)
    tp = np.einsum("bcc->bc", cm)
    pred_sum = cm.sum(axis=2)
    true_sum = cm.sum(axis=1)
    prec = tp / pred_sum
    rec = tp / true_sum
    denom = prec + rec
    f1 = np.where(denom > 0, 2.0 * prec * rec / denom, 0.0)
    return f1.mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.01, help="Passo da grade (default 0.01)")
    ap.add_argument("--top", type=int, default=20, help="Top-N a exibir no relatorio")
    ap.add_argument("--probs-dir", default=RE.PROBS_DIR, help="Diretorio dos CSVs de probabilidades (default: probs/).")
    ap.add_argument("--results-dir", default=RE.RESULTS_DIR, help="Diretorio de saida (default: results/).")
    args = ap.parse_args()
    RE.PROBS_DIR = os.path.abspath(args.probs_dir)
    RE.RESULTS_DIR = os.path.abspath(args.results_dir)
    os.makedirs(RE.RESULTS_DIR, exist_ok=True)
    global CSV_OUT, REPORT_OUT
    CSV_OUT = os.path.join(RE.RESULTS_DIR, "grid_weighted_resultados.csv")
    REPORT_OUT = os.path.join(RE.RESULTS_DIR, "relatorio_grid_weighted.txt")

    # ----- Carrega e alinha probs (ordem canonica por filename) -----
    df0v = pd.read_csv(os.path.join(RE.PROBS_DIR, f"probs_val_{MODELS[0]}.csv"))
    df0t = pd.read_csv(os.path.join(RE.PROBS_DIR, f"probs_test_{MODELS[0]}.csv"))
    canon_val, canon_test = df0v["filename"].tolist(), df0t["filename"].tolist()
    gt_val = RE.build_ground_truth("val")
    gt_test = RE.build_ground_truth("test")
    y_val = np.array([gt_val[f] for f in canon_val])
    y_test = np.array([gt_test[f] for f in canon_test])

    P_val, P_test = {}, {}
    for mk in MODELS:
        dv = pd.read_csv(os.path.join(RE.PROBS_DIR, f"probs_val_{mk}.csv")).set_index("filename")
        dt = pd.read_csv(os.path.join(RE.PROBS_DIR, f"probs_test_{mk}.csv")).set_index("filename")
        P_val[mk] = dv.loc[canon_val][RE.CLASSES_CNN].values
        P_test[mk] = dt.loc[canon_test][RE.CLASSES_CNN].values

    P_stack_val = np.stack([P_val[m] for m in MODELS], axis=0)     # (4, n_val, 5)
    P_stack_test = np.stack([P_test[m] for m in MODELS], axis=0)   # (4, n_test, 5)

    # ----- Grade de pesos -----
    W = build_weight_grid(args.step)
    K = W.shape[0]
    print(f"\nGrid de pesos: {K:,} combinacoes (passo {args.step}, simplex 4D)")
    print(f"Validação: {len(y_val)} amostras | Teste: {len(y_test)} amostras\n")

    f1_val = np.empty(K)
    f1_test = np.empty(K)
    acc_val = np.empty(K)
    acc_test = np.empty(K)

    BATCH = 4096
    for s in range(0, K, BATCH):
        Wb = W[s:s + BATCH]
        Pv = np.einsum("bk,ksd->bsd", Wb, P_stack_val)
        Pt = np.einsum("bk,ksd->bsd", Wb, P_stack_test)
        predv = Pv.argmax(axis=2)
        predt = Pt.argmax(axis=2)
        f1_val[s:s + BATCH] = f1_macro_batch(predv, y_val)
        f1_test[s:s + BATCH] = f1_macro_batch(predt, y_test)
        acc_val[s:s + BATCH] = (predv == y_val[None, :]).mean(axis=1)
        acc_test[s:s + BATCH] = (predt == y_test[None, :]).mean(axis=1)

    # sanity: confere f1_macro_batch vs sklearn em 5 linhas aleatorias
    rng = np.random.default_rng(0)
    check = rng.integers(0, K, size=5)
    for i in check:
        predt = np.einsum("k,ksd->sd", W[i], P_stack_test).argmax(axis=1)
        sk = RE.f1_score(y_test, predt, average="macro", zero_division=0)
        assert abs(sk - f1_test[i]) < 1e-9, f"Mismatch {sk} vs {f1_test[i]}"

    df = pd.DataFrame(W, columns=MODELS)
    df["f1_val"] = f1_val
    df["acc_val"] = acc_val
    df["f1_test"] = f1_test
    df["acc_test"] = acc_test
    df.to_csv(CSV_OUT, index=False)

    # ----- Referencias -----
    # Soft Voting (pesos uniformes) -> deve estar na grade
    uni = np.array([0.25] * 4)
    uni_idx = int(np.argmin(np.abs(W - uni).max(axis=1)))
    soft_f1v, soft_f1t = f1_val[uni_idx], f1_test[uni_idx]

    # Weighted Voting 5-fold CV (logica original do run_ensemble)
    final_w, _, _ = RE.weighted_voting_cv([P_val[m] for m in MODELS], y_val)
    P_cv_test = np.tensordot(P_stack_test, final_w, axes=(0, 0))
    cv_f1t = RE.f1_score(y_test, np.argmax(P_cv_test, axis=1), average="macro", zero_division=0)

    # ----- Melhores -----
    i_best_val = int(np.argmax(f1_val))
    i_best_test = int(np.argmax(f1_test))

    corr_p = pearsonr(f1_val, f1_test)
    corr_s = spearmanr(f1_val, f1_test)

    lines = []
    add = lines.append
    add("=" * 78)
    add("SCRIPT 5 - GRID SEARCH EXAUSTIVO - WEIGHTED VOTING")
    add("Data: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    add("=" * 78)
    add(f"Grade: {K:,} combinacoes no simplex (passo {args.step})")
    add(f"Validacao: {len(y_val)} imagens | Teste: {len(y_test)} imagens")
    add("")
    add("--- Referencias ---")
    add(f"Soft Voting (uniformes)      : F1_val={soft_f1v:.4f} | F1_test={soft_f1t:.4f}")
    add(f"Weighted 5-fold CV (original): F1_test={cv_f1t:.4f} | pesos={np.round(final_w,4)}")
    add("")
    add("--- Melhor por VALIDACAO (selecao honesta) ---")
    add(f"  pesos   : {np.round(W[i_best_val],4)}")
    add(f"  F1_val  = {f1_val[i_best_val]:.4f} | acc_val={acc_val[i_best_val]:.4f}")
    add(f"  F1_test = {f1_test[i_best_val]:.4f} | acc_test={acc_test[i_best_val]:.4f}")
    add("")
    add("--- Melhor por TESTE (DIAGNOSTICO - vazamento, NAO reportar) ---")
    add(f"  pesos   : {np.round(W[i_best_test],4)}")
    add(f"  F1_test = {f1_test[i_best_test]:.4f} | F1_val={f1_val[i_best_test]:.4f}")
    add("")
    add("--- Correlacao F1_val x F1_test entre as %d combinacoes ---" % K)
    add(f"  Pearson : r={corr_p.statistic:.4f} (p={corr_p.pvalue:.3g})")
    add(f"  Spearman: r={corr_s.statistic:.4f} (p={corr_s.pvalue:.3g})")
    add("")
    add(f"--- Top {args.top} por VALIDACAO ---")
    add("  idx | w_densenet  w_effnet   w_pit     w_swin |  F1_val  | F1_test")
    for rank, i in enumerate(np.argsort(f1_val)[::-1][:args.top], start=1):
        add("  %3d | %8.3f  %8.3f  %8.3f  %8.3f | %.4f | %.4f"
            % (rank, W[i,0], W[i,1], W[i,2], W[i,3], f1_val[i], f1_test[i]))
    add("")
    add(f"--- Top {args.top} por TESTE (diagnostico) ---")
    add("  idx | w_densenet  w_effnet   w_pit     w_swin |  F1_val  | F1_test")
    for rank, i in enumerate(np.argsort(f1_test)[::-1][:args.top], start=1):
        add("  %3d | %8.3f  %8.3f  %8.3f  %8.3f | %.4f | %.4f"
            % (rank, W[i,0], W[i,1], W[i,2], W[i,3], f1_val[i], f1_test[i]))
    add("")
    add("Interpretacao:")
    add("  - Se o melhor-por-val perde para o Soft Voting no teste, a calibracao")
    add("    de pesos sobrefitou a validacao (gap val/test por modelo).")
    add("  - Se a correlacao val x test e baixa, o ranking de pesos NAO e estavel")
    add("    entre splits -> otimizar peso e pouco confiavel com 375 amostras.")
    add("=" * 78)

    report = "\n".join(lines)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print(report)
    print("\nCSV salvo em :", CSV_OUT)
    print("Relatorio em :", REPORT_OUT)


if __name__ == "__main__":
    RE.setup_logging()
    RE.logger = __import__("logging").getLogger("run_ensemble")
    main()
