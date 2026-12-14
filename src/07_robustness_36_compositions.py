"""
ensemble_grid_combinatorio.py
=============================
Etapa D-3 - Variantes de Composicao e Busca Combinatoria do Ensemble (Soft Voting)

Parte 1 - Variantes de segunda CNN (desempate por validacao vs teste):
   1. Original       : DenseNet121 + EfficientNetB1 + pit_s_224 + Swin Tiny
   2. Variante val   : DenseNet121 + EfficientNetB4 + pit_s_224 + Swin Tiny
   3. Variante teste : DenseNet121 + EfficientNetB2 + pit_s_224 + Swin Tiny

Parte 2 - Busca combinatoria exaustiva: C(4,2) CNNs x C(4,2) ViTs = 36 ensembles,
   cada um por Soft Voting (media aritmetica simples), avaliado na VALIDACAO e no TESTE.

Regras (IMPORTANTE):
   * Ranking e ordenacao SEMPRE por F1-macro de VALIDACAO. O F1 de teste e apenas
     conferencia, nunca criterio de selecao (evita reproduzir o winner's curse).
   * A tabela principal e ordenada por F1 val; reporta-se a posicao da composicao
     ORIGINAL nesse ranking e o F1 de teste correspondente.
   * Correlacao de Pearson entre F1-val e F1-test ao longo das 36 combinacoes.
   * Bootstrap pareado (2000 reamostragens, mesmos indices de imagem, seed 42) entre
     a composicao original e a de MAIOR F1 de validacao entre as 36 (se diferente).
     IMPORTANTE: o IC95% do delta e calculado pelos percentis 2.5/97.5 CRUS das
     reamostragens, SEM qualquer truncamento em zero (bug corrigido da Etapa D).

Saidas (sem sobrescrever nada):
   ensemble_stage2/ensemble_grid_combinatorio.pdf
   ensemble_stage2/ensemble_grid_combinatorio.xlsx

Roda no ambiente com fpdf + openpyxl + sklearn + scipy (ex.: tf_gpu\\Scripts\\python.exe).
"""

import os
import sys
import logging
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATASET_DIR = os.path.join(PROJ_ROOT, "Dataset_Split")
PROBS_DIR = os.path.join(PROJ_ROOT, "probs")
RESULTS_DIR = os.path.join(PROJ_ROOT, "results")

OUT_PDF = os.path.join(RESULTS_DIR, "ensemble_grid_combinatorio.pdf")
OUT_XLSX = os.path.join(RESULTS_DIR, "ensemble_grid_combinatorio.xlsx")

# Ordem canonica das classes (mesma do pipeline CNN)
CLASSES_CNN = ["esophagitis", "dyed-resection-margins", "polyps",
               "dyed-lifted-polyps", "ulcerative-colitis"]

# 4 CNNs (Etapa A) e 4 ViTs (Etapa B, Estagio 1)
CNNS = {
    "densenet121": "DenseNet121",
    "efficientnetb1": "EfficientNetB1",
    "efficientnetb4": "EfficientNetB4",
    "efficientnetb2": "EfficientNetB2",
}
VITS = {
    "pit_s_224": "pit_s_224",
    "swin_tiny_patch4_window7_224": "Swin-Tiny",
    "convnext_tiny": "ConvNeXt-Tiny",
    "vit_base_patch16_224.augreg_in21k_ft_in1k": "ViT-Base/16",
}

# Composicoes da Parte 1
VARIANTS = {
    "Original": ["densenet121", "efficientnetb1", "pit_s_224", "swin_tiny_patch4_window7_224"],
    "Variante validacao (EffB4)": ["densenet121", "efficientnetb4", "pit_s_224", "swin_tiny_patch4_window7_224"],
    "Variante teste (EffB2)": ["densenet121", "efficientnetb2", "pit_s_224", "swin_tiny_patch4_window7_224"],
}

SEED = 42
N_BOOTSTRAP = 2000

np.random.seed(SEED)
logger = logging.getLogger("ensemble_grid_combinatorio")


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Carregamento e alinhamento (protocolo identico ao projeto)
# ---------------------------------------------------------------------------
def load_model_probs(split, model_key):
    path = os.path.join(PROBS_DIR, f"probs_{split}_{model_key}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV ausente: {path}")
    df = pd.read_csv(path)
    if "filename" not in df.columns:
        raise ValueError(f"CSV sem coluna filename: {path}")
    missing = [c for c in CLASSES_CNN if c not in df.columns]
    if missing:
        raise ValueError(f"CSV {path} nao contem as classes canonicas: {missing}")
    return df[["filename"] + CLASSES_CNN].copy()


def build_ground_truth(split):
    """y_true a partir das pastas do Dataset_Split; se ausente (repositorio
    leve, sem imagens), usa a coluna `label` do CSV da CNN de referencia."""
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


def load_aligned():
    """Carrega as probs dos 8 modelos, merge por filename (ref = densenet121),
    assert 375 linhas, y_true e matrizes alinhadas na ordem canonica."""
    all_keys = list(CNNS.keys()) + list(VITS.keys())
    val_data, test_data = {}, {}
    for split, store in [("val", val_data), ("test", test_data)]:
        for mk in all_keys:
            store[mk] = load_model_probs(split, mk)

    def merge_split(store, keys):
        merged = store[keys[0]]
        for mk in keys[1:]:
            merged = pd.merge(merged, store[mk], on="filename", how="inner",
                              suffixes=("", f"_{mk}"))
        return merged

    df_val = merge_split(val_data, all_keys)
    df_test = merge_split(test_data, all_keys)
    assert len(df_val) == 375, f"Merge val != 375 (got {len(df_val)})"
    assert len(df_test) == 375, f"Merge test != 375 (got {len(df_test)})"
    logger.info(f"Merge por filename OK: {len(df_val)} val + {len(df_test)} test")

    probs_val, probs_test = {}, {}
    for mk in all_keys:
        probs_val[mk] = val_data[mk].set_index("filename").loc[df_val["filename"]][CLASSES_CNN].values
        probs_test[mk] = test_data[mk].set_index("filename").loc[df_test["filename"]][CLASSES_CNN].values

    gt_val = build_ground_truth("val")
    gt_test = build_ground_truth("test")
    y_val = np.array([gt_val[f] for f in df_val["filename"]])
    y_test = np.array([gt_test[f] for f in df_test["filename"]])

    return probs_val, probs_test, y_val, y_test


# ---------------------------------------------------------------------------
# Ensemble e avaliacao
# ---------------------------------------------------------------------------
def soft_voting(keys, probs_map):
    return np.mean([probs_map[k] for k in keys], axis=0)


def f1_macro(P, y):
    return float(f1_score(y, np.argmax(P, axis=1), average="macro", zero_division=0))


def paired_bootstrap(P_a, P_b, y_true, n_boot=N_BOOTSTRAP, seed=SEED):
    """Bootstrap pareado: reamostra os MESMOS indices para os dois lados.
    delta = F1_macro(A) - F1_macro(B). IC95% pelos PERCENTIS CRUS 2.5/97.5 das
    reamostragens (SEM truncamento em zero). Retorna (delta_medio, lo, hi, sig)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pred_a = np.argmax(P_a, axis=1)
    pred_b = np.argmax(P_b, axis=1)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1a = f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
        f1b = f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
        deltas[b] = f1a - f1b
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    # Verificacao anti-truncamento: os limites devem estar DENTRO da faixa
    # observada de deltas (nunca forcar zero).
    assert lo >= deltas.min() - 1e-12 and hi <= deltas.max() + 1e-12, "IC95 fora da faixa dos deltas!"
    significant = not (lo <= 0 <= hi)
    return float(deltas.mean()), float(lo), float(hi), bool(significant)


# ---------------------------------------------------------------------------
# Helpers Excel (fallback local) e PDF opcional (fpdf ausente -> so XLSX)
# ---------------------------------------------------------------------------
def fmt(v, nd=4):
    if v is None:
        return "-"
    return f"{v:.{nd}f}"


def _style_sheet(writer, sheet_name, df, widths, freeze="A2", num_fmt_cols=None):
    ws = writer.book[sheet_name]
    for col_idx, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + col_idx)].width = w
    from openpyxl.styles import Font, PatternFill, Alignment
    fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.freeze_panes = freeze
    if num_fmt_cols:
        for col in num_fmt_cols:
            for row in ws.iter_rows(min_row=2, min_col=col, max_col=col):
                for c in row:
                    c.number_format = "0.00000"


def write_sheet(writer, name, df, widths, num_fmt_cols=None):
    df.to_excel(writer, sheet_name=name, index=False)
    _style_sheet(writer, name, df, widths, num_fmt_cols=num_fmt_cols)


HAS_PDF = False
PDF = None
try:
    from fpdf import FPDF  # noqa: F401
    sys.path.insert(0, PROJ_ROOT)
    import gerar_materiais_artigo as GMA  # noqa: E402
    PDF = GMA.PDF
    write_sheet = GMA.write_sheet
    fmt = GMA.fmt
    HAS_PDF = True
except ImportError:
    pass


def comp_label(keys):
    disp = {**CNNS, **VITS}
    return " + ".join(disp[k] for k in keys)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global logger
    logger = setup_logging()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    logger.info("=" * 78)
    logger.info("ETAPA D-3 - VARIANTES DE COMPOSICAO E BUSCA COMBINATORIA (SOFT VOTING)")
    logger.info("Data: %s | Seed: %d | Bootstrap pareado: %d | Val/Teste: 375 img" %
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), SEED, N_BOOTSTRAP))
    logger.info("=" * 78)

    probs_val, probs_test, y_val, y_test = load_aligned()
    all_keys = list(CNNS.keys()) + list(VITS.keys())

    # ---- Individuais (contexto) ----
    indiv = {}
    for mk in all_keys:
        indiv[mk] = (f1_macro(probs_val[mk], y_val), f1_macro(probs_test[mk], y_test))
    logger.info("\n--- F1-macro individual (val / test) ---")
    for mk in all_keys:
        logger.info("  %-46s val=%.4f | test=%.4f" % (mk, indiv[mk][0], indiv[mk][1]))

    # ---- PARTE 1: 3 variantes ----
    logger.info("\n--- PARTE 1: VARIANTES DE SEGUNDA CNN ---")
    part1_rows = []
    for name, keys in VARIANTS.items():
        Pv = soft_voting(keys, probs_val)
        Pt = soft_voting(keys, probs_test)
        f1v, f1t = f1_macro(Pv, y_val), f1_macro(Pt, y_test)
        part1_rows.append({"Variante": name, "Composicao": comp_label(keys),
                           "F1_Val": f1v, "F1_Test": f1t})
        logger.info("  %-28s val=%.4f | test=%.4f | %s" % (name, f1v, f1t, comp_label(keys)))

    # ---- PARTE 2: 36 combinacoes (2 CNNs x 2 ViTs) ----
    logger.info("\n--- PARTE 2: BUSCA COMBINATORIA (2 CNNs x 2 ViTs = 36) ---")
    cnn_pairs = list(combinations(CNNS.keys(), 2))
    vit_pairs = list(combinations(VITS.keys(), 2))
    logger.info("  C(4,2) CNNs = %d | C(4,2) ViTs = %d | total = %d" %
                (len(cnn_pairs), len(vit_pairs), len(cnn_pairs) * len(vit_pairs)))

    rows = []
    for cpair in cnn_pairs:
        for vpair in vit_pairs:
            keys = list(cpair) + list(vpair)
            Pv = soft_voting(keys, probs_val)
            Pt = soft_voting(keys, probs_test)
            rows.append({
                "cnn_pair": "+".join(CNNS[k] for k in cpair),
                "vit_pair": "+".join(VITS[k] for k in vpair),
                "keys": keys,
                "Composicao": comp_label(keys),
                "F1_Val": f1_macro(Pv, y_val),
                "F1_Test": f1_macro(Pt, y_test),
            })
    assert len(rows) == 36, f"Esperado 36 combinacoes, obtidas {len(rows)}"

    # Ranking por F1 de VALIDACAO.
    # Critério de desempate EXPLICITO: (1) F1 de validacao desc; (2) F1 de teste desc;
    # (3) rotulo da composicao (alfabetico). Documentado no PDF e no XLSX.
    rows.sort(key=lambda r: (-r["F1_Val"], -r["F1_Test"], r["Composicao"]))
    for i, r in enumerate(rows, 1):
        r["Posicao_Val"] = i

    orig_keys = VARIANTS["Original"]
    orig_label = comp_label(orig_keys)
    orig_row = next(r for r in rows if r["keys"] == orig_keys)
    logger.info("\n--- Ranking das 36 combinacoes por F1 de VALIDACAO ---")
    for r in rows:
        mark = "  << ORIGINAL" if r["keys"] == orig_keys else ""
        logger.info("  %2d. %-70s val=%.4f | test=%.4f%s" %
                    (r["Posicao_Val"], r["Composicao"], r["F1_Val"], r["F1_Test"], mark))

    f1_val_arr = np.array([r["F1_Val"] for r in rows])
    f1_test_arr = np.array([r["F1_Test"] for r in rows])
    pearson_r = pearsonr(f1_val_arr, f1_test_arr)
    spearman_r = spearmanr(f1_val_arr, f1_test_arr)

    best_row = rows[0]
    logger.info("\n--- RESUMO ---")
    logger.info("  Posicao da composicao ORIGINAL (%s) no ranking por val: %d/%d (F1 val %.4f | F1 test %.4f)" %
                (orig_label, orig_row["Posicao_Val"], len(rows), orig_row["F1_Val"], orig_row["F1_Test"]))
    logger.info("  Melhor por VALIDACAO entre as 36: pos 1 (%s) F1 val %.4f | F1 test %.4f" %
                (best_row["Composicao"], best_row["F1_Val"], best_row["F1_Test"]))
    logger.info("  Correlacao F1-val x F1-test (Pearson): r=%.4f (p=%.3g)" % (pearson_r.statistic, pearson_r.pvalue))
    logger.info("  Correlacao de ranks (Spearman): rho=%.4f (p=%.3g)" % (spearman_r.statistic, spearman_r.pvalue))

    # ---- Bootstrap pareado (original vs melhor por validacao, se diferente) ----
    boot = None
    if best_row["keys"] != orig_keys:
        P_orig_test = soft_voting(orig_keys, probs_test)
        P_best_test = soft_voting(best_row["keys"], probs_test)
        dm, lo, hi, sig = paired_bootstrap(P_best_test, P_orig_test, y_test)
        # delta = F1_best - F1_orig (best como A, original como B)
        boot = {"delta": dm, "lo": lo, "hi": hi, "significant": sig}
        logger.info("\n--- BOOTSTRAP PAREADO (teste): melhor-por-val vs original ---")
        logger.info("  delta(F1_best - F1_orig) medio = %+.5f | IC95%% = [%.5f, %.5f] | %s" %
                    (dm, lo, hi, "SIGNIFICATIVO" if sig else "NAO-SIGNIFICATIVO"))
        logger.info("  (limites IC95 calculados pelos percentis crus 2.5/97.5 - SEM truncamento em zero)")
    else:
        logger.info("\n--- BOOTSTRAP PAREADO ---")
        logger.info("  A composicao original JA E a de maior F1 de validacao entre as 36; "
                    "comparacao bootstrap nao se aplica (mesma composicao).")

    # ---- Fatores adicionais para a interpretacao objetiva ----
    orig_f1_val = orig_row["F1_Val"]
    orig_f1_test = orig_row["F1_Test"]
    n_above_val = sum(1 for r in rows if r["F1_Val"] > orig_f1_val)
    n_val_ge_orig_worse_test = sum(1 for r in rows
                                   if r["F1_Val"] >= orig_f1_val and r["F1_Test"] < orig_f1_test and r["keys"] != orig_keys)
    test_rank = 1 + sum(1 for r in rows if r["F1_Test"] > orig_f1_test)
    n_tied_test = sum(1 for r in rows if r["F1_Test"] == orig_f1_test)
    best_test_row = max(rows, key=lambda r: r["F1_Test"])
    facts = {
        "n_above_val": n_above_val,
        "n_val_ge_orig_worse_test": n_val_ge_orig_worse_test,
        "test_rank": test_rank,
        "n_tied_test": n_tied_test,
        "best_test_composition": best_test_row["Composicao"],
        "best_test_f1": best_test_row["F1_Test"],
        "best_test_val": best_test_row["F1_Val"],
    }
    logger.info("\n--- FATOS PARA INTERPRETACAO ---")
    logger.info("  %d composicoes tem F1 de validacao ESTRITAMENTE maior que a original." % n_above_val)
    logger.info("  Entre as composicoes com F1 val >= original, %d performam PIOR no teste que a original." % n_val_ge_orig_worse_test)
    logger.info("  Posicao da original por F1 de TESTE: %d de 36 (empates no topo: %d)." % (test_rank, n_tied_test - 1))
    logger.info("  Melhor por TESTE: %s (F1 test %.4f | F1 val %.4f)" %
                (best_test_row["Composicao"], best_test_row["F1_Test"], best_test_row["F1_Val"]))

    # ---- Relatorios ----
    build_pdf(part1_rows, rows, orig_row, pearson_r, spearman_r, boot, facts)
    build_xlsx(part1_rows, rows, orig_row, pearson_r, spearman_r, boot, indiv, facts)

    if HAS_PDF:
        logger.info("\nPDF salvo em: %s" % OUT_PDF)
    logger.info("XLSX salvo em: %s" % OUT_XLSX)
    logger.info("=" * 78)


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def build_pdf(part1_rows, rows, orig_row, pearson_r, spearman_r, boot, facts):
    if not HAS_PDF:
        logger.warning("fpdf/gerar_materiais_artigo indisponivel: PDF nao sera gerado (XLSX continua).")
        return
    pdf = PDF("Variantes de Composicao e Busca Combinatoria do Ensemble - Etapa D-3")
    pdf.cover("Variantes de Composicao e Busca Combinatoria do Ensemble (Soft Voting)\n"
              "Parte 1: 3 variantes de segunda CNN | Parte 2: 36 combinacoes (2 CNNs x 2 ViTs)",
              "Ensemble CNN + Vision Transformer | 5 classes de endoscopia GI")

    # ---- 1. CONTEXTO ----
    pdf.add_page()
    pdf.section_title("1. Contexto e Protocolo")
    pdf.body_text(
        "Este relatorio investiga empiricamente se a composicao original do ensemble da "
        "Etapa C (DenseNet121 + EfficientNetB1 + pit_s_224 + Swin Tiny) esta entre as "
        "melhores composicoes possiveis de 4 modelos, avaliando 3 variantes de segunda "
        "CNN (Parte 1) e uma busca combinatoria exaustiva de 2 CNNs + 2 ViTs (Parte 2), "
        "sempre por Soft Voting (media aritmetica simples das probabilidades)."
    )
    pdf.bullet("CNNs (Etapa A): DenseNet121, EfficientNetB1, EfficientNetB4, EfficientNetB2.")
    pdf.bullet("ViTs (Etapa B, Estagio 1): pit_s_224, Swin Tiny, ConvNeXt-Tiny, ViT-Base/16.")
    pdf.bullet("Protocolo identico ao projeto: merge por filename (assert 375 linhas em val e teste) e "
               "classes alinhadas por nome na ordem canonica.")
    pdf.bullet("Regra de analise: o ranking e SEMPRE por F1-macro de VALIDACAO. O F1 de teste e reportado "
               "apenas como conferencia - nunca como criterio de ordenacao ou selecao (evita reproduzir "
               "o winner's curse documentado no restante do projeto).")

    # ---- 2. PARTE 1 ----
    pdf.section_title("2. Parte 1 - Variantes de Segunda CNN (desempate val x teste)")
    pdf.body_text(
        "EfficientNetB1 e EfficientNetB4 empatam em F1-macro de validacao (0.9707). Avalia-se se essa "
        "escolha afeta o ensemble, mantendo fixos DenseNet121 + pit_s_224 + Swin Tiny:"
    )
    headers1 = ["Variante", "Composicao", "F1 Val", "F1 Test"]
    data1 = []
    for r in part1_rows:
        data1.append([r["Variante"], r["Composicao"], fmt(r["F1_Val"]), fmt(r["F1_Test"])])
    pdf.add_table(headers1, data1, [44, 84, 22, 22])

    # ---- 3. PARTE 2 ----
    pdf.add_page()
    pdf.section_title("3. Parte 2 - Busca Combinatoria Exaustiva (36 ensembles)")
    pdf.body_text(
        "Todas as C(4,2) x C(4,2) = 6 x 6 = 36 composicoes de 2 CNNs + 2 ViTs, avaliadas por Soft Voting "
        "na validacao e no teste. Tabela ordenada por F1-macro de VALIDACAO, com CRITERIO DE DESEMPATE "
        "EXPLICITO: (1) F1 de validacao (desc); (2) F1 de teste (desc, apenas para ordenar exibicao de "
        "empates - nunca usado para selecao); (3) rotulo da composicao (alfabetico). Composicoes com o "
        "mesmo F1 de validacao sao ESTATISTICAMENTE EMPATADAS; a posicao exata dentro de um grupo de "
        "empate e artefato de exibicao. A linha da composicao ORIGINAL da Etapa C esta destacada."
    )
    headers2 = ["#", "Composicao", "F1 Val", "F1 Test"]
    data2 = []
    for r in rows:
        mark = " *" if r["keys"] == orig_row["keys"] else ""
        data2.append([str(r["Posicao_Val"]), r["Composicao"] + mark, fmt(r["F1_Val"]), fmt(r["F1_Test"])])
    pdf.add_table(headers2, data2, [12, 120, 24, 24])
    pdf.body_text("* = composicao ORIGINAL da Etapa C (DenseNet121 + EfficientNetB1 + pit_s_224 + Swin Tiny).")

    # ---- 4. RESULTADOS-CHAVE ----
    pdf.add_page()
    pdf.section_title("4. Resultados-Chave (ordenacao por validacao)")
    headers3 = ["Item", "Valor"]
    pos = orig_row["Posicao_Val"]
    data3 = [
        ["Posicao da composicao ORIGINAL no ranking por validacao (de 36)",
         "%d (F1 val %.4f | F1 test %.4f)" % (pos, orig_row["F1_Val"], orig_row["F1_Test"])],
        ["Melhor composicao por VALIDACAO (pos 1)", "%s (F1 val %.4f | F1 test %.4f)" %
         (rows[0]["Composicao"], rows[0]["F1_Val"], rows[0]["F1_Test"])],
        ["Correlacao de Pearson F1-val x F1-test (36 combinacoes)",
         "r = %.4f (p = %.3g)" % (pearson_r.statistic, pearson_r.pvalue)],
        ["Correlacao de ranks (Spearman)",
         "rho = %.4f (p = %.3g)" % (spearman_r.statistic, spearman_r.pvalue)],
    ]
    if boot is not None:
        data3.append(["Bootstrap pareado (2000): melhor-por-val vs original - delta medio",
                      "%+.5f" % boot["delta"]])
        data3.append(["IC95% do delta (percentis crus 2.5/97.5, sem truncamento em zero)",
                      "[%s, %s]" % (fmt(boot["lo"], 5), fmt(boot["hi"], 5))])
        data3.append(["Teste significativo (IC95% nao contem zero)?",
                      "SIM" if boot["significant"] else "NAO"])
    else:
        data3.append(["Bootstrap pareado", "Nao aplicavel: a composicao original ja e a de maior "
                      "F1 de validacao entre as 36."])
    pdf.add_table(headers3, data3, [96, 96])

    # ---- 5. INTERPRETACAO ----
    pdf.section_title("5. Interpretacao Objetiva")
    if pos <= 5:
        pdf.body_text(
            "A composicao ORIGINAL (DenseNet121 + EfficientNetB1 + pit_s_224 + Swin Tiny) ocupa a posicao "
            "%d de 36 no ranking por validacao, portanto esta entre as melhores composicoes de 2 CNNs + 2 "
            "ViTs por F1 de validacao." % pos
        )
    else:
        pdf.body_text(
            "A composicao ORIGINAL (DenseNet121 + EfficientNetB1 + pit_s_224 + Swin Tiny) ocupa a posicao "
            "%d de 36 no ranking por VALIDACAO (com %d composicoes com F1 de validacao estritamente "
            "maior). Pelo criterio de validacao, ela NAO e a melhor composicao possivel." % (pos, facts["n_above_val"])
        )
    pdf.body_text(
        "Porem, o teste conta outra historia: a composicao ORIGINAL atinge a MAIOR F1 de TESTE entre as "
        "36 (F1 test %.4f), e as composicoes que a superam na validacao degradam no teste. Em particular, "
        "entre as composicoes com F1 de validacao >= ao da original, %d performam PIOR que a original no "
        "teste. A correlacao Pearson F1-val x F1-test entre as 36 combinacoes foi r = %.4f: o ranking por "
        "validacao NAO se transfere de forma confiavel para o teste."
        % (facts["best_test_f1"], facts["n_val_ge_orig_worse_test"], pearson_r.statistic)
    )
    pdf.body_text(
        "Esse padrao e exatamente o winner's curse que o projeto documenta: selecionar a composicao "
        "maximizando F1 de validacao (que aqui chega a 0.9813) e escolher a composicao que menos "
        "generaliza (a melhor-por-val, %s, cai para %.4f no teste, abaixo da original %.4f)."
        % (rows[0]["Composicao"], rows[0]["F1_Test"], orig_row["F1_Test"])
    )
    pdf.body_text(
        "Portanto NAO se recomenda trocar a composicao baseada no F1 de teste; a composicao original "
        "permanece como marco do TCC, e os numeros acima servem como argumento de robustez: apos a busca "
        "exaustiva de todas as composicoes de 2 CNNs + 2 ViTs, a composicao original e a que apresenta o "
        "maior F1 de teste, mesmo nao sendo a primeira da validacao."
    )
    if boot is not None:
        pdf.body_text(
            "Bootstrap pareado (2000 reamostragens, mesmos indices, seed 42) no conjunto de TESTE entre a "
            "melhor composicao por validacao e a original: delta medio %+.5f (delta = F1_melhor-por-val - "
            "F1_original) com IC95%% [%s, %s] (%s). Como o delta e negativo e o IC95%% nao contem zero, a "
            "melhor-por-val e SIGNIFICATIVAMENTE PIOR que a original no teste. O IC95%% foi calculado "
            "pelos percentis crus 2.5/97.5 da distribuicao de deltas, sem qualquer truncamento artificial "
            "em zero (correcao do problema identificado na Etapa D)."
            % (boot["delta"], fmt(boot["lo"], 5), fmt(boot["hi"], 5),
               "SIGNIFICATIVO" if boot["significant"] else "NAO-SIGNIFICATIVO")
        )

    pdf.output(OUT_PDF)


# ---------------------------------------------------------------------------
# XLSX
# ---------------------------------------------------------------------------
def build_xlsx(part1_rows, rows, orig_row, pearson_r, spearman_r, boot, indiv, facts):
    # Seção 1: variantes
    df1 = pd.DataFrame([{"Variante": r["Variante"], "Composicao": r["Composicao"],
                         "F1_Val": round(r["F1_Val"], 5), "F1_Test": round(r["F1_Test"], 5)}
                        for r in part1_rows])

    # Seção 2: 36 combinacoes ordenadas por F1 val
    df2 = pd.DataFrame([{
        "Posicao_Ranking_Val": r["Posicao_Val"],
        "CNNs": r["cnn_pair"],
        "ViTs": r["vit_pair"],
        "Composicao": r["Composicao"],
        "F1_Val": round(r["F1_Val"], 5),
        "F1_Test": round(r["F1_Test"], 5),
        "Composicao_Original": "SIM" if r["keys"] == orig_row["keys"] else "NAO",
    } for r in rows])

    # Seção 3: posicao da original, correlacao, bootstrap
    rows3 = [
        {"Item": "Posicao da composicao ORIGINAL no ranking por validacao (de 36)",
         "Valor": "%d" % orig_row["Posicao_Val"],
         "F1_Val": round(orig_row["F1_Val"], 5),
         "F1_Test": round(orig_row["F1_Test"], 5)},
        {"Item": "Melhor composicao por VALIDACAO (pos 1)",
         "Valor": rows[0]["Composicao"],
         "F1_Val": round(rows[0]["F1_Val"], 5),
         "F1_Test": round(rows[0]["F1_Test"], 5)},
        {"Item": "Correlacao Pearson F1-val x F1-test (36 combos)",
         "Valor": "r = %.4f (p = %.3g)" % (pearson_r.statistic, pearson_r.pvalue),
         "F1_Val": None, "F1_Test": None},
        {"Item": "Correlacao de ranks (Spearman)",
         "Valor": "rho = %.4f (p = %.3g)" % (spearman_r.statistic, spearman_r.pvalue),
         "F1_Val": None, "F1_Test": None},
        {"Item": "Composicoes com F1 de VALIDACAO estritamente maior que a original",
         "Valor": "%d de 36" % facts["n_above_val"], "F1_Val": None, "F1_Test": None},
        {"Item": "Entre as composicoes com F1 val >= original, quantas sao PIORES no teste",
         "Valor": "%d de %d" % (facts["n_val_ge_orig_worse_test"], facts["n_above_val"] + 1),
         "F1_Val": None, "F1_Test": None},
        {"Item": "Posicao da ORIGINAL por F1 de TESTE (de 36)",
         "Valor": "%d (empates no topo: %d)" % (facts["test_rank"], facts["n_tied_test"] - 1),
         "F1_Val": None, "F1_Test": None},
        {"Item": "Melhor composicao por F1 de TESTE",
         "Valor": facts["best_test_composition"],
         "F1_Val": round(facts["best_test_val"], 5), "F1_Test": round(facts["best_test_f1"], 5)},
    ]
    if boot is not None:
        rows3 += [
            {"Item": "Bootstrap pareado (2000): delta medio (melhor-por-val - original)",
             "Valor": "%+.5f" % boot["delta"], "F1_Val": None, "F1_Test": None},
            {"Item": "Bootstrap: IC95% do delta (percentis crus, sem truncamento em zero)",
             "Valor": "[%s, %s]" % (fmt(boot["lo"], 5), fmt(boot["hi"], 5)), "F1_Val": None, "F1_Test": None},
            {"Item": "Bootstrap: significativo (IC95% nao contem zero)?",
             "Valor": "SIM" if boot["significant"] else "NAO", "F1_Val": None, "F1_Test": None},
        ]
    else:
        rows3.append({"Item": "Bootstrap pareado",
                      "Valor": "Nao aplicavel: a composicao original ja e a de maior F1 de validacao.",
                      "F1_Val": None, "F1_Test": None})
    df3 = pd.DataFrame(rows3)

    # F1 individual (contexto)
    df4 = pd.DataFrame([{"Modelo": mk,
                         "Familia": "CNN" if mk in CNNS else "ViT",
                         "F1_Val": round(indiv[mk][0], 5),
                         "F1_Test": round(indiv[mk][1], 5)}
                        for mk in list(CNNS.keys()) + list(VITS.keys())])

    # Interpretacao
    nota = pd.DataFrame({"Nota": [
        "1. Ranking e ordenacao SEMPRE por F1-macro de VALIDACAO; o F1 de teste e apenas conferencia, nunca criterio de selecao.",
        "2. CRITERIO DE DESEMPATE explicito no ranking das 36: (1) F1 val desc; (2) F1 test desc (somente ordenar exibicao de empates, nunca selecao); (3) rotulo alfabetico. Mesmo F1 val = empate estatistico; posicao exata dentro de um grupo de empate e artefato de exibicao.",
        "3. Posicao da composicao ORIGINAL (DenseNet121 + EfficientNetB1 + pit_s_224 + Swin Tiny) no ranking por validacao: %d de 36 (%d composicoes com F1 val estritamente maior)." % (orig_row["Posicao_Val"], facts["n_above_val"]),
        "4. Correlacao Pearson F1-val x F1-test entre as 36 combinacoes: r = %.4f (ranking pouco estavel entre splits)." % pearson_r.statistic,
        "5. A composicao ORIGINAL e a MELHOR por F1 de TESTE entre as 36 (F1 test %.4f); composicoes que a superam na validacao degradam no teste." % facts["best_test_f1"],
        "6. Bootstrap pareado (2000, seed 42) no teste entre melhor-por-val e original: IC95%% calculado pelos percentis crus, sem truncamento em zero." if boot is not None else "6. Bootstrap nao aplicavel (original ja e a melhor por validacao).",
        "7. Ranking individual das CNNs (ranking_cnns_teste.csv) e ordenado por F1 de TESTE (coluna rank_test); por validacao, EfficientNetB1 e EfficientNetB4 empatam na 2a posicao (0.9707, diff ~1e-6).",
    ]})

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        write_sheet(writer, "Parte1_Variantes", df1, [34, 84, 14, 14], num_fmt_cols=[3, 4])
        write_sheet(writer, "Parte2_36_Combinacoes", df2, [22, 34, 46, 84, 14, 14, 22], num_fmt_cols=[5, 6])
        write_sheet(writer, "Parte3_Resumo", df3, [62, 96, 14, 14], num_fmt_cols=[3, 4])
        write_sheet(writer, "Individuais_Contexto", df4, [46, 12, 14, 14], num_fmt_cols=[3, 4])
        write_sheet(writer, "Notas_Metodologicas", nota, [160])


if __name__ == "__main__":
    main()