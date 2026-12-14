# Classificação de Anomalias em Imagens Endoscópicas usando Inteligência Artificial (Ensemble Heterogêneo CNN + ViT)

[![FAPEMA](https://img.shields.io/badge/FAPEMA-IC--JR--190%2F26-1f6feb)](https://www.fapema.br/)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Relatório Técnico e Fomento

Projeto desenvolvido no **Instituto Federal do Maranhão (IFMA) — Campus Grajaú**,
no âmbito da **Fábrica de Inovação**, com vigência **Out/2025 – Set/2026**.

- **Processo:** FAPEMA **IC-JR-190/26**
- **Apoio:** Fundação de Amparo à Pesquisa e ao Desenvolvimento Científico e
  Tecnológico do Maranhão (**FAPEMA**), **CAPES** (Código 001) e **CNPq**
- **Autores:** Breno Augusto Tamanini, Danilo Maia Oliveira
- **Orientador:** João Otavio Bandeira Diniz

Este repositório reúne o código, as probabilidades por imagem e as planilhas
consolidadas que sustentam o relatório técnico. Pesos treinados, imagens e
bancos de HPO **não** são versionados (ver
[O que NÃO está neste repositório](#o-que-não-está-neste-repositório)).

---

## Visão Geral

O projeto investiga a classificação de 5 classes de anomalias em imagens de
endoscopia gastrointestinal combinando dois paradigmas com vieses indutivos
distintos: **CNNs** (correlações locais) e **Vision Transformers** (atenção
global). O pipeline é dividido em três etapas:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ ETAPA A — CNNs (TensorFlow/Keras + Optuna)                                  │
│ 11 backbones × Optuna = 650 trials                                          │
│ DenseNet121, EfficientNetB0–B4, InceptionV3, MobileNetV2,                   │
│ ResNet50, ResNet101, VGG19                                                  │
│                         │                                                   │
│                         ▼  Top-4 por F1-macro                               │
│        DenseNet121 · EfficientNetB1 · EfficientNetB4 · EfficientNetB2       │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼────────────────────────────────────────┐
│ ETAPA B — Vision Transformers (PyTorch/timm)                                │
│ Estágio 0: 8 ViTs em Linear Probing (backbone congelado)                    │
│   deit3_small · swin_tiny · cvt_13 · pit_s · levit_192 ·                    │
│   coatnet_0 · convnext_tiny · vit_base/16                                   │
│                         │                                                   │
│                         ▼  Top-4 → Estágio 1 (Fine-tuning full + LLRD)      │
│        PiT-Small · ConvNeXt-Tiny · Swin-Tiny · ViT-Base/16                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼────────────────────────────────────────┐
│ ETAPA C — Ensemble Heterogêneo (2 CNNs + 2 ViTs)                            │
│ DenseNet121 + EfficientNetB1 + PiT-Small + Swin-Tiny                        │
│ Soft Voting · Weighted Voting (5-fold CV) · Stacking (LogReg L2)            │
│ Bootstrap pareado (2000 reamostragens, seed 42)                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Dataset

Imagens do **Kvasir** (Pogorelov et al., 2017), restritas a 5 classes:
`dyed-lifted-polyps`, `dyed-resection-margins`, `esophagitis`, `polyps` e
`ulcerative-colitis`.

- **2.500 imagens** (500 por classe)
- Split estratificado **70/15/15** com `seed=42`:
  **1.750 treino / 375 validação / 375 teste**
- Entrada dos modelos: **224 × 224 × 3**

Instruções completas de download e montagem: **[`data/README_data.md`](data/README_data.md)**.

---

## Resultados Principais

### Ensemble no conjunto de teste (375 imagens)

| Candidato | F1-macro | IC95% |
|---|---:|---:|
| **Ensemble — Soft Voting** | **97,33%** | **[95,60; 98,89]** |
| Ensemble — Weighted Voting (5-fold CV) | 96,00% | [93,89; 97,82] |
| PiT-Small (ViT, individual) | 96,53% | [94,59; 98,20] |
| Swin-Tiny (ViT, individual) | 95,18% | [92,71; 97,11] |
| DenseNet121 (CNN, individual) | 94,65% | [92,24; 96,76] |
| EfficientNetB1 (CNN, individual) | 94,14% | [91,83; 96,36] |

O **Soft Voting** (média aritmética das probabilidades, sem parâmetros a
calibrar) é o candidato recomendado: supera o melhor modelo individual e não
sofre o risco de overfitting de pesos observado no Weighted Voting.

### Efeito *winner's curse* (gap Validação → Teste)

| Modelo | Gap (p.p.) |
|---|---:|
| DenseNet121 | −2,68 |
| EfficientNetB1 | −2,93 |
| PiT-Small | −0,27 |
| Swin-Tiny | −1,36 |

As CNNs perdem mais desempenho ao sair da validação para o teste; os ViTs
generalizam de forma mais estável. Esse é um dos argumentos centrais para o
ensemble heterogêneo.

### Robustez da composição

- **Busca exaustiva de 36 composições** (C(4,2) CNNs × C(4,2) ViTs, Soft
  Voting): a correlação de Pearson entre F1 de validação e F1 de teste foi
  **r = 0,41** — o ranking de validação **não** se transfere de forma confiável
  para o teste. A composição original é a de maior F1 de teste entre as 36.
- **Varredura de 176.851 combinações de pesos** no simplex (passo 0,01):
  correlação F1-val × F1-test **r = 0,0277**, confirmando que calibrar pesos
  sobre 375 imagens de validação é instável (motivo para preferir o Soft
  Voting).

> **Nota sobre a Figura 1 do relatório técnico:** a 4ª CNN finalista usada no
> código e nas tabelas é a **EfficientNetB1** (e não a EfficientNetB3).

---

## Reprodutibilidade

> **Notebook passo a passo:** todo o fluxo descrito abaixo também pode ser
> executado em sequência por [`notebooks/Pipeline_Completo.ipynb`](notebooks/Pipeline_Completo.ipynb),
> com **Modo Rápido** (padrão, sem GPU, usa `probs/`) e **Modo Completo**
> (treinamento, requer GPU e `Dataset_Split/`).

### Caminho 1 — Rápido, sem GPU (segundos)

Reproduz o ensemble a partir das probabilidades já extraídas em `probs/`
(30 CSVs = 15 modelos × validação/teste):

```bash
python -m pip install -r requirements-ensemble.txt

python src/06_run_ensemble.py
python src/07_robustness_36_compositions.py
```

`06_run_ensemble.py` valida o alinhamento por `filename` (375 linhas em
validação e 375 em teste), reordena as classes pela ordem canônica e imprime um
**sanity check** comparando o F1-macro do Soft Voting com **0,9733**
(tolerância ±0,005).

Saídas em `results/`:

- `ensemble_benchmark_results.xlsx`
- `relatorio_ensemble_resultados.txt`
- `relatorio_logica_ensemble.txt`
- `ensemble_grid_combinatorio.xlsx` (script 07)

### Caminho 2 — Pipeline completo (GPU)

```bash
# Etapa A — CNNs
python -m pip install -r requirements-cnn.txt
python src/01_split_dataset.py
python src/02_train_cnn_optuna.py
python src/05_extract_probs_cnn.py

# Etapa B — ViTs
python -m pip install -r requirements-vit.txt
python src/03_train_vit_stage0.py
python src/04_train_vit_stage1_llrd.py
python src/05_extract_probs_vit.py

# Etapa C — Ensemble
python -m pip install -r requirements-ensemble.txt
python src/06_run_ensemble.py
```

> **Atenção:** TensorFlow 2.10 e PyTorch 2.6 exigem ambientes separados
> (`requirements-cnn.txt` e `requirements-vit.txt`). O pipeline completo
> pressupõe `Dataset_Split/` montado e os pesos/checkpoints treinados nas
> pastas `weights/` e `checkpoints_stage1/` (não versionados).

---

## Estrutura do Repositório

```
endo-cnn-vit-ensemble/
├── probs/                     # 30 CSVs de probabilidades (15 modelos × val/test)
├── results/                   # planilhas oficiais consolidadas
│   ├── cnn_evolucao_optuna.xlsx
│   ├── vision_transformers_estagio0.xlsx
│   ├── vision_transformers_estagio1.xlsx
│   ├── ensemble_estagio2.xlsx
│   └── ensemble_grid_combinatorio.xlsx
├── src/
│   ├── 01_split_dataset.py
│   ├── 02_train_cnn_optuna.py
│   ├── 03_train_vit_stage0.py
│   ├── 04_train_vit_stage1_llrd.py
│   ├── 05_extract_probs_cnn.py
│   ├── 05_extract_probs_vit.py
│   ├── 06_run_ensemble.py
│   ├── 07_robustness_36_compositions.py
│   └── 07_grid_search_weights.py
├── data/README_data.md        # instruções do dataset Kvasir
├── docs/                      # relatório técnico (PDF)
├── requirements-ensemble.txt
├── requirements-cnn.txt
├── requirements-vit.txt
├── LICENSE
└── README.md
```

### Scripts

| Script | Etapa | Função |
|---|---|---|
| `01_split_dataset.py` | Dados | Split estratificado 70/15/15 do Kvasir (`seed=42`). |
| `02_train_cnn_optuna.py` | A | HPO Optuna por backbone CNN (650 trials), treino e métricas. |
| `03_train_vit_stage0.py` | B | Estágio 0 — Linear Probing de 8 ViTs. |
| `04_train_vit_stage1_llrd.py` | B | Estágio 1 — Fine-tuning completo com LLRD. |
| `05_extract_probs_cnn.py` | C | Extrai probabilidades val/test das CNNs para CSV. |
| `05_extract_probs_vit.py` | C | Extrai probabilidades val/test dos ViTs para CSV. |
| `06_run_ensemble.py` | C | Soft/Weighted/Stacking, bootstrap pareado e relatórios. |
| `07_robustness_36_compositions.py` | C | Busca exaustiva das 36 composições + Pearson/Spearman. |
| `07_grid_search_weights.py` | C | Varredura exaustiva de pesos no simplex. |

---

## O que NÃO está neste repositório

Por limite de tamanho e boas práticas de versionamento, **não** são incluídos:

- Pesos treinados (`.h5`, `.pth`) e checkpoints;
- Imagens do dataset Kvasir e splits (`kvasir-dataset/`, `Dataset_Split*/`);
- Bancos de estudos Optuna (`.db`);
- CSVs brutos da varredura de 176.851 pesos
  (`grid_weighted*_resultados.csv`);
- Experimentos paralelos fora do escopo do relatório (Retinex, CLAHE,
  schedulers, variantes 6modelos/top3teste/convnext);
- Ambientes virtuais e logs de execução.

O `.gitignore` já cobre todos esses casos. O que **é** versionado — scripts,
30 CSVs de probabilidades e planilhas consolidadas — é suficiente para
reproduzir o ensemble e auditar os resultados do relatório.

---

## Licença

Distribuído sob a licença **MIT**. Consulte [`LICENSE`](LICENSE).

Copyright (c) 2026 Breno Augusto Tamanini, Danilo Maia Oliveira,
João Otavio Bandeira Diniz.
