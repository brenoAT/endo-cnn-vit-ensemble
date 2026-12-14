# Dataset — Kvasir (5 classes)

Este repositório **não distribui imagens**. O dataset utilizado é o
**Kvasir** (Pogorelov et al., 2017), publicamente disponível.

## 1. Download

Baixe o Kvasir em:

- <https://datasets.simula.no/kvasir/>
- Referência: Pogorelov, K., Randel, K. R., Griwodz, C., et al. (2017).
  *Kvasir: A Multi-Class Image Dataset for Computer Aided Gastrointestinal
  Disease Detection*. In: Proceedings of the 8th ACM on Multimedia Systems
  Conference (MMSys), pp. 164–169.

## 2. Classes utilizadas

Selecione apenas as **5 classes** do problema multiclasse:

| Classe | Pasta esperada |
|---|---|
| Esofagite | `esophagitis` |
| Margens de ressecção coradas | `dyed-resection-margins` |
| Pólipos | `polyps` |
| Pólipos elevados corados | `dyed-lifted-polyps` |
| Colite ulcerativa | `ulcerative-colitis` |

## 3. Montagem do subconjunto

1. Selecione **500 imagens por classe** (2.500 imagens no total).
2. Organize-as em `kvasir-dataset/<classe>/` na raiz do repositório.
3. Execute o split estratificado:

   ```bash
   python src/01_split_dataset.py
   ```

   O script usa `seed=42` e a proporção **70/15/15**, gerando:

   - `Dataset_Split/train/` — 1.750 imagens (350 por classe)
   - `Dataset_Split/val/` — 375 imagens (75 por classe)
   - `Dataset_Split/test/` — 375 imagens (75 por classe)

4. Redimensione as imagens para **224 × 224 × 3** (o pipeline de treino já
   aplica `resize` para 224×224; manter a resolução original do Kvasir também
   é aceitável, pois o redimensionamento ocorre no carregamento).

## 4. Estrutura final esperada

```
endo-cnn-vit-ensemble/
├── kvasir-dataset/            # 2.500 imagens (5 classes × 500) — não versionado
└── Dataset_Split/             # gerado pelo 01_split_dataset.py — não versionado
    ├── train/                 # 1.750 imagens
    ├── val/                   # 375 imagens
    └── test/                  # 375 imagens
```

> `kvasir-dataset/` e `Dataset_Split*/` estão no `.gitignore`.
> As imagens nunca devem ser enviadas ao GitHub.
