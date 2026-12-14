import os
import shutil
import random

# =====================================================================
# 1. CONFIGURAÇÕES DOS DIRETÓRIOS E PROPORÇÕES
# =====================================================================
# Caminho da pasta onde suas imagens estão atualmente (mude para o seu caminho real)
pasta_origem = r'kvasir-dataset'

# Caminho da nova pasta que o script vai criar com a estrutura certinha
pasta_destino = 'Dataset_Split'  # Mudei para bater com o seu código principal!

# Proporções da divisão: 70% treino, 15% validação, 15% teste
proporcao_treino = 0.70
proporcao_val = 0.15
# O teste ficará automaticamente com o restante (0.15)

# O nome exato das pastas das suas 5 classes
classes = [
    'esophagitis',
    'dyed-resection-margins',
    'polyps',
    'dyed-lifted-polyps',
    'ulcerative-colitis'
]

# =====================================================================
# 2. CRIANDO A NOVA ESTRUTURA DE PASTAS (Treino, Val, Teste)
# =====================================================================
print("Criando a estrutura de diretórios...")

# Define os caminhos principais
dir_treino = os.path.join(pasta_destino, 'train')
dir_val = os.path.join(pasta_destino, 'val')
dir_teste = os.path.join(pasta_destino, 'test')

for classe in classes:
    # Cria as subpastas para cada classe dentro de 'train', 'val' e 'test'
    os.makedirs(os.path.join(dir_treino, classe), exist_ok=True)
    os.makedirs(os.path.join(dir_val, classe), exist_ok=True)
    os.makedirs(os.path.join(dir_teste, classe), exist_ok=True)

# =====================================================================
# 3. SEPARANDO E COPIANDO AS IMAGENS
# =====================================================================
for classe in classes:
    print(f"\nProcessando a classe: {classe}...")

    # Caminho de onde vamos puxar as imagens dessa classe
    caminho_classe_origem = os.path.join(pasta_origem, classe)

    # Verifica se a pasta de origem realmente existe
    if not os.path.exists(caminho_classe_origem):
        print(f"⚠️ AVISO: A pasta {caminho_classe_origem} não foi encontrada. Pulando...")
        continue

    # Pega uma lista com o nome de todos os arquivos de imagem da pasta
    imagens = [f for f in os.listdir(caminho_classe_origem) if os.path.isfile(os.path.join(caminho_classe_origem, f))]

    if len(imagens) == 0:
        print(f"⚠️ AVISO: Nenhuma imagem encontrada na pasta {classe}.")
        continue

    # Embaralha a lista de imagens para garantir uma divisão aleatória
    random.seed(42)  # Usamos uma semente para que o resultado seja reprodutível
    random.shuffle(imagens)

    # Calcula onde fazer os "cortes" na lista
    qtd_total = len(imagens)
    ponto_corte_treino = int(qtd_total * proporcao_treino)
    ponto_corte_val = int(qtd_total * (proporcao_treino + proporcao_val))

    # Fatiando a lista em 3 partes
    imagens_treino = imagens[:ponto_corte_treino]
    imagens_val = imagens[ponto_corte_treino:ponto_corte_val]
    imagens_teste = imagens[ponto_corte_val:]

    # Copiando as imagens de TREINO
    for img in imagens_treino:
        origem_img = os.path.join(caminho_classe_origem, img)
        destino_img = os.path.join(dir_treino, classe, img)
        shutil.copy2(origem_img, destino_img)

    # Copiando as imagens de VALIDAÇÃO
    for img in imagens_val:
        origem_img = os.path.join(caminho_classe_origem, img)
        destino_img = os.path.join(dir_val, classe, img)
        shutil.copy2(origem_img, destino_img)

    # Copiando as imagens de TESTE
    for img in imagens_teste:
        origem_img = os.path.join(caminho_classe_origem, img)
        destino_img = os.path.join(dir_teste, classe, img)
        shutil.copy2(origem_img, destino_img)

    print(f"✅ {classe}: {len(imagens_treino)} Treino | {len(imagens_val)} Validação | {len(imagens_teste)} Teste.")

print(f"\n🎉 Separação concluída com sucesso! Verifique a pasta '{pasta_destino}'.")