from datetime import datetime
import os
import xml.etree.ElementTree as ET
import ee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
import warnings

# Ignora os avisos caso existam poucas amostras por classe no início
warnings.filterwarnings('ignore')

pasta_img = 'img_limpo'
pasta_json = 'json_limpo'

os.makedirs(pasta_img, exist_ok=True)
os.makedirs(pasta_json, exist_ok=True)

# 1. Inicializa o Earth Engine
ee.Initialize(project='samm-509820')

caminho_kml = 'Ground_Truth_Barra.kml'

# 2. LEITURA DINÂMICA (Classes e Polígonos)
tree = ET.parse(caminho_kml)
root = tree.getroot()

geometrias_ee = {}
classes_areas = {} 

print("\nAnalisando KML...")
# Busca todas as pastas (Folders) para definir as classes
for folder in root.findall('.//{*}Folder'):
    nome_pasta_elem = folder.find('{*}name')
    if nome_pasta_elem is not None:
        classe_nome = nome_pasta_elem.text.strip()
        
        # Ignora a pasta raiz padrão se ela não for uma classe real
        if classe_nome == 'Ground_Truth_Barra':
            # Se houver polígonos soltos na raiz, vamos assumir temporariamente como Construção_Civil
            classe_nome = 'Construção_Civil' 

        # Busca os polígonos
        for placemark in folder.findall('./{*}Placemark'):
            name_elem = placemark.find('{*}name')
            nome_area = name_elem.text.strip() if name_elem is not None else "SemNome"
            
            coords_elem = placemark.find('.//{*}coordinates')
            if coords_elem is not None:
                coords_str = coords_elem.text.strip()
                
                pontos_2d = []
                for ponto in coords_str.split():
                    partes = ponto.split(',')
                    if len(partes) >= 2:
                        pontos_2d.append((float(partes[0]), float(partes[1])))
                
                if len(pontos_2d) > 2:
                    geometria_shapely = Polygon(pontos_2d).buffer(0)
                    geometrias_ee[nome_area] = ee.Geometry(geometria_shapely.__geo_interface__)
                    classes_areas[nome_area] = classe_nome
                    print(f"✓ '{nome_area}' detectada (Classe: {classe_nome})")

data_inicio = '2016-01-01'
data_fim = datetime.today().strftime('%Y-%m-%d')

print(f'\nExtraindo dados do Sentinel-2 (com filtro de nuvens < 20%)...')

INDICES = ['NDVI', 'MNDWI', 'NDBI', 'BSI', 'SAVI', 'NDRE']
dfs_semestrais = {}

# 4. LOOP DE PROCESSAMENTO 
for nome_area, aoi_ee in geometrias_ee.items():
  print(f'Baixando série temporal: {nome_area}...')

  colecao = (
      ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(aoi_ee)
      .filterDate(data_inicio, data_fim)
      .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
  )

  def calcular_indices(img):
    ndvi = img.normalizedDifference(['B8', 'B4']).rename('NDVI')
    mndwi = img.normalizedDifference(['B3', 'B11']).rename('MNDWI')
    ndbi = img.normalizedDifference(['B11', 'B8']).rename('NDBI')
    bsi = img.expression(
        '((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))',
        {
            'B11': img.select('B11'),
            'B4': img.select('B4'),
            'B8': img.select('B8'),
            'B2': img.select('B2'),
        },
    ).rename('BSI')
    savi = img.expression(
        '(((B8 / 10000) - (B4 / 10000)) / ((B8 / 10000) + (B4 / 10000) + 0.5)) * 1.5',
        {
            'B8': img.select('B8'),
            'B4': img.select('B4'),
        },
    ).rename('SAVI')
    ndre = img.normalizedDifference(['B8', 'B5']).rename('NDRE')

    indices_img = ee.Image.cat([ndvi, mndwi, ndbi, bsi, savi, ndre])
    stats = indices_img.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi_ee, scale=10, maxPixels=1e9
    )
    data = img.date().format('YYYY-MM-dd')
    return ee.Feature(
        None,
        {
            'data': data,
            'NDVI': stats.get('NDVI'),
            'MNDWI': stats.get('MNDWI'),
            'NDBI': stats.get('NDBI'),
            'BSI': stats.get('BSI'),
            'SAVI': stats.get('SAVI'),
            'NDRE': stats.get('NDRE'),
        },
    )

  serie_temporal_ee = colecao.map(calcular_indices)

  dados_extraidos = serie_temporal_ee.reduceColumns(
      reducer=ee.Reducer.toList(7),
      selectors=['data', 'NDVI', 'MNDWI', 'NDBI', 'BSI', 'SAVI', 'NDRE'],
  ).getInfo()['list']

  df = pd.DataFrame(dados_extraidos, columns=['data'] + INDICES)
  df = df.dropna()
  df['data'] = pd.to_datetime(df['data'])
  df = df.sort_values('data')

  # Cria um JSON limpo para CADA polígono
  nome_arquivo_json = f"ndvi_limpo_{nome_area.lower().replace(' ', '_')}.json"
  caminho_json_completo = os.path.join(pasta_json, nome_arquivo_json)

  df_to_save = df.copy()
  df_to_save['data'] = df_to_save['data'].dt.strftime('%Y-%m-%d')
  df_to_save.to_json(caminho_json_completo, orient='records', indent=4)

  df['semestre_num'] = np.where(df['data'].dt.month <= 6, 1, 2)
  df['semestre'] = (
      df['data'].dt.year.astype(str) + '/S' + df['semestre_num'].astype(str)
  )

  agg_dict = {
      f'{idx_nome}_{stat}': (idx_nome, func)
      for idx_nome in INDICES
      for stat, func in (('medio', 'mean'), ('std', 'std'))
  }
  agg_dict['data_inicio'] = ('data', 'min')

  df_semestral = (
      df.groupby('semestre', as_index=False)
      .agg(**agg_dict)
      .sort_values('data_inicio')
  )

  df_semestral['nome_area'] = nome_area
  df_semestral['classe'] = classes_areas[nome_area]

  dfs_semestrais[nome_area] = df_semestral

nomes_plot = list(dfs_semestrais.keys())[:2]

if len(nomes_plot) == 2:
    fig, axes = plt.subplots(1, 2, figsize=(20, 6), sharey=True)
    cores = ['#2ca02c', '#1f77b4']
    bordas = ['#006400', '#0b406f']

    for idx, nome_area in enumerate(nomes_plot):
      df_sem = dfs_semestrais[nome_area]
      ax = axes[idx]

      barras = ax.bar(
          df_sem['semestre'],
          df_sem['NDVI_medio'],
          color=cores[idx],
          edgecolor=bordas[idx],
          alpha=0.85,
          width=0.6,
          label=f'NDVI ({nome_area})',
      )

      for barra in barras:
        altura = barra.get_height()
        ax.text(barra.get_x() + barra.get_width() / 2.0, altura + 0.01, f'{altura:.2f}', 
                ha='center', va='bottom', fontsize=8, fontweight='bold')

      ax.set_title(f'NDVI Semestral — {nome_area}', fontsize=12, fontweight='bold')
      ax.set_xlabel('Semestre', fontsize=10)
      ax.set_ylim(-0.1, 1.0)
      ax.tick_params(axis='x', rotation=45)
      ax.grid(axis='y', linestyle='--', alpha=0.6)
      ax.legend(loc='lower right')

    axes[0].set_ylabel('NDVI Médio', fontsize=12)
    plt.tight_layout()

    caminho_grafico = os.path.join(pasta_img, 'ndvi_semestral_comparativo.png')
    plt.savefig(caminho_grafico, dpi=300)
    plt.show()

print("\n" + "="*50)
print(" TREINANDO MODELO MULTIVARIADO (MULTI-OUTPUT)")
print("="*50)

dataset_final = pd.concat(list(dfs_semestrais.values()), ignore_index=True)
dataset_final = dataset_final.fillna(0)

# Define as classes de Vegetação Saudável vs Resto
classes_saudaveis = ['Mangue', 'Mangue_Saudavel', 'Mata', 'Vegetacao']
dataset_final['Classe_Binaria'] = np.where(
    dataset_final['classe'].isin(classes_saudaveis), 
    'Saudavel', 
    'Alterado'
)

# Variáveis preditoras (12 features: média e desvio padrão dos 6 índices)
feature_cols = [
    col for idx_nome in INDICES for col in (f'{idx_nome}_medio', f'{idx_nome}_std')
]
X = dataset_final[feature_cols]

# Matriz de alvos multivariada (2 variáveis de saída simultâneas)
target_cols = ['Classe_Binaria', 'classe']
Y = dataset_final[target_cols]

groups = dataset_final['nome_area']

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, Y['classe'], groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
Y_train, Y_test = Y.iloc[train_idx], Y.iloc[test_idx]

# Verifica se há pelo menos 2 classes em cada alvo de treino
if Y_train['Classe_Binaria'].nunique() > 1 and Y_train['classe'].nunique() > 1:
    # Pipeline com padronização (Z-score) + Regressão Logística Multivariada
    modelo_multivariado = make_pipeline(
        StandardScaler(),
        MultiOutputClassifier(LogisticRegression(solver='lbfgs', max_iter=1000))
    )
    
    modelo_multivariado.fit(X_train, Y_train)
    Y_pred = pd.DataFrame(
        modelo_multivariado.predict(X_test), 
        columns=target_cols, 
        index=Y_test.index
    )

    # Avaliação individual de cada saída do modelo multivariado
    for alvo in target_cols:
        print(f"\n[RESULTADOS PARA SAÍDA: {alvo.upper()}]")
        print("Matriz de Confusão:\n", confusion_matrix(Y_test[alvo], Y_pred[alvo]))
        print("\nMétricas:\n", classification_report(Y_test[alvo], Y_pred[alvo], zero_division=0))
        print("-" * 50)
else:
    print("Dados insuficientes para treino multivariado (verifique se o KML possui múltiplas classes).")