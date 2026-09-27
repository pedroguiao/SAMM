from datetime import datetime
import os
import xml.etree.ElementTree as ET
import ee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

pasta_img = 'img_limpo'
pasta_json = 'json_limpo'

os.makedirs(pasta_img, exist_ok=True)
os.makedirs(pasta_json, exist_ok=True)

# 1. Inicializa o Earth Engine
ee.Initialize(project='samm-509820')

caminho_kml = 'Ground_Truth_Barra.kml'
nomes_das_areas = ['Area ponte1', 'Area ponte2']

# 2. Leitura e extração das geometrias do KML
tree = ET.parse(caminho_kml)
root = tree.getroot()

geometrias_ee = {}

for nome_area in nomes_das_areas:
  coords_str = None
  for placemark in root.iter():
    if placemark.tag.endswith('Placemark'):
      name_elem = placemark.find('{*}name')
      if name_elem is not None and name_elem.text == nome_area:
        coords_elem = placemark.find('.//{*}coordinates')
        if coords_elem is not None:
          coords_str = coords_elem.text.strip()
          break

  if not coords_str:
    raise ValueError(
        f"Não foi possível extrair as coordenadas da '{nome_area}'."
    )

  # Converte coordenadas para tuplas 2D (lon, lat)
  pontos_2d = []
  for ponto in coords_str.split():
    partes = ponto.split(',')
    if len(partes) >= 2:
      pontos_2d.append((float(partes[0]), float(partes[1])))

  geometria_shapely = Polygon(pontos_2d).buffer(0)
  geometrias_ee[nome_area] = ee.Geometry(geometria_shapely.__geo_interface__)
  print(f"✓ Geometria '{nome_area}' carregada com sucesso.")

# 3. Define o intervalo de datas: de 01/01/2016 até HOJE
data_inicio = '2016-01-01'
data_fim = datetime.today().strftime('%Y-%m-%d')

print(f'\nFiltrando imagens Sentinel-2 de {data_inicio} até {data_fim}...')

dfs_semestrais = {}

# 4. Loop de processamento para cada área
for nome_area, aoi_ee in geometrias_ee.items():
  print(f'\n--- Processando: {nome_area} ---')

  # Filtragem da Coleção Harmonizada Sentinel-2 SR
  colecao = (
      ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(aoi_ee)
      .filterDate(data_inicio, data_fim)
      .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
  )

  def calcular_ndvi_medio(img):
    ndvi_banda = img.normalizedDifference(['B8', 'B4']).rename('NDVI')
    stats = ndvi_banda.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi_ee, scale=10, maxPixels=1e9
    )
    data = img.date().format('YYYY-MM-dd')
    return ee.Feature(None, {'data': data, 'NDVI': stats.get('NDVI')})

  serie_temporal_ee = colecao.map(calcular_ndvi_medio)

  # Extrai dados do Earth Engine
  dados_extraidos = serie_temporal_ee.reduceColumns(
      reducer=ee.Reducer.toList(2), selectors=['data', 'NDVI']
  ).getInfo()['list']

  df = pd.DataFrame(dados_extraidos, columns=['data', 'NDVI'])
  df = df.dropna()
  df['data'] = pd.to_datetime(df['data'])
  df = df.sort_values('data')

  # Salva série individual completa na pasta json_limpo
  nome_arquivo_json = f"ndvi_limpo_{nome_area.lower().replace(' ', '_')}.json"
  caminho_json_completo = os.path.join(pasta_json, nome_arquivo_json)

  df_to_save = df.copy()
  df_to_save['data'] = df_to_save['data'].dt.strftime('%Y-%m-%d')
  df_to_save.to_json(caminho_json_completo, orient='records', indent=4)
  print(f'✓ Total de {len(df)} pontos salvos em: {caminho_json_completo}')

  # Agrupamento semestral
  df['semestre_num'] = np.where(df['data'].dt.month <= 6, 1, 2)
  df['semestre'] = (
      df['data'].dt.year.astype(str) + '/S' + df['semestre_num'].astype(str)
  )

  df_semestral = (
      df.groupby('semestre', as_index=False)
      .agg(
          NDVI_medio=('NDVI', 'mean'),
          NDVI_std=('NDVI', 'std'),
          data_inicio=('data', 'min'),
      )
      .sort_values('data_inicio')
  )

  dfs_semestrais[nome_area] = df_semestral

# 6. Plotagem dos gráficos lado a lado para comparação
fig, axes = plt.subplots(1, 2, figsize=(20, 6), sharey=True)

cores = ['#2ca02c', '#1f77b4']
bordas = ['#006400', '#0b406f']

for idx, nome_area in enumerate(nomes_das_areas):
  df_sem = dfs_semestrais[nome_area]
  ax = axes[idx]

  barras = ax.bar(
      df_sem['semestre'],
      df_sem['NDVI_medio'],
      color=cores[idx],
      edgecolor=bordas[idx],
      alpha=0.85,
      width=0.6,
      label=f'NDVI Semestral ({nome_area})',
  )

  for barra in barras:
    altura = barra.get_height()
    ax.text(
        barra.get_x() + barra.get_width() / 2.0,
        altura + 0.01,
        f'{altura:.2f}',
        ha='center',
        va='bottom',
        fontsize=8,
        fontweight='bold',
    )

  ax.set_title(
      f'NDVI Semestral — {nome_area}', fontsize=12, fontweight='bold'
  )
  ax.set_xlabel('Semestre', fontsize=10)
  ax.set_ylim(-0.1, 1.0)
  ax.tick_params(axis='x', rotation=45)
  ax.grid(axis='y', linestyle='--', alpha=0.6)
  ax.legend(loc='lower right')

axes[0].set_ylabel('NDVI Médio', fontsize=12)
plt.tight_layout()

# Salva o gráfico comparativo na pasta img_limpo
caminho_grafico = os.path.join(
    pasta_img, 'ndvi_semestral_ponte1_ponte2.png'
)
plt.savefig(caminho_grafico, dpi=300)
plt.show()

print(f'\n✓ Gráfico comparativo salvo com sucesso em: {caminho_grafico}')