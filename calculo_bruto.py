from datetime import datetime
import json
import os
import xml.etree.ElementTree as ET
import ee
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from shapely.geometry import Polygon

# 1. Criação das pastas de saída brutas caso não existam
pasta_img = 'img_bruto'
pasta_json = 'json_bruto'

os.makedirs(pasta_img, exist_ok=True)
os.makedirs(pasta_json, exist_ok=True)

# 2. Inicializa o Earth Engine
ee.Initialize(project='samm-509820')

caminho_kml = 'Ground_Truth_Barra.kml'
nomes_das_areas = ['Area ponte1', 'Area ponte2']

# 3. Leitura e extração das geometrias do KML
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

# 4. Define o intervalo de datas completo
data_inicio = '2016-01-01'
data_fim = datetime.today().strftime('%Y-%m-%d')

print(f'\nBuscando TODAS as imagens Sentinel-2 de {data_inicio} até {data_fim}...')

dfs_brutos = {}

# 5. Loop de processamento para cada área (SEM FILTRO DE NUVENS)
for nome_area, aoi_ee in geometrias_ee.items():
  print(f'\n--- Processando (Bruto): {nome_area} ---')

  # Coleção SEM filtro de nuvens
  colecao = (
      ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(aoi_ee)
      .filterDate(data_inicio, data_fim)
  )

  def calcular_ndvi_bruto(img):
    ndvi_banda = img.normalizedDifference(['B8', 'B4']).rename('NDVI')
    stats = ndvi_banda.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi_ee, scale=10, maxPixels=1e9
    )
    data = img.date().format('YYYY-MM-dd')
    return ee.Feature(None, {'data': data, 'NDVI': stats.get('NDVI')})

  serie_temporal_ee = colecao.map(calcular_ndvi_bruto)

  # Extrai dados brutos do Earth Engine
  dados_extraidos = serie_temporal_ee.reduceColumns(
      reducer=ee.Reducer.toList(2), selectors=['data', 'NDVI']
  ).getInfo()['list']

  df = pd.DataFrame(dados_extraidos, columns=['data', 'NDVI'])
  df = df.dropna()
  df['data'] = pd.to_datetime(df['data'])
  df = df.sort_values('data')

  # Salva série individual em JSON na pasta json_bruto
  nome_arquivo_json = f"ndvi_bruto_{nome_area.lower().replace(' ', '_')}.json"
  caminho_json_completo = os.path.join(pasta_json, nome_arquivo_json)

  dados_json = [
      {'data': row['data'].strftime('%Y-%m-%d'), 'NDVI': row['NDVI']}
      for _, row in df.iterrows()
  ]

  with open(caminho_json_completo, 'w', encoding='utf-8') as f:
    json.dump(dados_json, f, indent=4)

  print(f'✓ Total de {len(df)} imagens brutas processadas.')
  print(f'✓ Arquivo JSON salvo em: {caminho_json_completo}')

  dfs_brutos[nome_area] = df

# 6. Plotagem dos gráficos comparativos de séries temporais brutas lado a lado
fig, axes = plt.subplots(1, 2, figsize=(20, 6), sharey=True)

cores = ['#2ca02c', '#1f77b4']

for idx, nome_area in enumerate(nomes_das_areas):
  df_b = dfs_brutos[nome_area]
  ax = axes[idx]

  ax.plot(
      df_b['data'],
      df_b['NDVI'],
      marker='o',
      markersize=2.5,
      color=cores[idx],
      linestyle='-',
      linewidth=0.7,
      alpha=0.7,
      label=f'NDVI Bruto ({nome_area})',
  )

  ax.set_title(
      f'Série Temporal Bruta — {nome_area}', fontsize=12, fontweight='bold'
  )
  ax.set_xlabel('Data da Passagem do Satélite', fontsize=10)
  ax.set_ylim(-0.2, 1.0)

  ax.xaxis.set_major_locator(mdates.YearLocator())
  ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
  ax.xaxis.set_minor_locator(mdates.MonthLocator())

  ax.grid(True, which='major', linestyle='--', alpha=0.6)
  ax.grid(True, which='minor', linestyle=':', alpha=0.3)
  ax.legend(loc='lower right')

axes[0].set_ylabel('NDVI Médio', fontsize=12)
plt.tight_layout()

# Salva o gráfico comparativo bruto na pasta img_bruto
caminho_grafico = os.path.join(
    pasta_img, 'ndvi_bruto_comparativo_ponte1_ponte2.png'
)
plt.savefig(caminho_grafico, dpi=300)
plt.show()

print(f'\n✓ Gráfico comparativo bruto salvo com sucesso em: {caminho_grafico}')