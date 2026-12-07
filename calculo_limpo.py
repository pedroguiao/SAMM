from datetime import datetime
import os
import warnings
import xml.etree.ElementTree as ET

import ee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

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
for folder in root.findall('.//{*}Folder'):
    nome_pasta_elem = folder.find('{*}name')
    if nome_pasta_elem is not None:
        classe_nome = nome_pasta_elem.text.strip()

        if classe_nome == 'Ground_Truth_Barra':
            classe_nome = 'Construção_Civil'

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

print('\nExtraindo dados do Sentinel-2 (com filtro de nuvens < 20%)...')

INDICES = ['NDVI', 'MNDWI', 'NDBI', 'BSI', 'SAVI', 'NDRE']
dfs_semestrais = {}

# 3. LOOP DE PROCESSAMENTO SENTINEL-2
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

# 4. GRÁFICO COMPARATIVO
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
            ax.text(
                barra.get_x() + barra.get_width() / 2.0,
                altura + 0.01,
                f'{altura:.2f}',
                ha='center',
                va='bottom',
                fontsize=8,
                fontweight='bold',
            )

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

# ==============================================================================
# 5. PREPARAÇÃO DO DATASET PARA MODELAGEM
# ==============================================================================
dataset_final = pd.concat(list(dfs_semestrais.values()), ignore_index=True).fillna(0)

classes_saudaveis = ['Mangue', 'Mangue_Saudavel', 'Mata', 'Vegetacao']
dataset_final['Classe_Binaria'] = np.where(
    dataset_final['classe'].isin(classes_saudaveis),
    'Saudavel',
    'Alterado',
)

feature_cols = [
    col for idx_nome in INDICES for col in (f'{idx_nome}_medio', f'{idx_nome}_std')
]
X = dataset_final[feature_cols]
y_bin = dataset_final['Classe_Binaria']
y_multi = dataset_final['classe']
groups = dataset_final['nome_area']


# Função auxiliar reutilizável para treinar e avaliar ambos os modelos em qualquer split
def avaliar_split(train_idx, test_idx, exibir_sumario_sm=False, rotulo=""):
    X_tr_raw, X_te_raw = X.iloc[train_idx], X.iloc[test_idx]
    yb_tr, yb_te = y_bin.iloc[train_idx], y_bin.iloc[test_idx]
    ym_tr, ym_te = y_multi.iloc[train_idx], y_multi.iloc[test_idx]

    scaler = StandardScaler()
    X_tr_sc = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=feature_cols, index=X_tr_raw.index)
    X_te_sc = pd.DataFrame(scaler.transform(X_te_raw), columns=feature_cols, index=X_te_raw.index)

    X_tr_sm = sm.add_constant(X_tr_sc, has_constant='add')
    X_te_sm = sm.add_constant(X_te_sc, has_constant='add')

    acc_sm_b, f1_sm_b, acc_sm_m, f1_sm_m = np.nan, np.nan, np.nan, np.nan
    res_sm_b, res_sm_m = None, None

    # --- 1. STATSMODELS (Binário e Multinomial) ---
    if yb_tr.nunique() > 1 and yb_te.nunique() > 0:
        try:
            res_sm_b = sm.Logit((yb_tr == 'Saudavel').astype(int), X_tr_sm).fit(
                method='bfgs', maxiter=1000, disp=False
            )
            pred_sm_b = np.where(res_sm_b.predict(X_te_sm) >= 0.5, 'Saudavel', 'Alterado')
            acc_sm_b = accuracy_score(yb_te, pred_sm_b)
            f1_sm_b = f1_score(yb_te, pred_sm_b, average='macro', zero_division=0)
        except Exception:
            pass

    if ym_tr.nunique() > 1 and ym_te.nunique() > 0:
        try:
            cats_tr = sorted(ym_tr.unique())
            m_num_tr = {c: i for i, c in enumerate(cats_tr)}
            m_txt_tr = {i: c for i, c in enumerate(cats_tr)}
            res_sm_m = sm.MNLogit(ym_tr.map(m_num_tr), X_tr_sm).fit(
                method='bfgs', maxiter=1000, disp=False
            )
            probs_sm_m = res_sm_m.predict(X_te_sm).values
            pred_sm_m = pd.Series(np.argmax(probs_sm_m, axis=1)).map(m_txt_tr)
            acc_sm_m = accuracy_score(ym_te, pred_sm_m)
            f1_sm_m = f1_score(ym_te, pred_sm_m, average='macro', zero_division=0)
        except Exception:
            pass

    # --- 2. SCIKIT-LEARN (Binário e Multinomial) ---
    acc_sk_b, f1_sk_b, acc_sk_m, f1_sk_m = np.nan, np.nan, np.nan, np.nan
    target_cols = ['Classe_Binaria', 'classe']
    Y_tr = dataset_final.iloc[train_idx][target_cols]
    Y_te = dataset_final.iloc[test_idx][target_cols]

    if Y_tr['Classe_Binaria'].nunique() > 1 and Y_tr['classe'].nunique() > 1:
        clf_sk = MultiOutputClassifier(LogisticRegression(solver='lbfgs', max_iter=1000))
        clf_sk.fit(X_tr_sc, Y_tr)
        Y_pred_sk = pd.DataFrame(clf_sk.predict(X_te_sc), columns=target_cols, index=Y_te.index)

        acc_sk_b = accuracy_score(Y_te['Classe_Binaria'], Y_pred_sk['Classe_Binaria'])
        f1_sk_b = f1_score(Y_te['Classe_Binaria'], Y_pred_sk['Classe_Binaria'], average='macro', zero_division=0)
        acc_sk_m = accuracy_score(Y_te['classe'], Y_pred_sk['classe'])
        f1_sk_m = f1_score(Y_te['classe'], Y_pred_sk['classe'], average='macro', zero_division=0)

    if exibir_sumario_sm and res_sm_b is not None and res_sm_m is not None:
        print("\n" + "-" * 75)
        print(f" DETALHAMENTO ESTATÍSTICO STATSMODELS ({rotulo})")
        print("-" * 75)
        print(res_sm_b.summary())
        print(res_sm_m.summary())

    return {
        'Semestres_Treino/Teste': f"{len(train_idx)}/{len(test_idx)}",
        'SM_Bin_Acc': acc_sm_b,
        'SK_Bin_Acc': acc_sk_b,
        'SM_Multi_Acc': acc_sm_m,
        'SK_Multi_Acc': acc_sk_m,
        'SM_Multi_F1': f1_sm_m,
        'SK_Multi_F1': f1_sk_m,
    }


# ==============================================================================
# 6A. ABORDAGEM 1: HOLD-OUT AGRUPADO (70% TREINO / 30% TESTE)
# ==============================================================================
print("\n" + "=" * 75)
print(" [ABORDAGEM 1] DIVISÃO FIXA: 70% TREINO / 30% TESTE (HOLD-OUT)")
print("=" * 75)

rotulo_div = "70% Treino / 30% Teste"
gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, test_idx = next(gss.split(X, y_multi, groups=groups))

metricas_70_30 = avaliar_split(
    train_idx,
    test_idx,
    exibir_sumario_sm=True,
    rotulo=rotulo_div,
)
metricas_70_30['Divisao'] = rotulo_div

df_70_30 = pd.DataFrame([metricas_70_30])[
    [
        'Divisao',
        'Semestres_Treino/Teste',
        'SM_Bin_Acc',
        'SK_Bin_Acc',
        'SM_Multi_Acc',
        'SK_Multi_Acc',
        'SM_Multi_F1',
        'SK_Multi_F1',
    ]
]

print("\n" + "=" * 75)
print(" RESULTADOS HOLD-OUT (70% TREINO / 30% TESTE)")
print("=" * 75)
print(df_70_30.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
df_70_30.to_csv(os.path.join(pasta_json, 'tabela_resultado_70_30.csv'), index=False)


# ==============================================================================
# 6B. ABORDAGEM 2 (PARALELA): VALIDAÇÃO CRUZADA GROUP K-FOLD
# ==============================================================================
n_grupos_unicos = groups.nunique()
k_folds = min(5, n_grupos_unicos)

print("\n" + "=" * 75)
print(f" [ABORDAGEM 2] VALIDAÇÃO CRUZADA GROUP K-FOLD (K = {k_folds} FOLDS)")
print("=" * 75)

if k_folds >= 2:
    gkf = GroupKFold(n_splits=k_folds)
    tabela_kfold = []

    for fold_num, (train_idx, test_idx) in enumerate(gkf.split(X, y_multi, groups=groups), start=1):
        areas_teste = ", ".join(sorted(groups.iloc[test_idx].unique()))
        metricas_fold = avaliar_split(train_idx, test_idx, exibir_sumario_sm=False)
        metricas_fold['Fold'] = f"Fold {fold_num}"
        metricas_fold['Areas_Teste'] = areas_teste
        tabela_kfold.append(metricas_fold)

    df_kfold = pd.DataFrame(tabela_kfold)[
        [
            'Fold',
            'Areas_Teste',
            'Semestres_Treino/Teste',
            'SM_Bin_Acc',
            'SK_Bin_Acc',
            'SM_Multi_Acc',
            'SK_Multi_Acc',
            'SM_Multi_F1',
            'SK_Multi_F1',
        ]
    ]

    print("\n--- Desempenho por Fold ---")
    print(df_kfold.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    cols_metricas = [
        'SM_Bin_Acc',
        'SK_Bin_Acc',
        'SM_Multi_Acc',
        'SK_Multi_Acc',
        'SM_Multi_F1',
        'SK_Multi_F1',
    ]
    resumo_kfold = pd.DataFrame({
        'Metrica': cols_metricas,
        'Media_KFold': df_kfold[cols_metricas].mean().values,
        'Desvio_Padrao': df_kfold[cols_metricas].std().values,
    })

    print("\n--- Resumo Geral Group K-Fold (Média ± Desvio Padrão) ---")
    print(resumo_kfold.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    df_kfold.to_csv(os.path.join(pasta_json, 'tabela_kfold_detalhada.csv'), index=False)
    resumo_kfold.to_csv(os.path.join(pasta_json, 'tabela_kfold_resumo.csv'), index=False)
else:
    print("Aviso: Número insuficiente de polígonos distintos no KML para executar GroupKFold (mínimo: 2).")