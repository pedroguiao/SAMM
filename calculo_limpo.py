from datetime import datetime
import os
import sys
import warnings
import xml.etree.ElementTree as ET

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
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings('ignore')

PROJETO_GEE = 'samm-509820'
CAMINHO_KML = 'Ground_Truth_Barra.kml'
pasta_img = 'img_limpo'
pasta_json = 'json_limpo'
pasta_tabelas = 'tabelas_resultados'
data_inicio = '2016-01-01'

indices = ['NDVI', 'MNDWI', 'NDBI', 'BSI', 'SAVI', 'NDRE']
classes_saudaveis = ['Mangue', 'Mangue_Saudavel', 'Mata', 'Vegetacao']

K_ALVO = 10
FORCAR_GEE = '--forcar-gee' in sys.argv

os.makedirs(pasta_img, exist_ok=True)
os.makedirs(pasta_json, exist_ok=True)
os.makedirs(pasta_tabelas, exist_ok=True)

# 1. LEITURA DINÂMICA DO KML (Classes e Polígonos)

tree = ET.parse(CAMINHO_KML)
root = tree.getroot()

geometrias_shapely = {}
classes_areas = {}

print("\nAnalisando KML...")
for folder in root.findall('.//{*}Folder'):
    nome_pasta_elem = folder.find('{*}name')
    if nome_pasta_elem is not None and nome_pasta_elem.text:
        classe_nome = nome_pasta_elem.text.strip()

        if classe_nome == 'Ground_Truth_Barra':
            classe_nome = 'Construcao_Civil'

        for placemark in folder.findall('./{*}Placemark'):
            name_elem = placemark.find('{*}name')
            nome_area = (
                name_elem.text.strip()
                if (name_elem is not None and name_elem.text)
                else 'SemNome'
            )

            coords_elem = placemark.find('.//{*}coordinates')
            if coords_elem is not None and coords_elem.text and coords_elem.text.strip():
                pontos_2d = []
                for ponto in coords_elem.text.strip().split():
                    partes = ponto.split(',')
                    if len(partes) >= 2:
                        pontos_2d.append((float(partes[0]), float(partes[1])))

                if len(pontos_2d) > 2:
                    geometrias_shapely[nome_area] = Polygon(pontos_2d).buffer(0)
                    classes_areas[nome_area] = classe_nome

contagem_kml = pd.Series(classes_areas).value_counts()
print(f"{len(geometrias_shapely)} polígonos válidos detectados no KML:")
for cl, qtd in contagem_kml.items():
    print(f"  - {cl}: {qtd} polígonos")

# 2. CACHE

data_fim = datetime.today().strftime('%Y-%m-%d')
print('\nCarregando séries temporais (cache local + Sentinel-2 < 20% nuvens)...')

dfs_semestrais = {}
ee_mod = None
carregados_cache = 0
baixados_gee = 0

for nome_area, geom_shapely in geometrias_shapely.items():
    nome_arquivo_json = f"ndvi_limpo_{nome_area.lower().replace(' ', '_')}.json"
    caminho_json_completo = os.path.join(pasta_json, nome_arquivo_json)

    df = pd.DataFrame()
    if os.path.exists(caminho_json_completo) and not FORCAR_GEE:
        try:
            df_cache = pd.read_json(caminho_json_completo)
            if not df_cache.empty and all(c in df_cache.columns for c in ['data'] + indices):
                df = df_cache
                carregados_cache += 1
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        if ee_mod is None:
            import ee
            ee.Initialize(project=PROJETO_GEE)
            ee_mod = ee

        print(f'  Baixando série temporal do GEE: {nome_area}...')
        aoi_ee = ee_mod.Geometry(geom_shapely.__geo_interface__)

        colecao = (
            ee_mod.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(aoi_ee)
            .filterDate(data_inicio, data_fim)
            .filter(ee_mod.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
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

            indices_img = ee_mod.Image.cat([ndvi, mndwi, ndbi, bsi, savi, ndre])
            stats = indices_img.reduceRegion(
                reducer=ee_mod.Reducer.mean(), geometry=aoi_ee, scale=10, maxPixels=1e9
            )
            data = img.date().format('YYYY-MM-dd')
            return ee_mod.Feature(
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

        dados_extraidos = (
            colecao.map(calcular_indices)
            .reduceColumns(
                reducer=ee_mod.Reducer.toList(7),
                selectors=['data'] + indices,
            )
            .getInfo()['list']
        )

        df = pd.DataFrame(dados_extraidos, columns=['data'] + indices).dropna()
        if not df.empty:
            df['data'] = pd.to_datetime(df['data'])
            df = df.sort_values('data')
            df_to_save = df.copy()
            df_to_save['data'] = df_to_save['data'].dt.strftime('%Y-%m-%d')
            df_to_save.to_json(caminho_json_completo, orient='records', indent=4)
        baixados_gee += 1

    if df.empty:
        continue

    df['data'] = pd.to_datetime(df['data'])
    df = df.dropna(subset=indices).sort_values('data')

    df['semestre_num'] = np.where(df['data'].dt.month <= 6, 1, 2)
    df['semestre'] = (
        df['data'].dt.year.astype(str) + '/S' + df['semestre_num'].astype(str)
    )

    agg_dict = {
        f'{idx_nome}_{stat}': (idx_nome, func)
        for idx_nome in indices
        for stat, func in (('medio', 'mean'), ('std', 'std'))
    }
    agg_dict['data_inicio'] = ('data', 'min')

    df_semestral = (
        df.groupby('semestre', as_index=False)
        .agg(**agg_dict)
        .sort_values('data_inicio')
        .fillna(0)
    )
    df_semestral['nome_area'] = nome_area
    df_semestral['classe'] = classes_areas[nome_area]
    dfs_semestrais[nome_area] = df_semestral

print(f"Carregados do cache: {carregados_cache} | Baixados do GEE: {baixados_gee}")


# 3. Gráfico comparativo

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

        ax.set_title(f'NDVI Semestral - {nome_area}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Semestre', fontsize=10)
        ax.set_ylim(-0.1, 1.0)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        ax.legend(loc='lower right')

    axes[0].set_ylabel('NDVI Médio', fontsize=12)
    plt.tight_layout()
    caminho_grafico = os.path.join(pasta_img    , 'ndvi_semestral_comparativo.png')
    plt.savefig(caminho_grafico, dpi=300)
    plt.close()



# 4. datasets

dataset_final = pd.concat(list(dfs_semestrais.values()), ignore_index=True).fillna(0)
dataset_final['Classe_Binaria'] = np.where(
    dataset_final['classe'].isin(classes_saudaveis),
    'Saudavel',
    'Alterado',
)

feature_cols = [
    col for idx_nome in indices for col in (f'{idx_nome}_medio', f'{idx_nome}_std')
]
X = dataset_final[feature_cols]
y_bin = dataset_final['Classe_Binaria']
y_multi = dataset_final['classe']
groups = dataset_final['nome_area']

classes_unicas = sorted(y_multi.unique())
ordem_ref = [c for c in classes_unicas if c in classes_saudaveis] + [
    c for c in classes_unicas if c not in classes_saudaveis 
]


def _ajustar_logit(y_num, X_sm):
    for metodo in ('bfgs', 'lbfgs', 'newton'):
        try:
            res = sm.Logit(y_num, X_sm).fit(method=metodo, maxiter=1000, disp=False)
            if not np.isnan(np.asarray(res.params)).any():
                return res
        except Exception:
            continue
    return None


def _ajustar_mnlogit(y_codes, X_sm):
    for metodo in ('bfgs', 'lbfgs', 'newton'):
        try:
            res = sm.MNLogit(y_codes, X_sm).fit(method=metodo, maxiter=1000, disp=False)
            if not np.isnan(np.asarray(res.params)).any():
                return res
        except Exception:
            continue
    return None


def imprimir_matriz_e_relatorio(titulo, y_true, y_pred, labels):
    if y_pred is None:
        return
    print(f"\n--- {titulo} ---")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    df_cm = pd.DataFrame(
        cm,
        index=[f'Real: {c}' for c in labels],
        columns=[f'Pred: {c}' for c in labels],
    )
    print("Matriz de Confusão:")
    print(df_cm.to_string())
    print("\nMétricas (Precision / Recall / F1-Score / Support):")
    print(classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0))


def avaliar_split(train_idx, test_idx, retornar_predicoes=False):
    X_tr_raw, X_te_raw = X.iloc[train_idx], X.iloc[test_idx]
    yb_tr, yb_te = y_bin.iloc[train_idx], y_bin.iloc[test_idx]
    ym_tr, ym_te = y_multi.iloc[train_idx], y_multi.iloc[test_idx]

    scaler = StandardScaler()
    X_tr_sc = pd.DataFrame(
        scaler.fit_transform(X_tr_raw), columns=feature_cols, index=X_tr_raw.index
    )
    X_te_sc = pd.DataFrame(
        scaler.transform(X_te_raw), columns=feature_cols, index=X_te_raw.index
    )

    X_tr_sm = sm.add_constant(X_tr_sc, has_constant='add')
    X_te_sm = sm.add_constant(X_te_sc, has_constant='add')

    acc_sm_b = f1_sm_b = acc_sm_m = f1_sm_m = np.nan
    acc_sk_b = f1_sk_b = acc_sk_m = f1_sk_m = np.nan
    pred_sm_b = pred_sm_m = pred_sk_b = pred_sk_m = None

    # statsmodel (Binário e Multinomial) 

    if yb_tr.nunique() > 1 and yb_te.nunique() > 0:
        res_sm_b = _ajustar_logit((yb_tr == 'Alterado').astype(int), X_tr_sm)
        if res_sm_b is not None:
            pred_sm_b = np.where(res_sm_b.predict(X_te_sm) >= 0.5, 'Alterado', 'Saudavel')
            acc_sm_b = accuracy_score(yb_te, pred_sm_b)
            f1_sm_b = f1_score(yb_te, pred_sm_b, average='macro', zero_division=0)

    if ym_tr.nunique() > 1 and ym_te.nunique() > 0:
        cats_tr = [c for c in ordem_ref if c in ym_tr.unique()]
        m_num_tr = {c: i for i, c in enumerate(cats_tr)}
        m_txt_tr = {i: c for i, c in enumerate(cats_tr)}
        res_sm_m = _ajustar_mnlogit(ym_tr.map(m_num_tr), X_tr_sm)
        if res_sm_m is not None:
            probs_sm_m = np.asarray(res_sm_m.predict(X_te_sm))
            pred_sm_m = pd.Series(
                np.argmax(probs_sm_m, axis=1), index=ym_te.index
            ).map(m_txt_tr)
            acc_sm_m = accuracy_score(ym_te, pred_sm_m)
            f1_sm_m = f1_score(ym_te, pred_sm_m, average='macro', zero_division=0)

    # sklearn 
    target_cols = ['Classe_Binaria', 'classe']
    Y_tr = dataset_final.iloc[train_idx][target_cols]
    Y_te = dataset_final.iloc[test_idx][target_cols]

    if Y_tr['Classe_Binaria'].nunique() > 1 and Y_tr['classe'].nunique() > 1:
        clf_sk = MultiOutputClassifier(LogisticRegression(solver='lbfgs', max_iter=1000))
        clf_sk.fit(X_tr_sc, Y_tr)
        Y_pred_sk = pd.DataFrame(
            clf_sk.predict(X_te_sc), columns=target_cols, index=Y_te.index
        )

        pred_sk_b = Y_pred_sk['Classe_Binaria']
        pred_sk_m = Y_pred_sk['classe']

        acc_sk_b = accuracy_score(Y_te['Classe_Binaria'], pred_sk_b)
        f1_sk_b = f1_score(
            Y_te['Classe_Binaria'], pred_sk_b, average='macro', zero_division=0
        )
        acc_sk_m = accuracy_score(Y_te['classe'], pred_sk_m)
        f1_sk_m = f1_score(
            Y_te['classe'], pred_sk_m, average='macro', zero_division=0
        )

    metricas = {
        'Tr/Te': f'{len(train_idx)}/{len(test_idx)}',
        'SM_Bin_Acc': acc_sm_b,
        'SM_Bin_F1': f1_sm_b,
        'SK_Bin_Acc': acc_sk_b,
        'SK_Bin_F1': f1_sk_b,
        'SM_Mul_Acc': acc_sm_m,
        'SM_Mul_F1': f1_sm_m,
        'SK_Mul_Acc': acc_sk_m,
        'SK_Mul_F1': f1_sk_m,
    }

    if retornar_predicoes:
        preds = {
            'yb_te': yb_te,
            'ym_te': ym_te,
            'pred_sk_b': pred_sk_b,
            'pred_sk_m': pred_sk_m,
            'pred_sm_b': pred_sm_b,
            'pred_sm_m': pred_sm_m,
        }
        return metricas, preds

    return metricas


COLS_METRICAS = [
    'SM_Bin_Acc',
    'SM_Bin_F1',
    'SK_Bin_Acc',
    'SK_Bin_F1',
    'SM_Mul_Acc',
    'SM_Mul_F1',
    'SK_Mul_Acc',
    'SK_Mul_F1',
]


# Abordagem 1: split 70-30

print("\n" + "=" * 100)
print(" [ABORDAGEM 1]  70% TREINO / 30% TESTE ")
print("=" * 100)

gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx_ho, test_idx_ho = next(gss.split(X, y_multi, groups=groups))

metricas_70_30, preds_70_30 = avaliar_split(
    train_idx_ho, test_idx_ho, retornar_predicoes=True
)
metricas_70_30['Divisao'] = '70/30'
metricas_70_30['Polig_Te'] = int(groups.iloc[test_idx_ho].nunique())

df_70_30 = pd.DataFrame([metricas_70_30])[['Divisao', 'Polig_Te', 'Tr/Te'] + COLS_METRICAS]
print(df_70_30.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
df_70_30.to_csv(os.path.join(pasta_tabelas, 'tabela_resultado_70_30.csv'), index=False)

# Matrizes de Confusão e Classification Reports (Binário e Multinomial)
labels_bin = sorted(y_bin.unique())
labels_multi = sorted(y_multi.unique())

imprimir_matriz_e_relatorio(
    'SCIKIT-LEARN (PRINCIPAL) - REGRESSÃO LOGÍSTICA BINÁRIA (70/30)',
    preds_70_30['yb_te'],
    preds_70_30['pred_sk_b'],
    labels_bin,
)
imprimir_matriz_e_relatorio(
    'SCIKIT-LEARN (PRINCIPAL) - REGRESSÃO LOGÍSTICA MULTINOMIAL (70/30)',
    preds_70_30['ym_te'],
    preds_70_30['pred_sk_m'],
    labels_multi,
)
imprimir_matriz_e_relatorio(
    'STATSMODELS - LOGIT BINÁRIO (70/30)',
    preds_70_30['yb_te'],
    preds_70_30['pred_sm_b'],
    labels_bin,
)
imprimir_matriz_e_relatorio(
    'STATSMODELS - MNLOGIT MULTINOMIAL (70/30)',
    preds_70_30['ym_te'],
    preds_70_30['pred_sm_m'],
    labels_multi,
)



# ABORDAGEM 2: Validação cruzada, stratified group k-fold

min_poligonos_classe = int(dataset_final.groupby('classe')['nome_area'].nunique().min())
k_folds = min(K_ALVO, min_poligonos_classe)

print("\n" + "=" * 100)
print(
    f" [ABORDAGEM 2] VALIDAÇÃO CRUZADA STRATIFIED GROUP K-FOLD "
    f"(K = {k_folds} FOLDS | ~{round((1 - 1/k_folds)*100)}%/{round((1/k_folds)*100)}%)"
)
print("=" * 100)

if k_folds >= 2:
    sgkf = StratifiedGroupKFold(n_splits=k_folds)
    tabela_kfold = []

    for fold_num, (tr_idx, te_idx) in enumerate(sgkf.split(X, y_multi, groups=groups), start=1):
        areas_teste = sorted(groups.iloc[te_idx].unique())
        met = avaliar_split(tr_idx, te_idx)
        met['Fold'] = f'Fold {fold_num:02d}'
        met['Polig_Te'] = len(areas_teste)
        met['Areas_Teste'] = ', '.join(areas_teste)
        tabela_kfold.append(met)

    df_kfold_csv = pd.DataFrame(tabela_kfold)[
        ['Fold', 'Polig_Te', 'Tr/Te'] + COLS_METRICAS + ['Areas_Teste']
    ]
    df_kfold_print = df_kfold_csv.drop(columns=['Areas_Teste'])

    print("\n--- Desempenho por Fold (lista completa de áreas salva no CSV) ---")
    print(df_kfold_print.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    resumo_kfold = pd.DataFrame({
        'Metrica': COLS_METRICAS,
        'Media': df_kfold_csv[COLS_METRICAS].mean().values,
        'Desvio_Padrao': df_kfold_csv[COLS_METRICAS].std().values,
    })

    print("\n--- Resumo Geral Stratified Group K-Fold (Média ± Desvio Padrão) ---")
    print(resumo_kfold.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    df_kfold_csv.to_csv(os.path.join(pasta_tabelas, 'tabela_kfold_detalhada.csv'), index=False)
    resumo_kfold.to_csv(os.path.join(pasta_tabelas, 'tabela_kfold_resumo.csv'), index=False)
else:
    print("Aviso: Polígonos insuficientes por classe para StratifiedGroupKFold (mínimo: 2).")


# statsmodel diagnosticos

print("\n" + "=" * 100)
print(" [INFERÊNCIA STATSMODELS] DIAGNÓSTICO DE MULTICOLINEARIDADE (VIF) E P-VALORES")
print("=" * 100)

#  VIF dos 6 índices médios 
cols_medios = [f'{idx}_medio' for idx in indices]
X_vif_sc = pd.DataFrame(
    StandardScaler().fit_transform(dataset_final[cols_medios]), columns=cols_medios
)
X_vif_sm = sm.add_constant(X_vif_sc, has_constant='add')
df_vif = pd.DataFrame([
    {
        'Indice': col,
        'VIF': round(float(variance_inflation_factor(X_vif_sm.values, i)), 2),
        'Colinearidade': (
            'Alta (>10)' if variance_inflation_factor(X_vif_sm.values, i) > 10
            else ('Moderada (5-10)' if variance_inflation_factor(X_vif_sm.values, i) > 5 else 'Baixa (<5)')
        ),
    }
    for i, col in enumerate(cols_medios, start=1)
]).sort_values('VIF', ascending=False)

print("\n--- 1. Fator de Inflação de Variância (VIF) dos 6 Índices ---")
print(df_vif.to_string(index=False))
df_vif.to_csv(os.path.join(pasta_tabelas, 'tabela_vif_multicolinearidade.csv'), index=False)

cols_ortogonais = ['NDVI_medio', 'MNDWI_medio', 'NDBI_medio', 'NDVI_std', 'MNDWI_std']
X_ort_sc = pd.DataFrame(
    StandardScaler().fit_transform(dataset_final[cols_ortogonais]),
    columns=cols_ortogonais,
    index=dataset_final.index,
)
X_ort_sm = sm.add_constant(X_ort_sc, has_constant='add')

# Binário (Alterado vs Saudavel)
res_inf_b = _ajustar_logit((y_bin == 'Alterado').astype(int), X_ort_sm)
if res_inf_b is not None:
    print(
        f"\n--- 2. Logit Binário (Alterado vs Saudavel) | "
        f"Pseudo R² = {res_inf_b.prsquared:.4f} | AIC = {res_inf_b.aic:.2f} | "
        f"LLR p = {res_inf_b.llr_pvalue:.2e} ---"
    )
    df_inf_b = pd.DataFrame({
        'Variavel': res_inf_b.params.index,
        'Coef_Beta': res_inf_b.params.values.round(4),
        'Erro_Pad': res_inf_b.bse.values.round(4),
        'z': res_inf_b.tvalues.values.round(2),
        'p_valor': [f'{p:.2e}' for p in res_inf_b.pvalues.values],
        'Odds_Ratio': np.exp(np.clip(res_inf_b.params.values, -20, 20)).round(4),
        'Sig_5pct': ['Sim' if p < 0.05 else 'Nao' for p in res_inf_b.pvalues.values],
    })
    print(df_inf_b.to_string(index=False))
    df_inf_b.to_csv(os.path.join(pasta_tabelas, 'statsmodels_inferencia_binaria.csv'), index=False)

# Multinomial   
mapa_ref = {c: i for i, c in enumerate(ordem_ref)}
res_inf_m = _ajustar_mnlogit(y_multi.map(mapa_ref), X_ort_sm)
if res_inf_m is not None:
    print(
        f"\n--- 3. MNLogit Multinomial (Ref.: {ordem_ref[0]}) | "
        f"Pseudo R² = {res_inf_m.prsquared:.4f} | AIC = {res_inf_m.aic:.2f} | "
        f"LLR p = {res_inf_m.llr_pvalue:.2e} ---"
    )
    linhas_mn = []
    for col_idx, col_key in enumerate(res_inf_m.params.columns):
        alvo = ordem_ref[col_idx + 1]
        for var in res_inf_m.params.index:
            beta = float(res_inf_m.params.loc[var, col_key])
            se = float(res_inf_m.bse.loc[var, col_key])
            z_val = float(res_inf_m.tvalues.loc[var, col_key])
            p_val = float(res_inf_m.pvalues.loc[var, col_key])
            linhas_mn.append({
                'Comparacao': f'{alvo} vs {ordem_ref[0]}',
                'Variavel': var,
                'Coef_Beta': round(beta, 4),
                'Erro_Pad': round(se, 4),
                'z': round(z_val, 2),
                'p_valor': f'{p_val:.2e}',
                'Odds_Ratio': round(float(np.exp(np.clip(beta, -20, 20))), 4),
                'Sig_5pct': 'Sim' if p_val < 0.05 else 'Nao',
            })
    df_inf_m = pd.DataFrame(linhas_mn)
    print(df_inf_m.to_string(index=False))
    df_inf_m.to_csv(
        os.path.join(pasta_tabelas, 'statsmodels_inferencia_multinomial.csv'), index=False
    )

print(f"\n Todas as tabelas CSV foram salvas em '{pasta_tabelas}/'.")