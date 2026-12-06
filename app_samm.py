from datetime import datetime
import os
import xml.etree.ElementTree as ET
from branca.element import MacroElement
import ee
import folium
from folium.plugins import Draw
from jinja2 import Template
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title='SAMM — Monitoramento de Manguezais', layout='wide')

PASTA_KML = 'Ground_Truth_Barra.kml'
PASTA_JSON = 'json_limpo'
INDICES = ['NDVI', 'MNDWI', 'NDBI', 'BSI', 'SAVI', 'NDRE']
FEATURE_COLS = [f'{idx}_{stat}' for idx in INDICES for stat in ('medio', 'std')]


@st.cache_resource
def inicializar_gee():
    ee.Initialize(project='samm-509820')
    return True


@st.cache_resource
def carregar_e_treinar_modelo():
    """Lê as classes reais do KML e treina a Regressão Logística com os JSONs locais."""
    tree = ET.parse(PASTA_KML)
    root = tree.getroot()
    classes_areas = {}

    for folder in root.findall('.//{*}Folder'):
        nome_pasta_elem = folder.find('{*}name')
        if nome_pasta_elem is None:
            continue
        classe_nome = nome_pasta_elem.text.strip()
        if classe_nome == 'Ground_Truth_Barra':
            classe_nome = 'Construcao_Civil'

        for placemark in folder.findall('./{*}Placemark'):
            name_elem = placemark.find('{*}name')
            if name_elem is not None:
                classes_areas[name_elem.text.strip()] = classe_nome

    dfs = []
    for nome_area, classe in classes_areas.items():
        chave = nome_area.lower().replace(' ', '_')
        caminho_json = os.path.join(PASTA_JSON, f'ndvi_limpo_{chave}.json')
        if not os.path.exists(caminho_json):
            continue

        df = pd.read_json(caminho_json)
        if df.empty or not all(c in df.columns for c in INDICES):
            continue

        df['data'] = pd.to_datetime(df['data'])
        df = df.dropna(subset=INDICES).sort_values('data')
        df['semestre'] = (
            df['data'].dt.year.astype(str)
            + '/S'
            + np.where(df['data'].dt.month <= 6, 1, 2).astype(str)
        )

        agg_dict = {
            f'{idx}_{stat}': (idx, func)
            for idx in INDICES
            for stat, func in (('medio', 'mean'), ('std', 'std'))
        }
        df_sem = df.groupby('semestre', as_index=False).agg(**agg_dict).fillna(0)
        df_sem['classe'] = classe
        dfs.append(df_sem)

    dataset = pd.concat(dfs, ignore_index=True)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver='lbfgs', max_iter=1000),
    )
    clf.fit(dataset[FEATURE_COLS], dataset['classe'])
    return clf


def extrair_serie_gee(geojson_geometry):
    """Consulta o Sentinel-2 no GEE (2016 até hoje) para o polígono desenhado."""
    aoi_ee = ee.Geometry(geojson_geometry)
    data_fim = datetime.today().strftime('%Y-%m-%d')

    colecao = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(aoi_ee)
        .filterDate('2016-01-01', data_fim)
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
            {'B8': img.select('B8'), 'B4': img.select('B4')},
        ).rename('SAVI')
        ndre = img.normalizedDifference(['B8', 'B5']).rename('NDRE')

        stack = ee.Image.cat([ndvi, mndwi, ndbi, bsi, savi, ndre])
        stats = stack.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=aoi_ee, scale=10, maxPixels=1e9
        )
        return ee.Feature(
            None,
            {
                'data': img.date().format('YYYY-MM-dd'),
                'NDVI': stats.get('NDVI'),
                'MNDWI': stats.get('MNDWI'),
                'NDBI': stats.get('NDBI'),
                'BSI': stats.get('BSI'),
                'SAVI': stats.get('SAVI'),
                'NDRE': stats.get('NDRE'),
            },
        )

    dados = (
        colecao.map(calcular_indices)
        .reduceColumns(reducer=ee.Reducer.toList(7), selectors=['data'] + INDICES)
        .getInfo()['list']
    )

    df = pd.DataFrame(dados, columns=['data'] + INDICES).dropna()
    if df.empty:
        return pd.DataFrame()

    df['data'] = pd.to_datetime(df['data'])
    df = df.sort_values('data')
    df['semestre'] = (
        df['data'].dt.year.astype(str)
        + '/S'
        + np.where(df['data'].dt.month <= 6, 1, 2).astype(str)
    )

    agg_dict = {
        f'{idx}_{stat}': (idx, func)
        for idx in INDICES
        for stat, func in (('medio', 'mean'), ('std', 'std'))
    }
    agg_dict['data_inicio'] = ('data', 'min')

    df_sem = (
        df.groupby('semestre', as_index=False)
        .agg(**agg_dict)
        .sort_values('data_inicio')
        .fillna(0)
        .reset_index(drop=True)
    )
    return df_sem


def diagnosticar_historico(df_sem, clf):
    """Classifica todos os semestres e detecta se houve desmatamento de mangue."""
    preds = clf.predict(df_sem[FEATURE_COLS])
    probs = clf.predict_proba(df_sem[FEATURE_COLS])

    df_sem['predicao'] = preds
    df_sem['confianca'] = np.max(probs, axis=1) * 100

    # Baseline inicial (primeiros 2 semestres válidos) vs. estado atual (último semestre)
    base_inicial = df_sem.head(min(3, len(df_sem)))
    classe_inicial = base_inicial['predicao'].mode()[0]
    ndvi_inicial = base_inicial['NDVI_medio'].mean()

    linha_atual = df_sem.iloc[-1]
    classe_atual = linha_atual['predicao']
    ndvi_atual = linha_atual['NDVI_medio']
    confianca_atual = linha_atual['confianca']
    delta_ndvi = ndvi_atual - ndvi_inicial

    era_mangue = (classe_inicial == 'Mangue_Saudavel') or (
        'Mangue_Saudavel' in base_inicial['predicao'].values and ndvi_inicial > 0.55
    )

    # Identifica o primeiro semestre em que deixou de ser mangue (se aplicável)
    semestre_mudanca = None
    if era_mangue and classe_atual != 'Mangue_Saudavel':
        pos_mangue = df_sem[df_sem['predicao'] != 'Mangue_Saudavel']
        if not pos_mangue.empty:
            semestre_mudanca = pos_mangue.iloc[0]['semestre']

    nomes_classes = {
        'Mangue_Saudavel': 'Mangue Saudável',
        'Carcinicultura_ativa': 'Carcinicultura',
        'Construcao_Civil': 'Construção Civil',
        'Aterramento': 'Aterramento',
    }
    causa_desmatamento = nomes_classes.get(classe_atual, classe_atual)
    desmatada = era_mangue and classe_atual != 'Mangue_Saudavel'

    if era_mangue and classe_atual == 'Mangue_Saudavel':
        tipo_alerta = 'success'
        titulo = 'ÁREA NÃO DESMATADA (MANGUE PRESERVADO)'
        detalhe = 'A área mantém assinatura espectral consistente de manguezal preservado desde o início da série histórica, sem indícios de desmatamento.'
    elif desmatada:
        tipo_alerta = 'error'
        titulo = f'DESMATAMENTO DETECTADO — Convertido para {causa_desmatamento}'
        detalhe = (
            f'A área apresentava perfil de Mangue Saudável (NDVI inicial: {ndvi_inicial:.2f}) '
            f'e foi desmatada a partir de **{semestre_mudanca}**, apresentando hoje perfil de **{causa_desmatamento}** '
            f'(variação de {delta_ndvi:+.2f} no NDVI).'
        )
    else:
        tipo_alerta = 'info'
        titulo = 'SEM DESMATAMENTO DETECTADO NO PERÍODO'
        detalhe = 'A área já não apresentava perfil de manguezal no início da série histórica, portanto não há evidência de desmatamento recente no período analisado.'

    return {
        'df_sem': df_sem,
        'tipo_alerta': tipo_alerta,
        'titulo': titulo,
        'detalhe': detalhe,
        'desmatada': desmatada,
        'era_mangue': era_mangue,
        'causa_desmatamento': causa_desmatamento if desmatada else None,
        'classe_inicial': classe_inicial,
        'classe_atual': classe_atual,
        'confianca_atual': confianca_atual,
        'ndvi_inicial': ndvi_inicial,
        'ndvi_atual': ndvi_atual,
        'delta_ndvi': delta_ndvi,
    }


class BarraPesquisaAutocomplete(MacroElement):
    """Controle Leaflet injetado via script MacroElement (compatível com streamlit_folium)."""

    _template = Template(r"""
        {% macro script(this, kwargs) %}
        (function() {
            var map = {{ this._parent.get_name() }};
            {% raw %}
            if (!map || typeof L === 'undefined') return;

            if (!document.getElementById('samm-search-style')) {
                var style = document.createElement('style');
                style.id = 'samm-search-style';
                style.textContent = `
                  .samm-search-wrapper {
                    position: absolute;
                    top: 12px;
                    left: 50%;
                    transform: translateX(-50%);
                    width: min(400px, calc(100% - 130px));
                    z-index: 1000;
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                  }
                  .samm-search-box {
                    display: flex;
                    align-items: center;
                    gap: 8px;
                    background: rgba(255, 255, 255, 0.97);
                    backdrop-filter: blur(8px);
                    border: 1.5px solid rgba(15, 23, 42, 0.14);
                    border-radius: 12px;
                    padding: 8px 12px;
                    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.18);
                    transition: border-color 0.18s ease, box-shadow 0.18s ease;
                  }
                  .samm-search-box:focus-within {
                    border-color: #2ca02c;
                    box-shadow: 0 6px 20px rgba(44, 160, 44, 0.24);
                  }
                  .samm-search-icon {
                    color: #64748b;
                    display: flex;
                    align-items: center;
                    flex-shrink: 0;
                  }
                  .samm-search-input {
                    border: none;
                    outline: none;
                    background: transparent;
                    width: 100%;
                    font-size: 13.5px;
                    color: #0f172a;
                  }
                  .samm-search-input::placeholder {
                    color: #94a3b8;
                  }
                  .samm-search-spinner {
                    width: 15px;
                    height: 15px;
                    border: 2px solid #e2e8f0;
                    border-top-color: #2ca02c;
                    border-radius: 50%;
                    animation: samm-spin 0.7s linear infinite;
                    display: none;
                    flex-shrink: 0;
                  }
                  @keyframes samm-spin {
                    to { transform: rotate(360deg); }
                  }
                  .samm-search-clear {
                    border: none;
                    background: #f1f5f9;
                    color: #475569;
                    width: 22px;
                    height: 22px;
                    border-radius: 50%;
                    cursor: pointer;
                    font-size: 14px;
                    line-height: 1;
                    display: none;
                    align-items: center;
                    justify-content: center;
                    flex-shrink: 0;
                    transition: background 0.15s ease, color 0.15s ease;
                  }
                  .samm-search-clear:hover {
                    background: #e2e8f0;
                    color: #0f172a;
                  }
                  .samm-search-results {
                    margin-top: 6px;
                    background: rgba(255, 255, 255, 0.98);
                    backdrop-filter: blur(8px);
                    border: 1px solid rgba(15, 23, 42, 0.12);
                    border-radius: 12px;
                    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18);
                    max-height: 260px;
                    overflow-y: auto;
                    display: none;
                  }
                  .samm-search-item {
                    display: flex;
                    align-items: flex-start;
                    gap: 10px;
                    padding: 9px 12px;
                    cursor: pointer;
                    border-bottom: 1px solid #f1f5f9;
                    transition: background 0.12s ease;
                  }
                  .samm-search-item:last-child {
                    border-bottom: none;
                  }
                  .samm-search-item:hover,
                  .samm-search-item.active {
                    background: #f0fdf4;
                  }
                  .samm-item-pin {
                    color: #2ca02c;
                    margin-top: 2px;
                    flex-shrink: 0;
                  }
                  .samm-item-text {
                    min-width: 0;
                  }
                  .samm-item-title {
                    font-size: 13px;
                    font-weight: 600;
                    color: #0f172a;
                    white-space: nowrap;
                    overflow: hidden;
                    text-overflow: ellipsis;
                  }
                  .samm-item-sub {
                    font-size: 11.5px;
                    color: #64748b;
                    white-space: nowrap;
                    overflow: hidden;
                    text-overflow: ellipsis;
                    margin-top: 1px;
                  }
                  .samm-search-empty {
                    padding: 10px 14px;
                    font-size: 12.5px;
                    color: #64748b;
                    text-align: center;
                  }
                `;
                document.head.appendChild(style);
            }

            var existing = map.getContainer().querySelector('#samm-search-wrapper');
            if (existing) existing.remove();

            var wrapper = document.createElement('div');
            wrapper.id = 'samm-search-wrapper';
            wrapper.className = 'samm-search-wrapper';
            wrapper.innerHTML = `
              <div class="samm-search-box">
                <span class="samm-search-icon">
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="11" cy="11" r="8"></circle>
                    <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
                  </svg>
                </span>
                <input
                  id="samm-search-input"
                  class="samm-search-input"
                  type="text"
                  autocomplete="off"
                  placeholder="Buscar cidade, bairro, rio ou lat, lon..."
                />
                <span id="samm-search-spinner" class="samm-search-spinner"></span>
                <button id="samm-search-clear" class="samm-search-clear" type="button" title="Limpar busca">&times;</button>
              </div>
              <div id="samm-search-results" class="samm-search-results"></div>
            `;

            map.getContainer().appendChild(wrapper);
            L.DomEvent.disableClickPropagation(wrapper);
            L.DomEvent.disableScrollPropagation(wrapper);

            var input = wrapper.querySelector('#samm-search-input');
            var resultsEl = wrapper.querySelector('#samm-search-results');
            var spinner = wrapper.querySelector('#samm-search-spinner');
            var clearBtn = wrapper.querySelector('#samm-search-clear');

            var debounceTimer = null;
            var abortCtrl = null;
            var currentItems = [];
            var activeIdx = -1;
            var searchMarker = null;

            function setLoading(loading) {
                spinner.style.display = loading ? 'inline-block' : 'none';
            }

            function hideResults() {
                resultsEl.style.display = 'none';
                activeIdx = -1;
            }

            function selectLocation(item) {
                input.value = item.title;
                clearBtn.style.display = 'flex';
                hideResults();

                if (searchMarker) {
                    map.removeLayer(searchMarker);
                }

                if (item.bounds) {
                    map.fitBounds(item.bounds, { maxZoom: 15, padding: [30, 30] });
                } else {
                    map.flyTo([item.lat, item.lon], item.zoom || 14, { duration: 0.9 });
                }

                var popupEl = document.createElement('div');
                var titleEl = document.createElement('b');
                titleEl.textContent = item.title;
                popupEl.appendChild(titleEl);
                if (item.subtitle) {
                    popupEl.appendChild(document.createElement('br'));
                    var subEl = document.createElement('span');
                    subEl.style.color = '#64748b';
                    subEl.style.fontSize = '11px';
                    subEl.textContent = item.subtitle;
                    popupEl.appendChild(subEl);
                }

                searchMarker = L.marker([item.lat, item.lon])
                    .addTo(map)
                    .bindPopup(popupEl)
                    .openPopup();
            }

            function highlightItem(idx) {
                var rows = resultsEl.querySelectorAll('.samm-search-item');
                rows.forEach(function(el, i) { el.classList.toggle('active', i === idx); });
                activeIdx = idx;
            }

            function renderResults(items) {
                currentItems = items;
                activeIdx = -1;
                resultsEl.innerHTML = '';

                if (!items.length) {
                    resultsEl.innerHTML = '<div class="samm-search-empty">Nenhum local encontrado.</div>';
                    resultsEl.style.display = 'block';
                    return;
                }

                items.forEach(function(item, idx) {
                    var row = document.createElement('div');
                    row.className = 'samm-search-item';
                    row.innerHTML = `
                      <span class="samm-item-pin">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                          <path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"></path>
                          <circle cx="12" cy="10" r="3"></circle>
                        </svg>
                      </span>
                      <div class="samm-item-text">
                        <div class="samm-item-title"></div>
                        <div class="samm-item-sub"></div>
                      </div>
                    `;
                    row.querySelector('.samm-item-title').textContent = item.title;
                    row.querySelector('.samm-item-sub').textContent = item.subtitle;
                    row.addEventListener('mouseenter', function() { highlightItem(idx); });
                    row.addEventListener('click', function() { selectLocation(item); });
                    resultsEl.appendChild(row);
                });

                resultsEl.style.display = 'block';
            }

            function parseCoords(text) {
                var m = text.trim().match(/^(-?\d{1,2}(?:\.\d+)?)\s*[,;\s]\s*(-?\d{1,3}(?:\.\d+)?)$/);
                if (!m) return null;
                var lat = parseFloat(m[1]);
                var lon = parseFloat(m[2]);
                if (lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180) {
                    return {
                        title: lat.toFixed(5) + ', ' + lon.toFixed(5),
                        subtitle: 'Ir para coordenadas exatas',
                        lat: lat,
                        lon: lon,
                        zoom: 15
                    };
                }
                return null;
            }

            async function fetchSuggestions(query) {
                var coordItem = parseCoords(query);
                if (coordItem) {
                    setLoading(false);
                    renderResults([coordItem]);
                    return;
                }

                if (abortCtrl) abortCtrl.abort();
                abortCtrl = new AbortController();
                setLoading(true);

                try {
                    var photonUrl = 'https://photon.komoot.io/api/?q=' + encodeURIComponent(query) + '&limit=6&lat=-10.9472&lon=-37.0731';
                    var resp = await fetch(photonUrl, { signal: abortCtrl.signal });
                    if (!resp.ok) throw new Error('Photon error');
                    var data = await resp.json();

                    var seen = new Set();
                    var items = [];
                    (data.features || []).forEach(function(feat) {
                        var p = feat.properties || {};
                        var coords = feat.geometry.coordinates;
                        var lon = coords[0], lat = coords[1];
                        var title = p.name || p.street || p.city || p.state || query;
                        var parts = [p.district, p.city, p.state, p.country].filter(
                            function(v, i, arr) { return v && v !== title && arr.indexOf(v) === i; }
                        );
                        var subtitle = parts.join(', ');
                        var key = title + '|' + subtitle;
                        if (seen.has(key)) return;
                        seen.add(key);

                        var bounds = null;
                        if (Array.isArray(p.extent) && p.extent.length === 4) {
                            bounds = [[p.extent[3], p.extent[0]], [p.extent[1], p.extent[2]]];
                        }
                        items.push({ title: title, subtitle: subtitle, lat: lat, lon: lon, bounds: bounds });
                    });

                    if (items.length > 0) {
                        renderResults(items);
                        return;
                    }

                    var nomUrl = 'https://nominatim.openstreetmap.org/search?format=json&limit=6&countrycodes=br&q=' + encodeURIComponent(query);
                    var nomResp = await fetch(nomUrl, { signal: abortCtrl.signal });
                    var nomData = await nomResp.json();
                    var nomItems = (nomData || []).map(function(r) {
                        var pieces = (r.display_name || '').split(',').map(function(s) { return s.trim(); });
                        var bb = r.boundingbox;
                        var bounds = bb ? [[parseFloat(bb[0]), parseFloat(bb[2])], [parseFloat(bb[1]), parseFloat(bb[3])]] : null;
                        return {
                            title: pieces[0] || r.display_name,
                            subtitle: pieces.slice(1, 4).join(', '),
                            lat: parseFloat(r.lat),
                            lon: parseFloat(r.lon),
                            bounds: bounds
                        };
                    });
                    renderResults(nomItems);
                } catch (err) {
                    if (err.name !== 'AbortError') {
                        resultsEl.innerHTML = '<div class="samm-search-empty">Erro ao buscar sugestões.</div>';
                        resultsEl.style.display = 'block';
                    }
                } finally {
                    setLoading(false);
                }
            }

            input.addEventListener('input', function() {
                var q = input.value.trim();
                clearBtn.style.display = q ? 'flex' : 'none';
                clearTimeout(debounceTimer);

                if (q.length < 2) {
                    if (abortCtrl) abortCtrl.abort();
                    setLoading(false);
                    hideResults();
                    return;
                }

                debounceTimer = setTimeout(function() { fetchSuggestions(q); }, 260);
            });

            input.addEventListener('keydown', function(e) {
                if (e.key === 'ArrowDown') {
                    if (!currentItems.length) return;
                    e.preventDefault();
                    highlightItem((activeIdx + 1) % currentItems.length);
                } else if (e.key === 'ArrowUp') {
                    if (!currentItems.length) return;
                    e.preventDefault();
                    highlightItem((activeIdx - 1 + currentItems.length) % currentItems.length);
                } else if (e.key === 'Enter') {
                    e.preventDefault();
                    if (currentItems.length) {
                        selectLocation(currentItems[activeIdx >= 0 ? activeIdx : 0]);
                    } else if (input.value.trim().length >= 2) {
                        fetchSuggestions(input.value.trim());
                    }
                } else if (e.key === 'Escape') {
                    hideResults();
                    input.blur();
                }
            });

            clearBtn.addEventListener('click', function() {
                input.value = '';
                clearBtn.style.display = 'none';
                if (searchMarker) {
                    map.removeLayer(searchMarker);
                    searchMarker = null;
                }
                hideResults();
                input.focus();
            });

            document.addEventListener('click', function(e) {
                if (!wrapper.contains(e.target)) hideResults();
            });
            {% endraw %}
        })();
        {% endmacro %}
    """)


def adicionar_barra_pesquisa(mapa):
    """Adiciona barra de pesquisa estilizada com sugestões em tempo real (autocomplete) no mapa."""
    mapa.add_child(BarraPesquisaAutocomplete())


class ExclusaoRapidaDesenho(MacroElement):
    """Permite excluir a área desenhada em clique único na lixeira, sem precisar clicar em Save."""

    _template = Template(r"""
        {% macro script(this, kwargs) %}
        (function() {
            var map = {{ this._parent.get_name() }};
            var drawCtrl = {{ this.draw_ctrl.get_name() }};
            {% raw %}
            if (!map || typeof L === 'undefined') return;

            function anexarBotaoExcluir() {
                var container = map.getContainer();
                var editBtn = container.querySelector('.leaflet-draw-edit-edit');
                var editBar = editBtn ? editBtn.parentElement : null;
                if (!editBar) {
                    setTimeout(anexarBotaoExcluir, 100);
                    return;
                }
                if (editBar.querySelector('.samm-draw-clear-btn')) return;

                var fg = (
                    drawCtrl && drawCtrl.options && drawCtrl.options.edit && drawCtrl.options.edit.featureGroup
                ) || window.drawnItems;

                var removeBtn = document.createElement('a');
                removeBtn.className = 'leaflet-draw-edit-remove samm-draw-clear-btn leaflet-disabled';
                removeBtn.href = '#';
                removeBtn.title = 'Excluir área desenhada';
                removeBtn.setAttribute('role', 'button');
                removeBtn.setAttribute('aria-label', 'Excluir área desenhada');
                editBar.appendChild(removeBtn);

                function atualizarEstado() {
                    var temCamadas = fg && fg.getLayers().length > 0;
                    removeBtn.classList.toggle('leaflet-disabled', !temCamadas);
                }

                L.DomEvent.on(removeBtn, 'click', function(e) {
                    L.DomEvent.stop(e);
                    if (!fg || fg.getLayers().length === 0) return;

                    if (
                        drawCtrl
                        && drawCtrl._toolbars
                        && drawCtrl._toolbars.edit
                        && typeof drawCtrl._toolbars.edit.disable === 'function'
                    ) {
                        drawCtrl._toolbars.edit.disable();
                    }

                    var removidos = new L.FeatureGroup();
                    fg.eachLayer(function(layer) {
                        removidos.addLayer(layer);
                    });
                    fg.clearLayers();
                    map.fire('draw:deleted', { layers: removidos });
                    atualizarEstado();
                });

                map.on('draw:created draw:deleted draw:edited', function() {
                    setTimeout(atualizarEstado, 0);
                });
                atualizarEstado();
            }

            anexarBotaoExcluir();
            {% endraw %}
        })();
        {% endmacro %}
    """)

    def __init__(self, draw_ctrl):
        super().__init__()
        self.draw_ctrl = draw_ctrl


# --- INTERFACE ---
st.title('SAMM — Análise Interativa de Manguezais (Sergipe)')
st.caption('Use a **barra de pesquisa** no topo do mapa para localizar qualquer região com sugestões em tempo real, desenhe um **Polígono (⬠)** ou **Retângulo (▭)** na barra esquerda e clique em **Analisar Área Selecionada**.')

inicializar_gee()
clf = carregar_e_treinar_modelo()

col_mapa, col_res = st.columns([1.3, 1])

with col_mapa:
    # Centralizado inicialmente entre Barra dos Coqueiros e Estância
    mapa = folium.Map(location=[-11.05, -37.18], zoom_start=10, tiles=None)
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri WorldImagery',
        name='Satélite Alta Resolução (Esri)',
    ).add_to(mapa)
    folium.TileLayer(tiles='OpenStreetMap', name='Mapa de Ruas').add_to(mapa)

    draw_ctrl = Draw(
        export=False,
        draw_options={
            'polyline': False,
            'circle': False,
            'marker': False,
            'circlemarker': False,
            'polygon': True,
            'rectangle': True,
        },
        edit_options={'edit': True, 'remove': False},
    )
    draw_ctrl.add_to(mapa)
    mapa.add_child(ExclusaoRapidaDesenho(draw_ctrl))

    adicionar_barra_pesquisa(mapa)

    folium.LayerControl(collapsed=True).add_to(mapa)

    # returned_objects evita recarregar a página ao apenas arrastar/dar zoom
    saida_mapa = st_folium(
        mapa,
        width='100%',
        height=540,
        returned_objects=['all_drawings'],
    )

with col_res:
    all_drawings = saida_mapa.get('all_drawings') if saida_mapa else None
    desenho = all_drawings[-1] if all_drawings else None

    if not desenho:
        st.info('Desenhe um retângulo ou polígono sobre qualquer ponto do mapa (Barra dos Coqueiros, Estância, etc.) para habilitar a análise.')
    else:
        st.success('Área selecionada no mapa! Clique abaixo para consultar o Sentinel-2 (2016–2026).')
        st.caption('Para remover a área selecionada, clique no ícone de lixeira na barra esquerda do mapa.')
        if st.button('Analisar Área Selecionada', type='primary', use_container_width=True):
            with st.spinner('Consultando imagens Sentinel-2 no Google Earth Engine e rodando IA...'):
                df_sem = extrair_serie_gee(desenho['geometry'])

            if df_sem.empty:
                st.warning('Nenhuma imagem Sentinel-2 limpa encontrada para essa área. Tente desenhar um polígono um pouco maior.')
            else:
                res = diagnosticar_historico(df_sem, clf)

                # Exibe o banner de veredito
                getattr(st, res['tipo_alerta'])(f"**{res['titulo']}**\n\n{res['detalhe']}")

                m1, m2, m3 = st.columns(3)
                m1.metric('Diagnóstico', 'Desmatada' if res['desmatada'] else 'Não desmatada')
                if res['desmatada']:
                    m2.metric('Tipo de Alteração', res['causa_desmatamento'], f"{res['confianca_atual']:.1f}% conf.")
                else:
                    situacao = 'Mangue Preservado' if res['era_mangue'] else 'Sem mangue no início'
                    m2.metric('Situação', situacao, f"{res['confianca_atual']:.1f}% conf.")
                m3.metric('Variação NDVI', f"{res['ndvi_atual']:.2f}", f"{res['delta_ndvi']:+.2f}")

                # Gráfico da trajetória temporal dos índices
                fig, ax = plt.subplots(figsize=(6.5, 3.2))
                ax.plot(df_sem['semestre'], df_sem['NDVI_medio'], marker='o', color='#2ca02c', linewidth=2, label='NDVI (Vegetação)')
                ax.plot(df_sem['semestre'], df_sem['MNDWI_medio'], marker='s', color='#1f77b4', linestyle='--', label='MNDWI (Água/Viveiro)')
                ax.plot(df_sem['semestre'], df_sem['NDBI_medio'], marker='^', color='#ff7f0e', linestyle=':', label='NDBI (Urbano/Solo)')
                ax.axhline(0.55, color='gray', linestyle='-.', alpha=0.5, label='Limiar Mangue')
                ax.set_title('Trajetória Espectral Semestral (2016–2026)', fontsize=10, fontweight='bold')
                ax.set_ylim(-0.6, 1.0)
                ax.tick_params(axis='x', rotation=45, labelsize=8)
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8, loc='lower left')
                plt.tight_layout()
                st.pyplot(fig)

                with st.expander('Ver histórico de classificação semestre a semestre'):
                    st.dataframe(
                        df_sem[['semestre', 'predicao', 'confianca', 'NDVI_medio', 'MNDWI_medio', 'NDBI_medio']],
                        use_container_width=True,
                    )