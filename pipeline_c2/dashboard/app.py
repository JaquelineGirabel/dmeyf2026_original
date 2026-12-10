"""Reporte de seguimiento del pipeline (Streamlit). Lee store/; no calcula modelos ni toca datos. Lo único que hace
es lanzar `main.py run <archivo>` cuando se pide procesar un mes desde la pestaña Ejecución.

Se abre con `python main.py dashboard` (o solo, al correr `main.py run` o `main.py train`). Se actualiza solo:
la pestaña Ejecución cada 2 segundos, el resto cada 10, así el resultado de un mes aparece al terminar la corrida.

Qué se sabe en el día (sin clase): cuántos clientes se contactan, alertas de datos, drift, coincidencia entre
estrategias. Qué se sabe dos meses después (con clase): ganancia y AUC reales, curva de ganancia.
"""
import hashlib
import html
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import add_months, load_settings  # noqa: E402
from ingestion import input_csvs, month_from_name  # noqa: E402
from storage.db import process_alive  # noqa: E402

SETTINGS = load_settings()
STORE = SETTINGS.store_path
DB = STORE / 'pipeline.sqlite'

# ---------- paleta (validada: scripts de dataviz, modo claro) ----------
NAVY, NAVY_DARK = '#1f3a5f', '#14213d'
INK, INK_2, MUTED = '#1b2430', '#4a5466', '#6b7587'
GRID, AXIS, BORDER = '#eef0f3', '#cfd4db', '#e1e4e9'
GOLD = '#e0b04a'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#5b3fa8', '#8c564b']   # una por estrategia, en el orden de config
STATUS = {'grave': '#b42318', 'aviso': '#a15c07', 'info': NAVY}
STEP_STATUS = {'ok': ('#1e6b52', 'Done'), 'reutilizado': ('#4d6886', 'Reused'), 'en_curso': ('#2a78d6', 'Running'),
               'pendiente': ('#9aa3b2', 'Pending'), 'detenido': ('#b42318', 'Blocked'), 'error': ('#b42318', 'Error'),
               'detenida': ('#b42318', 'Blocked')}

st.set_page_config(page_title='Pipeline de churn', page_icon='📉', layout='wide')
FULL = {'width': 'stretch'}

st.markdown(f"""
<style>
  .block-container {{padding-top: 1.2rem; max-width: 1280px;}}
  header[data-testid="stHeader"] {{background: transparent;}}
  .top {{background: {NAVY_DARK}; color: #fff; border-radius: 8px; padding: 22px 30px 18px; margin-bottom: 16px;}}
  .kicker {{font-size: 11.5px; letter-spacing: .16em; text-transform: uppercase; font-weight: 650; color: #8fa0bd;}}
  .top h1 {{color: #fff; font-size: 28px; font-weight: 700; margin: 6px 0 4px; padding: 0;}}
  .top .sub {{color: #c9d2e0; font-size: 14.5px; margin: 0; line-height: 1.55;}}
  .top .sub b {{color: #fff;}}
  .stTabs [data-baseweb="tab-highlight"] {{background-color: {GOLD}; height: 3px;}}
  .sec {{font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: {MUTED}; font-weight: 700;
        margin: 22px 0 8px; padding-bottom: 6px; border-bottom: 1px solid {BORDER};}}
  .txt {{color: {INK_2}; font-size: 14.5px; margin: -2px 0 10px; max-width: 980px; line-height: 1.55;}}
  div[data-testid="stPlotlyChart"] {{background: #fff; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 8px;}}
  .kpis {{display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: 12px; margin: 4px 0 8px;}}
  @media (max-width: 800px) {{ .kpis {{grid-template-columns: 1fr 1fr;}} }}
  .kpi {{background: #fff; border: 1px solid {BORDER}; border-top: 3px solid var(--c); border-radius: 6px; padding: 12px 16px;}}
  .kpi .l {{font-size: 11.5px; text-transform: uppercase; letter-spacing: .06em; color: {MUTED}; font-weight: 700;}}
  .kpi .v {{font-size: 26px; font-weight: 700; color: {NAVY_DARK}; margin: 4px 0 2px; font-variant-numeric: tabular-nums;}}
  .kpi .s {{font-size: 13px; color: {INK_2}; line-height: 1.45;}}
  .pill {{display: inline-block; font-size: 11.5px; font-weight: 700; color: #fff; border-radius: 10px; padding: 2px 9px;}}
  .alert {{display: grid; grid-template-columns: 90px 170px 1fr; gap: 12px; padding: 9px 14px; background: #fff;
          border: 1px solid {BORDER}; border-left: 4px solid var(--c); border-radius: 4px; margin-bottom: 6px;}}
  .alert .lv {{font-weight: 700; font-size: 13px; color: var(--c);}}
  .alert .ck {{font-size: 12px; color: {MUTED}; font-weight: 700; text-transform: uppercase; letter-spacing: .04em;}}
  .alert .w {{color: {INK}; font-size: 13.5px; line-height: 1.5; word-break: break-word;}}
  .card {{background: #fff; border: 1px solid {BORDER}; border-radius: 6px; padding: 16px 20px; margin: 0 0 12px;}}
  .card p, .card li {{font-size: 14.3px; color: #2a3343; line-height: 1.55;}}
  .card h3 {{font-size: 16.5px; margin: 0 0 6px; color: {NAVY_DARK}; padding: 0;}}
  .legend {{display: flex; gap: 18px; flex-wrap: wrap; font-size: 13px; color: {INK_2}; margin: 2px 0 8px;}}
  .chips {{display: flex; flex-wrap: wrap; gap: 8px; margin: 2px 0 6px;}}
  .chip {{background: #fff; border: 1px solid {BORDER}; border-left: 4px solid var(--c); border-radius: 4px;
          padding: 4px 10px; font-size: 13.5px; color: {INK};}}
  .chip b {{color: var(--c);}}
  .tbl {{width: 100%; background: #fff; border: 1px solid {BORDER}; border-collapse: collapse; font-size: 13.5px;
         margin-bottom: 10px;}}
  .tbl th {{text-align: left; color: {MUTED}; font-size: 11.5px; text-transform: uppercase; padding: 8px 10px;
            border-bottom: 1px solid {BORDER};}}
  .tbl td {{padding: 8px 10px; border-bottom: 1px solid {GRID}; vertical-align: top; line-height: 1.45;}}
  .purpose {{background: #fff; border-left: 4px solid {GOLD}; border-radius: 4px; padding: 9px 14px; margin: 4px 0 14px;
              font-size: 15px; color: {INK}; font-weight: 550;}}
  .scroll {{overflow-x: auto; max-width: 100%;}}
  .res {{font-size: 13px;}}
  .res th {{white-space: normal; vertical-align: bottom; line-height: 1.3; font-size: 11px;}}
  .res th.grp {{text-align: center; background: #f4f6f9; color: {INK_2}; border-left: 1px solid {BORDER};}}
  .res th.grp span {{font-weight: 500; text-transform: none; letter-spacing: 0; color: {MUTED};}}
  .res td {{white-space: nowrap;}}
  .sw {{display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 6px; vertical-align: -1px;}}
</style>
""", unsafe_allow_html=True)


# ---------- datos ----------
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    if not DB.exists():
        return pd.DataFrame()
    con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True, timeout=10)
    try:
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


def _registry() -> dict:
    try:
        from strategies import all_strategies
        return all_strategies()
    except Exception:
        return {}


REG = _registry()
PREFIX = {n.split('_')[0]: n for n in REG}       # prefijo de los pasos offline -> estrategia ('base' -> 'base')
LEGACY = {'S1': 'base', 'S2': 'fallback', 'S6': 'completa'}   # nombres anteriores, en mensajes viejos


def strategies_info() -> dict:
    out = {}
    for i, name in enumerate(SETTINGS.strategies):
        cls = REG.get(name)
        out[name] = {'title': getattr(cls, 'title', name), 'description': getattr(cls, 'description', ''),
                     'bullets': list(getattr(cls, 'bullets', ()) or ()),
                     'retrains': getattr(cls, 'retrains', True), 'n_seeds': getattr(cls, 'n_seeds', 3),
                     'max_seeds': getattr(cls, 'max_seeds', 20),
                     'color': SERIES[i % len(SERIES)], 'champion': name == SETTINGS.champion}
    return out


STRATS = strategies_info()


def catalog(name: str) -> dict:
    p = (STORE / 'catalogo_prueba' / f'{name}.json') if SETTINGS.quick_test else ROOT / 'strategies' / name / 'params.json'
    return json.loads(p.read_text()) if p.exists() else {}


# ---------- formato ----------
def num(x, d=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '—'
    return f'{x:,.{d}f}'.replace(',', '§').replace('.', ',').replace('§', '.')


def mill(x, d=1):
    return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{num(x / 1e6, d)} M'


def pct(x, d=1):
    return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{num(100 * x, d)} %'


def mes(m) -> str:
    m = int(m)
    return f'{m // 100}-{m % 100:02d}'


def sec(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def purpose(text):
    st.markdown(f'<div class="purpose">{text}</div>', unsafe_allow_html=True)


def txt(text):
    st.markdown(f'<div class="txt">{text}</div>', unsafe_allow_html=True)


def kpis(items):
    cells = ''.join(f'<div class="kpi" style="--c:{c}"><div class="l">{l}</div><div class="v">{v}</div>'
                    f'<div class="s">{s}</div></div>' for l, v, s, c in items)
    st.markdown(f'<div class="kpis" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def legend():
    items = ''.join(f'<span><span class="sw" style="background:{i["color"]}"></span>{i["title"]}'
                    '</span>' for i in STRATS.values())
    st.markdown(f'<div class="legend">{items}</div>', unsafe_allow_html=True)


def fig_base(height=330, ytitle='', xtitle=''):
    f = go.Figure()
    f.update_layout(template='plotly_white', height=height, margin=dict(l=10, r=20, t=20, b=10),
                    font=dict(family='Inter, Arial', size=13, color=INK_2), hovermode='x unified',
                    showlegend=False, plot_bgcolor='#fff', paper_bgcolor='#fff')
    f.update_xaxes(title=xtitle, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    f.update_yaxes(title=ytitle, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return f


# ---------- encabezado ----------
st.markdown("""<div class="top"><div class="kicker">Pipeline de churn · Competencia 2</div>
<h1>Seguimiento mensual del modelo de bajas</h1></div>""", unsafe_allow_html=True)
if SETTINGS.quick_test:
    st.warning('Prueba rápida: pocos intentos, semillas y árboles. Los resultados no sirven para decidir.')

tabs = st.tabs(['Ejecución', 'Calidad de datos', 'Estrategias', 'Resultados', 'Modelo', 'Metodología'])


def short_name(strategy: str) -> str:
    """Nombre de la estrategia para el usuario (Base, Completa, Fallback)."""
    return getattr(REG.get(strategy), 'label', '') or strategy.split('_')[0].upper()


def pretty(text) -> str:
    """Mensajes guardados por el pipeline, con los nombres internos (completa, y los anteriores s6_rotas o S6)
    traducidos a los del usuario."""
    if not isinstance(text, str):
        return ''
    text = re.sub(r'\b(s1_us10|s2_estatica|s6_rotas)\b',
                  lambda h: short_name({'s1_us10': 'base', 's2_estatica': 'fallback', 's6_rotas': 'completa'}[h.group(1)]), text)
    text = re.sub(r'\((base|completa|fallback)\)', lambda h: f'({short_name(h.group(1))})', text)
    text = re.sub(r'\b(base|completa|fallback) (\d{6})\b', lambda h: f'{short_name(h.group(1))} {h.group(2)}', text)
    text = re.sub(r'\bS(\d)\b', lambda h: short_name(LEGACY[h.group(0)]) if h.group(0) in LEGACY else h.group(0), text)
    text = (text.replace('con el modelo de respaldo', 'con la estrategia Fallback')
            .replace('Respaldo:', 'Fallback:').replace('respaldo', 'Fallback')
            .replace('estrategia elegida', 'estrategia principal').replace('la elegida', 'la principal'))
    # las estrategias que ya no corren (S3, S4, ...) se sacan de los mensajes viejos que las listan con '; '
    if '; ' in text:
        text = '; '.join(p for p in text.split('; ') if not re.search(r'\bS\d\b', p))
    return text


ELEGIDA = short_name(SETTINGS.champion)

# ---------- chequeos de un mes (los usan Ejecución y Calidad de datos) ----------
# (nombre, paso que lo hace, alertas que puede dar, qué mira)
CHECKS = [
    ('Archivo', 'leer_archivo', ['nombre_archivo', 'filas_mal_formadas', 'formato_foto_mes', 'varios_meses', 'ids_ilegibles',
                                 'ids_notacion_cientifica', 'clientes_repetidos'],
     'nombre, que no esté procesado, que estén los 2 meses anteriores, separador coma y encabezado, filas con todos '
     'los campos, que traiga ese mes, números de cliente válidos, clientes repetidos'),
    ('Columnas', 'chequear_columnas', ['columnas_faltantes', 'columnas_sobrantes', 'nombres_de_columnas',
                                       'columnas_repetidas', 'valores_no_numericos', 'decimales_en_enteros',
                                       'columnas_intercambiadas'],
     'que estén las columnas de 2019, que los valores sean números (enteros donde corresponde) y que ninguna '
     'columna haya llegado con el nombre de otra'),
    ('Variables rotas', 'chequear_contenido', ['variables_rotas'],
     'variables con un solo valor para todos los clientes'),
    ('Faltantes inesperados', 'chequear_contenido', ['faltantes_inesperados'],
     'variables con 10 puntos más de vacíos que el máximo de 2019'),
    ('Cambio de distribución', 'chequear_contenido', ['drift_psi'],
     'variables que cambiaron fuerte contra 2019 (PSI > 0,25)'),
]
DECISION = {
    'filas_mal_formadas': 'Las filas que no se pueden leer se apartan en store/cuarentena/AAAAMM_lineas.csv; el '
                          'proceso continúa sin ellas (con más del 1 % de filas así, el archivo no se procesa).',
    'nombre_archivo': 'Se toma el mes del nombre (formatos estándar sin ambigüedad).',
    'formato_foto_mes': 'Se convierte a AAAAMM (formatos estándar sin ambigüedad).',
    'varios_meses': 'Se usan solo las filas del mes del archivo.',
    'clientes_repetidos': 'Se queda la primera fila de cada cliente.',
    'ids_ilegibles': 'Las filas sin número de cliente válido se apartan en store/cuarentena/AAAAMM.csv con su motivo; '
                     'el proceso continúa sin ellas.',
    'ids_notacion_cientifica': 'Se convierten a entero; los que no estaban el mes anterior se informan.',
    'columnas_faltantes': 'Se crean vacías; el proceso continúa.',
    'columnas_sobrantes': 'Se ignoran.',
    'nombres_de_columnas': 'Se toman como la columna de 2019 con ese nombre.',
    'columnas_repetidas': 'Se usa la primera aparición; las demás se ignoran.',
    'valores_no_numericos': 'Esos valores quedan vacíos.',
    'decimales_en_enteros': 'Esos valores quedan vacíos (no se redondean).',
    'columnas_intercambiadas': 'Se informa; no se corrige: el modelo usa las columnas con el nombre con que llegaron.',
    'variables_rotas': 'Cada cliente recibe su valor del mes anterior. La Completa, además, entrena el modelo del mes '
                       'sin ella ni sus deltas.',
    'faltantes_inesperados': 'El proceso continúa; el modelo trata el valor vacío como una categoría más.',
    'drift_psi': 'El proceso continúa; las variables en pesos se usan también como percentil del mes y la principal se '
                 'reentrena con los meses recientes.',
    'tiempo': 'Se predijo con las semillas que entraron.',
    'salida': 'La salida la generó la estrategia Fallback.',
    'proceso': 'El mes queda sin procesar; se puede reprocesar o deshacer.',
}
RESULT = {'ok': ('#1e6b52', '✓ Passed'), 'aviso': (STATUS['aviso'], '⚠ Warning'),
          'grave': (STATUS['grave'], '✗ Critical'), 'stop': (STATUS['grave'], '✗ Blocked'),
          'none': ('#9aa3b2', '— Not run'), 'running': ('#2a78d6', '… Running')}


def shorten(msg: str, n: int = 170) -> str:
    """Recorta un mensaje largo en el último fin de frase o de enumeración antes de n caracteres."""
    msg = pretty(msg).split('. Las mayores')[0]
    if len(msg) <= n:
        return msg
    cut = msg[:n]
    for sep in ('. ', '; ', ', ', ' '):
        if sep in cut[n // 2:]:
            cut = cut.rsplit(sep, 1)[0]
            break
    return cut.rstrip('.;,: ') + '… (detalle en Calidad de datos)'


def delivered_minutes(run, steps):
    s = steps[(steps.step == 'escribir_salida') & steps.ended_at.notna()]
    if s.empty:
        return None
    return (datetime.fromisoformat(s.ended_at.iloc[0]) - datetime.fromisoformat(run.started_at)).total_seconds() / 60


def check_rows(run, steps, alerts) -> list[dict]:
    """Una fila por chequeo: resultado, qué se encontró, qué se decidió."""
    status = dict(zip(steps.step, steps.status))
    rows, stop_shown = [], set()
    for title, step, names, what in CHECKS:
        a = alerts[alerts.check_name.isin(names)]
        stop = alerts[(alerts.check_name == step) & (alerts.level == 'grave')]
        st_ = status.get(step)
        if st_ in ('detenido', 'error') and step not in stop_shown:
            stop_shown.add(step)
            msg = (re.sub(r'^(Corrida|Ejecución) detenida: ', '', pretty(stop.message.iloc[0])) if len(stop)
                   else 'error en el paso')
            rows.append({'res': 'stop', 'title': title, 'what': what, 'found': msg,
                         'decision': 'No se procesa el mes: no hay salida.'})
        elif st_ in (None, 'pendiente', 'detenido', 'error'):
            rows.append({'res': 'none', 'title': title, 'what': what, 'found': '', 'decision': ''})
        elif st_ == 'en_curso':
            rows.append({'res': 'running', 'title': title, 'what': what, 'found': '', 'decision': ''})
        elif len(a):
            rows.append({'res': 'grave' if (a.level == 'grave').any() else 'aviso', 'title': title, 'what': what,
                         'found': ' · '.join(shorten(x) for x in a.message),
                         'decision': ' '.join(dict.fromkeys(DECISION.get(c, '') for c in a.check_name))})
        else:
            rows.append({'res': 'ok', 'title': title, 'what': what, 'found': 'Sin hallazgos.', 'decision': '—'})
    # Entrenamiento y salida (no es un chequeo de datos, pero también decide cosas)
    a = alerts[alerts.check_name.isin(['tiempo', 'salida']) | alerts.check_name.str.startswith('estrategia_')]
    minutes = delivered_minutes(run, steps)
    if status.get('escribir_salida') in (None, 'pendiente') and run.status != 'en_curso':
        rows.append({'res': 'none', 'title': 'Entrenamiento y salida', 'what': 'semillas, salida en ≤ 15 min',
                     'found': '', 'decision': ''})
    elif minutes is None:
        rows.append({'res': 'running', 'title': 'Entrenamiento y salida', 'what': 'semillas, salida en ≤ 15 min',
                     'found': '', 'decision': ''})
    else:
        found = [shorten(x) for x in a.message] or [f'Salida entregada a los {num(minutes, 1)} min.']
        decision = ' '.join(dict.fromkeys(DECISION.get(c, 'Se registra la alerta.') for c in a.check_name)) or '—'
        rows.append({'res': 'grave' if (a.level == 'grave').any() else 'aviso' if len(a) else 'ok',
                     'title': 'Entrenamiento y salida', 'what': 'semillas, salida en ≤ 15 min',
                     'found': ' · '.join(found), 'decision': decision})
    return rows


def checks_html(rows):
    body = []
    for r in rows:
        c, lab = RESULT[r['res']]
        body.append(f'<tr><td><b>{r["title"]}</b><br><span style="color:{MUTED};font-size:12.5px">{r["what"]}</span></td>'
                    f'<td style="white-space:nowrap;color:{c};font-weight:700">{lab}</td>'
                    f'<td>{r["found"]}</td><td>{r["decision"]}</td></tr>')
    st.markdown('<table class="tbl"><thead><tr><th>Chequeo</th><th>Resultado</th><th>Hallazgo</th>'
                f'<th>Acción aplicada</th></tr></thead><tbody>{"".join(body)}</tbody></table>', unsafe_allow_html=True)


# ---------- Ejecución ----------
# Nombre de cada paso para el usuario (en el código y en la base, el paso se llama como la columna de la derecha
# de la tabla de Metodología).
STEP_TITLES = {
    'cargar_historia': 'Carga de la historia', 'perfilar_historia': 'Perfil de la historia',
    'leer_archivo': 'Lectura del archivo', 'chequear_columnas': 'Control de columnas',
    'chequear_contenido': 'Control de contenido', 'agregar_a_historia': 'Incorporación a la historia',
    'calcular_clases': 'Cálculo de clases', 'medir_meses_con_clase': 'Medición de resultados reales',
    'variables_del_mes': 'Cálculo de variables', 'escribir_salida': 'Generación de la salida',
    'cerrar_mes': 'Cierre del mes', 'borrar_meses': 'Eliminación de meses',
    'variables_historia': 'Cálculo de variables de la historia', 'backtest_2019': 'Backtest 2019-11 y 2019-12',
    'elegir_principal': 'Elección de la principal',
}
OFFLINE_TITLES = {
    'buscar_hiperparametros': 'Búsqueda de hiperparámetros', 'elegir_candidatos': 'Selección de candidatos',
    'rolling_2019': 'Rolling 2019', 'elegir_modelo_y_corte': 'Elección del modelo y del corte',
    'test_201910': 'Test 2019-10', 'elegir_corte_y_testear': 'Elección del corte y test',
    'entrenar_modelo_estatico': 'Entrenamiento del modelo estático',
}
ALERT_TITLES = {
    'nombre_archivo': 'Nombre del archivo', 'filas_mal_formadas': 'Filas mal formadas',
    'formato_foto_mes': 'Formato de foto_mes', 'varios_meses': 'Filas de otros meses',
    'ids_ilegibles': 'Números de cliente inválidos', 'ids_notacion_cientifica': 'Números de cliente',
    'clientes_repetidos': 'Clientes repetidos', 'columnas_faltantes': 'Columnas faltantes',
    'columnas_sobrantes': 'Columnas sobrantes', 'nombres_de_columnas': 'Nombres de columnas',
    'columnas_repetidas': 'Columnas repetidas', 'valores_no_numericos': 'Valores no numéricos',
    'decimales_en_enteros': 'Decimales en columnas enteras', 'columnas_intercambiadas': 'Columnas intercambiadas',
    'variables_rotas': 'Variables rotas', 'faltantes_inesperados': 'Faltantes inesperados',
    'drift_psi': 'Cambio de distribución', 'tiempo': 'Tiempo', 'salida': 'Salida', 'proceso': 'Proceso',
}


def run_principal(steps: pd.DataFrame):
    """La principal de una corrida: la estrategia del paso anterior a escribir_salida."""
    if steps is None or steps.empty or 'escribir_salida' not in set(steps.step):
        return None
    pos = int(steps[steps.step == 'escribir_salida'].position.iloc[0])
    prev = steps[steps.position == pos - 1].step
    return prev.iloc[0][len('estrategia_'):] if len(prev) and prev.iloc[0].startswith('estrategia_') else None


def step_title(step: str, principal: str | None = None) -> str:
    if step in STEP_TITLES:
        return STEP_TITLES[step]
    if step.startswith('estrategia_'):
        name = step[len('estrategia_'):]
        return f'Predicción {short_name(name)}' + (' (principal)' if name == principal else '')
    m = re.match(r'^([a-z0-9]+)_(.+)$', step)
    if m and m.group(2) in OFFLINE_TITLES:
        return f'{OFFLINE_TITLES[m.group(2)]} · {short_name(PREFIX.get(m.group(1), m.group(1)))}'
    return step.replace('_', ' ').capitalize()


def step_description(step: str, stored, principal: str | None = None) -> str:
    """Descripción de un paso; la de las estrategias y la salida se arma acá (las corridas viejas la guardaron con
    el nombre interno de la estrategia)."""
    if step.startswith('estrategia_'):
        name = step[len('estrategia_'):]
        if name == principal:
            return 'Estrategia principal: entrena las semillas que entran en el tiempo disponible y predice el mes'
        if name == 'fallback' and isinstance(stored, str) and 'provisoria' in stored:
            return stored
        return 'Predice el mes para comparar; no modifica la salida'
    if step == 'escribir_salida':
        return stored if isinstance(stored, str) else ''
    return stored if isinstance(stored, str) else ''


def alert_title(check: str) -> str:
    return ALERT_TITLES.get(check) or step_title(check)


def input_files() -> dict:
    """{mes: archivo} de input/, con la misma regla de nombres que el pipeline (202007.csv, 2020-07.csv, 07-2020.csv…).
    Un nombre sin mes reconocible queda con su nombre como clave. Si hay dos archivos para un mes, queda el primero y
    el mes figura en input_conflicts()."""
    out = {}
    for p in input_csvs(SETTINGS.input_path):
        m = month_from_name(p)
        key = m if m is not None else p.name
        out.setdefault(key, p)
    return out


def input_conflicts() -> dict:
    """{mes: [nombres]} de los meses con más de un archivo en input/ (por ejemplo 202007.csv y 2020-07.csv)."""
    by_month = {}
    for p in input_csvs(SETTINGS.input_path):
        m = month_from_name(p)
        if m is not None:
            by_month.setdefault(m, []).append(p.name)
    return {m: names for m, names in by_month.items() if len(names) > 1}


def label_of(x, files: dict) -> str:
    """Etiqueta del selector: el mes, y el nombre del archivo si no es el de la consigna."""
    if not isinstance(x, int):
        return str(x)
    name = files[x].name if x in files else f'{x}.csv'
    return mes(x) + (f' ({name})' if name != f'{x}.csv' else '')


def history_months() -> list[int]:
    return sorted(int(p.stem) for p in (STORE / 'historia' / 'crudo').glob('*.parquet') if p.stem.isdigit())


def join_months(months) -> str:
    names = [mes(x) for x in months]
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' y ' + names[-1]


def precheck(m) -> str | None:
    """Lo que se puede saber sin correr: por qué un mes nuevo no se puede procesar todavía."""
    if not isinstance(m, int):
        copy = re.match(r'^(\d{6})\D', m)
        if copy:
            return (f'El nombre del archivo no corresponde a un mes válido; parece una copia de {copy.group(1)}.csv. '
                    'Debe haber un solo archivo por mes.')
        return 'El nombre del archivo no corresponde a un mes válido. Formato esperado: AAAAMM.csv.'
    twins = input_conflicts().get(m)
    if twins:
        return f'Hay más de un archivo para el mes: {", ".join(twins)}. Debe haber uno solo.'
    hist = history_months()
    later = [x for x in hist if x > m]
    if later:
        return f'Ya hay meses posteriores procesados ({join_months(later)}). Para procesarlo, primero deben deshacerse.'
    missing = [add_months(m, -k) for k in (2, 1) if add_months(m, -k) not in hist]
    if missing:
        return f'Primero {"debe" if len(missing) == 1 else "deben"} procesarse {join_months(missing)}.'
    return None


def launch(path: Path, force: bool = False):
    """force: reemplazar un mes que ya está en la historia (main.py run --force)."""
    log_file = open(STORE / 'logs' / 'dashboard_corridas.log', 'a')
    cmd = [sys.executable, str(ROOT / 'main.py'), 'run', str(path), '--sin-dashboard'] + (['--force'] if force else [])
    subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_file, stderr=subprocess.STDOUT, env=os.environ.copy(),
                     start_new_session=True)
    st.session_state['launched_at'] = time.time()


@st.cache_data(show_spinner=False, max_entries=64)
def _sha(path: str, mtime: float, size: int) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def loaded_version(m) -> dict | None:
    """Qué archivo se cargó en la historia para el mes m (huella, nombre, filas), o None si el mes no está."""
    p = STORE / 'historia' / 'crudo' / f'{m}.json'
    try:
        return json.loads(p.read_text()) if isinstance(m, int) and p.exists() else None
    except (OSError, ValueError):
        return None


def input_changed(m, files: dict) -> bool:
    """True si el archivo de input/ de un mes ya cargado en la historia es distinto del que se cargó."""
    v = loaded_version(m)
    if v is None or m not in files:
        return False
    try:
        st_ = files[m].stat()
        return _sha(str(files[m]), st_.st_mtime, st_.st_size) != v.get('sha256')
    except OSError:
        return False


def month_state(runs: pd.DataFrame, m) -> tuple[str, pd.Series | None]:
    """('en_curso' | 'ok' | 'fallido' | 'pendiente', corrida que lo define)."""
    r = runs[runs.month == m] if isinstance(m, int) else runs.iloc[0:0]
    if r.empty:
        return 'pendiente', None
    last = r.iloc[-1]
    if last.status == 'en_curso':
        return 'en_curso', last
    ok = r[r.status == 'ok']
    if len(ok):
        return 'ok', ok.iloc[-1]
    return 'fallido', last


def train_banner(runs_all):
    r = runs_all.iloc[-1]
    if r.flow != 'train' or r.status != 'en_curso':
        return
    steps = q('SELECT * FROM steps WHERE run_id=? ORDER BY position', (int(r.run_id),))
    cur = steps[steps.status == 'en_curso']
    n_done = int(steps.status.isin(['ok', 'reutilizado']).sum())
    detail = (f' — {pretty(cur.message.iloc[0])}' if len(cur) and isinstance(cur.message.iloc[0], str) else '')
    st.info(f'Se están definiendo las estrategias (train, offline, sin límite de tiempo): paso {n_done + 1} de '
            f'{len(steps)}, {step_title(cur.step.iloc[0]) if len(cur) else ""}{detail}')
    stop_control(int(r.run_id))
    step = cur.step.iloc[0] if len(cur) else ''
    owner = {f'{n.split("_")[0]}_buscar_hiperparametros': n for n in REG}.get(step)
    optuna_db = STORE / 'offline' / (owner or 'base') / 'optuna.db'
    if owner and optuna_db.exists():
        try:
            con = sqlite3.connect(f'file:{optuna_db.as_posix()}?mode=ro', uri=True, timeout=5)
            n = con.execute("SELECT count(*) FROM trials WHERE state='COMPLETE'").fetchone()[0]
            con.close()
            st.progress(min(n / 100, 1.0), text=f'Optuna: {n} intentos terminados')
        except Exception:
            pass


def undo_section():
    """Volver atrás: lo mismo que `main.py deshacer <mes> --confirmar --borrar-input`, desde el dashboard."""
    hist = [m for m in history_months() if m > SETTINGS.history_last_month]
    runs = q("SELECT run_id, month, status FROM runs WHERE flow='run'")
    failed = sorted({int(m) for m in runs.month.dropna()} - set(hist))
    with st.expander('Volver atrás: deshacer los meses procesados desde un mes', expanded='undo_result' in st.session_state):
        if 'undo_result' in st.session_state:
            ok, msg = st.session_state.pop('undo_result')
            (st.success if ok else st.error)(msg)
        txt('Deja el pipeline como si los meses elegidos nunca se hubieran procesado, para volver a empezar desde ese '
            'mes con las estrategias actuales. Es lo mismo que '
            '`python main.py deshacer <mes> --confirmar --borrar-input`.')
        if not hist:
            txt('No hay meses de input/ en la historia: no hay nada que deshacer.')
            return
        m = st.selectbox('Deshacer desde', hist, format_func=mes, key='undo_month')
        months = [x for x in hist if x >= m]
        extra = [x for x in failed if x >= m]
        files = input_files()
        inputs = [p.name for p in input_csvs(SETTINGS.input_path) if month_from_name(p) in months + extra]
        outputs = [f'churn_{x}.csv' for x in months + extra if (SETTINGS.output_path / f'churn_{x}.csv').exists()]
        bullets([
            f'Se sacan de la historia: {", ".join(mes(x) for x in months)}.',
            f'Se borran de input/: {", ".join(inputs) or "ningún archivo"}; de output/: {", ".join(outputs) or "ningún archivo"}.',
            'Se borra todo lo que el dashboard muestra de esos meses: chequeos, alertas, pasos de las ejecuciones, '
            'predicciones, ganancias reales, curvas e importancias. También la ganancia real medida para '
            f'{mes(add_months(m, -2))} y {mes(add_months(m, -1))} (su clase depende de los meses que se sacan); se '
            'vuelve a medir al reprocesar.',
            'Se mantienen la historia 2019 y las estrategias del train (no se reentrenan). Los modelos mensuales que '
            'usaban esos meses se vuelven a entrenar al reprocesar.',
            f'Después: copiar a input/ el {m}.csv que se quiera usar y procesarlo arriba, mes por mes.',
        ])
        busy = q("SELECT run_id, flow FROM runs WHERE status='en_curso'")
        if len(busy):
            st.caption('Hay ejecuciones en curso (' + ', '.join(f'#{r} {f}' for r, f in zip(busy.run_id, busy.flow))
                       + '): se puede deshacer cuando terminen o después de detenerlas con «Detener».')
        sure = st.checkbox(f'Confirmo que se borran {len(months)} meses desde {mes(m)} y sus archivos de input/',
                           key=f'undo_sure_{m}')
        if st.button(f'Deshacer desde {mes(m)}', type='primary', disabled=not sure or bool(len(busy))):
            before = int(q('SELECT coalesce(max(run_id), 0) AS r FROM runs').r.iloc[0])
            r = subprocess.run([sys.executable, str(ROOT / 'main.py'), 'deshacer', str(m), '--confirmar',
                                '--borrar-input'], cwd=str(ROOT), env=os.environ.copy(), capture_output=True,
                               text=True, timeout=600)
            with open(STORE / 'logs' / 'dashboard_corridas.log', 'a') as f:
                f.write(r.stdout + r.stderr)
            last = q("SELECT message FROM runs WHERE flow='deshacer' AND run_id > ? ORDER BY run_id DESC LIMIT 1",
                     (before,))
            if r.returncode == 0:
                step = q("SELECT message FROM steps WHERE step='borrar_meses' ORDER BY run_id DESC LIMIT 1")
                st.session_state['undo_result'] = (True, f'Listo. {step.message.iloc[0] if len(step) else ""}')
            else:
                lines = [x for x in (r.stdout + r.stderr).splitlines() if x.strip()]
                why = (last.message.iloc[0] if len(last) and isinstance(last.message.iloc[0], str)
                       else lines[-1] if lines else f'código {r.returncode}')
                st.session_state['undo_result'] = (False, f'No se pudo deshacer: {why}')
            st.session_state.pop(f'undo_sure_{m}', None)
            st.rerun()


def replace_box(m, name, files, later, busy, launched):
    """El archivo de input/ de un mes ya cargado es otro: ofrece reemplazarlo (main.py run --force)."""
    twins = input_conflicts().get(m)
    if twins:
        st.error(f'Hay más de un archivo para {name}: {", ".join(twins)}. Debe haber uno solo para reemplazarlo.')
        return
    st.warning(f'El archivo de {name} en input/ cambió desde que se procesó. Los resultados mostrados corresponden '
               'a la versión anterior.')
    if later:
        st.caption(f'No se puede reemplazar porque ya hay meses posteriores procesados '
                   f'({join_months(later)}). Para reprocesarlo, deshacer desde {name} en '
                   '"Volver atrás".')
        return
    st.caption(f'Al reemplazar se procesa el archivo nuevo y se descartan las predicciones y la salida de {name}, '
               f'y la medición de {mes(add_months(m, -2))}.')
    if len(busy):
        st.caption('Hay un procesamiento en curso.')
    if st.button(f'Reemplazar {name} con la versión de input/', type='primary', disabled=bool(len(busy)) or launched):
        launch(files[m], force=True)
        st.rerun()


def reprocess_box(m, name, files, later, busy, launched):
    """Mes procesado, sin meses posteriores: volver a procesarlo con el mismo archivo (main.py run --force)."""
    if later or m not in files or input_conflicts().get(m):
        return
    with st.popover(f'Reprocesar {name}', disabled=bool(len(busy)) or launched):
        txt(f'Vuelve a procesar {name} con el mismo archivo de input/. Se descartan sus predicciones, su salida y la '
            f'medición de {mes(add_months(m, -2))}, y se generan de nuevo. Las semillas ya entrenadas se reutilizan.')
        if st.button('Confirmar: reprocesar', type='primary', key=f'reprocess_{m}'):
            launch(files[m], force=True)
            st.rerun()


def close_dead_runs(runs_all: pd.DataFrame) -> bool:
    """Corridas 'en_curso' cuyo proceso ya no existe (lo terminó el sistema): se cierran con `main.py detener
    --colgadas`. Devuelve True si cerró alguna."""
    if 'pid' not in runs_all:
        return False
    live = runs_all[(runs_all.status == 'en_curso') & runs_all.pid.notna()]
    if not any(not process_alive(int(p)) for p in live.pid):
        return False
    subprocess.run([sys.executable, str(ROOT / 'main.py'), 'detener', '--colgadas'], cwd=str(ROOT),
                   env=os.environ.copy(), capture_output=True, text=True, timeout=60)
    return True


def stop_control(run_id: int):
    """Botón para detener una corrida en curso, con confirmación."""
    with st.popover('Detener'):
        txt('Detiene la ejecución y sus procesos. El mes queda sin procesar: después se puede reprocesar o deshacer. '
            'Lo ya entrenado queda guardado y se reutiliza.')
        if st.button('Confirmar: detener', type='primary', key=f'stop_{run_id}'):
            with st.spinner('Deteniendo la ejecución…'):
                r = subprocess.run([sys.executable, str(ROOT / 'main.py'), 'detener', str(run_id)], cwd=str(ROOT),
                                   env=os.environ.copy(), capture_output=True, text=True, timeout=120)
            with open(STORE / 'logs' / 'dashboard_corridas.log', 'a') as f:
                f.write(r.stdout + r.stderr)
            st.rerun()


def launch_compare(m: int):
    log_file = open(STORE / 'logs' / 'dashboard_corridas.log', 'a')
    subprocess.Popen([sys.executable, str(ROOT / 'main.py'), 'comparar', str(m)], cwd=str(ROOT), stdout=log_file,
                     stderr=subprocess.STDOUT, env=os.environ.copy(), start_new_session=True)
    st.session_state['launched_at'] = time.time()


def compare_box(m: int, name: str, busy: pd.DataFrame, launched: bool):
    """Estrategias de comparación de un mes procesado: opcionales, a pedido, fuera del límite de tiempo."""
    sec('Estrategias de comparación')
    runs = q("SELECT * FROM runs WHERE flow='comparar' AND month=? ORDER BY run_id", (m,))
    done = set(q('SELECT strategy FROM predictions WHERE month=?', (m,)).strategy)
    pending = [n for n in STRATS if n != 'fallback' and n not in done]
    if len(runs) and runs.status.iloc[-1] == 'en_curso':
        r = runs.iloc[-1]
        steps = q('SELECT * FROM steps WHERE run_id=? ORDER BY position', (int(r.run_id),))
        cur = steps[steps.status == 'en_curso']
        detail = pretty(cur.message.iloc[0]) if len(cur) and isinstance(cur.message.iloc[0], str) else ''
        st.info(f'Calculando las estrategias de comparación de {name}'
                + (f': {step_title(cur.step.iloc[0])}' if len(cur) else '') + (f' — {detail}' if detail else '') + '.')
        stop_control(int(r.run_id))
        return
    if not pending:
        txt(f'Todas las estrategias predijeron {name}; su ganancia real se mide cuando llegue '
            f'{mes(add_months(m, 2))}.')
        return
    txt(f'Opcional. Entrena {" y ".join("la " + short_name(n) for n in pending)} para {name}, fuera del límite de tiempo, '
        'para comparar su ganancia real cuando se conozca. No modifica la salida. La elección de la principal compara '
        'la ganancia real de las estrategias en los mismos meses: sin este cálculo, este mes solo cuenta para la '
        'principal.')
    if len(runs) and runs.status.iloc[-1] != 'ok':
        st.caption(f'El último cálculo no terminó: {pretty(runs.message.iloc[-1])}')
    if len(busy):
        st.caption('Hay una ejecución en curso; se puede calcular cuando termine.')
    if st.button('Comparar estrategias', disabled=bool(len(busy)) or launched, key=f'compare_{m}'):
        launch_compare(m)
        st.rerun()


@st.fragment(run_every=2)
def tab_execution():
    purpose('Procesamiento de los meses de input/: estado de cada mes, resultado de los chequeos de datos y '
            'estrategia que generó la salida.')
    runs = q("SELECT * FROM runs WHERE flow='run' ORDER BY run_id")
    runs_all = q('SELECT * FROM runs ORDER BY run_id')
    if not runs_all.empty and close_dead_runs(runs_all):
        runs = q("SELECT * FROM runs WHERE flow='run' ORDER BY run_id")
        runs_all = q('SELECT * FROM runs ORDER BY run_id')
    if runs_all.empty:
        st.info('No hay ejecuciones registradas. Ejecutar `python main.py setup` y `python main.py train`.')
        return
    train_banner(runs_all)
    files = input_files()
    conflicts = input_conflicts()
    hist = history_months()
    # meses de input/, de la historia y los que fallaron (un mes deshecho cuyo archivo ya no está, no se muestra)
    shown = {int(m) for m in runs.month.dropna() if int(m) in hist or month_state(runs, int(m))[0] == 'fallido'}
    months = sorted(set(files) | shown, key=lambda x: (0, x, '') if isinstance(x, int) else (1, 0, x))

    def state_of(m):
        state, run = month_state(runs, m)
        if state == 'ok' and m not in hist:      # se sacó de la historia con `main.py deshacer`
            return 'pendiente', None
        return state, run

    # 1. estado de cada mes
    sec('Meses')
    chips = []
    for m in months:
        state, _ = state_of(m)
        if state in ('ok', 'fallido') and input_changed(m, files):
            state = 'cambiado'
        if m in conflicts:
            state = 'conflicto'
        c, icon, lab = {'ok': ('#1e6b52', '✓', 'procesado'), 'fallido': (STATUS['grave'], '✗', 'falló'),
                        'en_curso': ('#2a78d6', '⟳', 'procesando'), 'pendiente': ('#9aa3b2', '○', 'sin procesar'),
                        'cambiado': (STATUS['aviso'], '↻', 'en input/ hay otra versión'),
                        'conflicto': (STATUS['grave'], '!', 'más de un archivo para el mes')}[state]
        name = mes(m) if isinstance(m, int) else m
        chips.append(f'<span class="chip" style="--c:{c}" title="{lab}"><b>{icon}</b> {name}</span>')
    st.markdown(f'<div class="chips">{"".join(chips)}</div>'
                '<div class="txt">✓ procesado · ✗ el último intento falló (Blocked o Error) · ⟳ procesando (Running) · '
                '○ en input/, sin procesar · ↻ en input/ hay una versión distinta de la procesada · ! más de un archivo para el '
                'mismo mes</div>',
                unsafe_allow_html=True)

    # 2. elegir un mes de input/
    sec('Elegir un mes')
    options = list(files)
    if not options:
        txt(f'No hay archivos en {SETTINGS.input_path}.')
        return
    if st.session_state.get('exec_month') not in options:
        pending = [m for m in options if state_of(m)[0] != 'ok' or input_changed(m, files)]
        st.session_state['exec_month'] = pending[0] if pending else options[-1]
    m = st.selectbox('Mes de input/', options, key='exec_month',
                     format_func=lambda x: label_of(x, files), label_visibility='collapsed')
    state, run = state_of(m)
    changed = state in ('ok', 'fallido') and input_changed(m, files)
    later = [x for x in hist if isinstance(m, int) and x > m]
    busy = runs_all[runs_all.status == 'en_curso']
    launched = time.time() - st.session_state.get('launched_at', 0) < 8
    name = mes(m) if isinstance(m, int) else m

    if state == 'pendiente':
        reason = precheck(m)
        if reason:
            st.error(f'No se puede procesar {name}. {reason}')
        elif launched:
            st.info(f'Iniciando {name}…')
        else:
            st.info(f'{name} disponible para procesar.')
            if len(busy):
                st.caption('Hay una ejecución en curso; se puede procesar cuando termine o después de detenerla.')
            if st.button(f'Procesar {name}', type='primary', disabled=bool(len(busy))):
                launch(files[m])
                st.rerun()
        return

    steps = q('SELECT * FROM steps WHERE run_id=? ORDER BY position', (int(run.run_id),))
    alerts = q('SELECT * FROM alerts WHERE run_id=? ORDER BY alert_id', (int(run.run_id),))
    started = datetime.fromisoformat(run.started_at)

    if state == 'en_curso':
        cur = steps[steps.status == 'en_curso']
        n_done = int(steps.status.isin(['ok', 'reutilizado', 'error']).sum())
        step = cur.step.iloc[0] if len(cur) else ''
        detail = pretty(cur.message.iloc[0]) if len(cur) and isinstance(cur.message.iloc[0], str) else ''
        st.info(f'Procesando {name}…')
        st.progress(n_done / max(len(steps), 1),
                    text=f'Paso {min(n_done + 1, len(steps))} de {len(steps)}: '
                         f'{step_title(step, run_principal(steps)) if step else ""}'
                         + (f' — {detail}' if detail else ''))
        limit = SETTINGS.time_limit_minutes
        minutes = delivered_minutes(run, steps)
        if minutes is None:
            el = (datetime.now() - started).total_seconds() / 60
            st.progress(min(el / limit, 1.0), text=f'Tiempo transcurrido: {num(el, 1)} de {limit:g} min')
        else:
            st.progress(min(minutes / limit, 1.0), text=f'Salida entregada a los {num(minutes, 1)} min de {limit:g}.')
        stop_control(int(run.run_id))
        if len(alerts):
            sec('Alertas detectadas')
            for _, a in alerts.iterrows():
                (st.error if a.level == 'grave' else st.warning)(
                    f'{"Critical" if a.level == "grave" else "Warning"} · {alert_title(a.check_name)}: '
                    f'{shorten(a.message)}')
        txt('El detalle de los chequeos se muestra al finalizar.')
    elif state == 'ok':
        minutes = delivered_minutes(run, steps)
        wrote = steps[steps.step == 'escribir_salida'].message
        source = re.search(r'\(([a-z][a-z0-9_]*)\)', wrote.iloc[0]) if len(wrote) and isinstance(wrote.iloc[0], str) else None
        backup = bool(source) and source.group(1) == 'fallback'
        st.success(f'{name} procesado el {started:%d/%m} a las {started:%H:%M}. Salida: output/churn_{m}.csv'
                   + (f' ({num(minutes, 1)} min).' if minutes is not None else '.')
                   + (' Generada con la estrategia Fallback.' if backup else ''))
        if changed:
            replace_box(m, name, files, later, busy, launched)
        else:
            reprocess_box(m, name, files, later, busy, launched)
            compare_box(m, name, busy, launched)
    else:
        st.error(f'No se pudo procesar {name}. {pretty(run.message)}'.strip())
        if changed:
            replace_box(m, name, files, later, busy, launched)
        elif precheck(m) is None and not len(busy) and m in files:
            if st.button(f'Reprocesar {name}', disabled=launched):
                launch(files[m], force=m in hist)     # si el mes quedó en la historia, hay que reemplazarlo
                st.rerun()

    if state != 'en_curso':
        sec(f'Chequeos de datos de {name}')
        checks_html(check_rows(run, steps, alerts))

    with st.expander('Detalle técnico: pasos de la ejecución e historial'):
        rows = []
        principal = run_principal(steps)
        for _, s in steps.iterrows():
            if s.step.startswith('estrategia_') and s.step[len('estrategia_'):] not in STRATS:
                continue        # estrategias que ya no corren
            c, lab = STEP_STATUS.get(s.status, (MUTED, s.status))
            secs = s.seconds if s.status != 'en_curso' else (datetime.now() - datetime.fromisoformat(s.started_at)).total_seconds()
            rows.append(f'<tr><td>{int(s.position)}</td><td><b>{html.escape(step_title(s.step, principal))}</b><br>'
                        f'<span style="color:{MUTED};font-size:12.5px">'
                        f'{html.escape(step_description(s.step, s.description, principal))}</span></td>'
                        f'<td><span class="pill" style="background:{c}">{lab}</span></td>'
                        f'<td style="text-align:right">{num(secs, 1) if secs == secs and secs is not None else ""}</td>'
                        f'<td style="font-size:13px">{html.escape(pretty(s.message))}</td></tr>')
        st.markdown('<table class="tbl"><thead><tr><th>#</th><th>Paso</th><th>Estado</th><th>Segundos</th>'
                    f'<th>Resultado</th></tr></thead><tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)
        sec('Historial de ejecuciones del pipeline')
        txt('Registro de todas las ejecuciones: carga de la historia, preparación offline (train) y procesamiento '
            'mensual, incluidas las ejecuciones detenidas y los reprocesos. Minutos: duración de la ejecución completa.')
        last = runs_all.iloc[::-1].head(30)
        what = {'setup': 'Carga de la historia 2019', 'train': 'Preparación offline (train)', 'run': 'Procesar un mes',
                'comparar': 'Estrategias de comparación',
                'deshacer': 'Deshacer meses (sacarlos de la historia)'}
        show = pd.DataFrame({
            '#': last.run_id, 'Qué se corrió': last.flow.map(what).fillna(last.flow),
            'Mes': last.month.map(lambda x: mes(x) if x == x and x else ''),
            'Estado': last.status.map(lambda s: STEP_STATUS.get(s, ('', s))[1]),
            'Inicio': last.started_at.map(lambda s: f'{datetime.fromisoformat(s):%d/%m %H:%M}'),
            'Minutos': last.seconds.map(lambda s: num(s / 60, 1) if s == s and s is not None else ''),
            'Motivo': last.message.map(pretty)})
        st.dataframe(show, hide_index=True, **FULL)


# ---------- Resultados ----------


def winners(real: pd.DataFrame) -> dict:
    """{mes: estrategia con más ganancia real ese mes} (en un empate, una tupla con todas)."""
    out = {}
    for m, d in real.groupby('month'):
        top = d[d.profit == d.profit.max()].strategy.tolist()
        out[int(m)] = top[0] if len(top) == 1 else tuple(top)
    return out


def win_list(w) -> list:
    return list(w) if isinstance(w, tuple) else [w]


def win_label(w) -> str:
    return ' = '.join(short_name(s) for s in win_list(w)) + (' (empate)' if isinstance(w, tuple) else '')


def output_source(pred: pd.DataFrame) -> dict:
    """{mes: estrategia que escribió la salida}. Meses de input: lo dice el paso escribir_salida de la última
    ejecución del mes (si la principal falló, fue la Fallback); si la salida todavía es la provisoria, la Fallback.
    Meses de prueba 2019: la principal por defecto."""
    out = {int(m): SETTINGS.champion for m in pred.month.unique()}
    rows = q("SELECT r.month, s.step, s.status, s.message FROM steps s JOIN runs r ON r.run_id = s.run_id "
             "WHERE s.step IN ('escribir_salida', 'estrategia_fallback') AND r.run_id IN "
             "(SELECT max(run_id) FROM runs WHERE flow='run' GROUP BY month)")
    for m, d in rows.groupby('month'):
        w = d[(d.step == 'escribir_salida') & (d.status == 'ok')]
        hit = re.search(r'\(([a-z][a-z0-9_]*)\)', w.message.iloc[0] or '') if len(w) else None
        if hit and hit.group(1) in REG:
            out[int(m)] = hit.group(1)
        elif not len(w) and d[(d.step == 'estrategia_fallback') & d.status.isin(['ok', 'reutilizado'])].shape[0]:
            out[int(m)] = 'fallback'
    return out


def results_html(months, pred, real, source, win):
    """Tabla agrupada: lo que se predijo (el día que llegó el mes) | la realidad (2 meses después) | comparación."""
    head = ('<thead><tr><th rowspan="2">Mes</th>'
            '<th colspan="2" class="grp">Predicción<br><span>el día que llegó el mes</span></th>'
            '<th colspan="6" class="grp">Realidad<br><span>se conoce 2 meses después</span></th>'
            '<th colspan="2" class="grp">Comparación</th></tr><tr>'
            '<th>Estrategia de la salida</th><th>Clientes a contactar</th>'
            '<th>BAJA+2 contactados</th><th>BAJA+2 del mes</th><th>AUC</th><th>Ganancia real</th>'
            '<th>Ganancia con el mejor corte</th><th>Ganancia máxima posible</th>'
            '<th>Otras estrategias (ganancia real)</th><th>Mayor ganancia</th>'
            '</tr></thead>')
    body = []
    for m in months:
        src = source[m]
        p = pred[(pred.strategy == src) & (pred.month == m)]
        r = real[(real.strategy == src) & (real.month == m)]
        by_time = len(p) and isinstance(p.fallback.iloc[0], str) and p.fallback.iloc[0] != ''
        cells = [f'<td><b>{mes(m)}</b></td>',
                 f'<td>{"Fallback (sin tiempo para entrenar)" if by_time else short_name(src)}</td>',
                 f'<td>{num(p.n_sent.iloc[0])} ({pct(p.share.iloc[0])})</td>' if len(p) else '<td>—</td>']
        if len(r):
            r = r.iloc[0]
            others = []
            for name in STRATS:
                if name == src:
                    continue
                rr = real[(real.strategy == name) & (real.month == m)]
                others.append(f'{short_name(name)}: {mill(rr.profit.iloc[0])}' if len(rr) else
                              f'{short_name(name)}: —')
            cells += [f'<td>{num(r.baja2_sent)} ({pct(r.baja2_sent / r.n_sent)})</td>', f'<td>{num(r.baja2_total)}</td>',
                      f'<td>{num(r.auc, 4)}</td>', f'<td><b>{mill(r.profit)}</b></td>',
                      f'<td>{mill(r.profit_peak)}<br><span style="color:{MUTED}">al {pct(r.share_peak)}</span></td>',
                      f'<td>{mill(r.baja2_total * SETTINGS.profit_hit)}</td>', f'<td>{"<br>".join(others)}</td>',
                      f'<td>{win_label(win[m]).replace(" (empate)", "") if m in win else "—"}</td>']
        else:
            cells.append(f'<td colspan="8" style="color:{MUTED}">se conoce cuando llegue {mes(add_months(m, 2))}</td>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    st.markdown(f'<div class="scroll"><table class="tbl res">{head}<tbody>{"".join(body)}</tbody></table></div>',
                unsafe_allow_html=True)


@st.fragment(run_every=10)
def tab_results():
    purpose('Qué se predijo cada mes y cómo resultó contra la realidad, en ganancia.')
    pred = q('SELECT * FROM predictions ORDER BY month')
    real = q('SELECT * FROM real_metrics ORDER BY month')
    real = real[real.strategy.isin(list(STRATS))] if not real.empty else real
    if pred.empty:
        st.info('No hay predicciones registradas. Ejecutar `python main.py train` y luego procesar un mes.')
        return
    source = output_source(pred)
    win = winners(real)
    months = sorted(int(m) for m in pred.month.unique())
    input_months = [m for m in months if m > SETTINGS.history_last_month]
    test_months = [m for m in months if m <= SETTINGS.history_last_month]

    if input_months:
        m = input_months[-1]
        p = pred[(pred.strategy == source[m]) & (pred.month == m)]
        items = [(f'Predicción de {mes(m)}', f'{num(p.n_sent.iloc[0])} clientes' if len(p) else '—',
                  f'a contactar: {pct(p.share.iloc[0])} de {num(p.n_clients.iloc[0])}' if len(p) else '', NAVY)]
        m2 = add_months(m, -2)
        r = real[(real.month == m2) & (real.strategy == source.get(m2, ''))]
        if len(r):
            r = r.iloc[0]
            ceiling = r.baja2_total * SETTINGS.profit_hit
            items += [
                (f'Ganancia real de {mes(m2)}', mill(r.profit), f'predicción de {mes(m2)} contrastada con la realidad',
                 SERIES[0]),
                (f'BAJA+2 detectados en {mes(m2)}', f'{num(r.baja2_sent)}',
                 f'de {num(r.n_sent)} contactados ({pct(r.baja2_sent / r.n_sent)}); había {num(r.baja2_total)}',
                 SERIES[0]),
                (f'Ganancia máxima posible en {mes(m2)}', mill(ceiling), f'se obtuvo el {pct(r.profit / ceiling, 0)}', NAVY),
            ]
        else:
            items.append((f'Realidad de {mes(m2)}', '—', 'pendiente: se conoce 2 meses después', SERIES[0]))
        kpis(items)

    sec('Mes a mes')
    bullets(['<b>Predicción</b>: la lista churn_&lt;mes&gt;.csv que se entregó ese día. La genera la estrategia principal del '
             'mes; la Fallback, solo si la principal no terminó.',
             '<b>Realidad</b>: cuando llega el mes M+2 se sabe quién se fue en M. <b>Ganancia real</b> de la lista '
             'entregada = 1.072.500 por cada BAJA+2 contactado − 27.500 por cada otro contacto.',
             '<b>Ganancia con el mejor corte</b>: con el mismo orden de clientes de la lista, la ganancia si se hubiera '
             'elegido el mejor porcentaje a contactar de ese mes (se sabe solo después). Lo que la separa de la ganancia '
             'real es lo que costó el corte; lo que la separa de la máxima posible es lo que costó el orden.',
             '<b>Ganancia máxima posible</b>: la ganancia si se hubiera contactado exactamente a los BAJA+2 del mes (BAJA+2 × '
             '1.072.500), con un orden perfecto. Es una cota superior: ningún modelo la alcanza.',
             '<b>Comparación</b>: las otras estrategias predicen el mismo mes a pedido, con «Comparar estrategias», sin escribir la salida; su ganancia real es lo que habría ganado su lista. Sin ese cálculo, «—».'])
    if input_months:
        results_html(input_months, pred, real, source, win)
    else:
        txt('Todavía no se procesó ningún mes de input/.')
    if test_months:
        sec('Meses de prueba 2019')
        bullets(['No son meses de input: durante la preparación se predijeron 2019-11 y 2019-12 con datos de 2019, como '
                 'si el pipeline ya hubiera estado en producción, para disponer de ganancia medida desde el primer mes de 2020.'])
        results_html(test_months, pred, real, source, win)


# ---------- Estrategias ----------
def seeds_bullet(name: str, i: dict, pred: pd.DataFrame) -> str:
    """Viñeta de semillas de la tarjeta: depende del rol (la elegida llena el tiempo; las demás, un número fijo)."""
    p = pred[pred.strategy == name] if not pred.empty else pred
    if len(p):
        p = p[(p.fallback.isna() | (p.fallback == '')) & (p.month > SETTINGS.history_last_month)]
    last = f' En {mes(p.month.iloc[-1])}: {int(p.n_seeds.iloc[-1])}.' if len(p) else ''
    return (f'Semillas en producción: si es la principal del mes, entrena todas las que entran en el tiempo disponible '
            f'(mínimo previsto {i["n_seeds"]}, máximo {i["max_seeds"]}); si no, {i["n_seeds"]}, a pedido, con «Comparar '
            f'estrategias». Se promedian sus predicciones.' + last)


class _ReadOnlyDB:
    """Para usar strategies/selection.py desde el dashboard (solo lectura)."""
    def query(self, sql, params=()):
        return list(q(sql, params).itertuples(index=False, name=None))


def selection_state() -> dict:
    try:
        from strategies.selection import evaluate
        return evaluate(_ReadOnlyDB(), SETTINGS)
    except Exception:
        return {}


def selection_diagram():
    """En qué casos genera la salida cada estrategia, y qué dice la regla con los meses medidos hasta hoy."""
    d = selection_state()
    base, comp = short_name(SETTINGS.challenger), short_name(SETTINGS.champion)
    n, margin = SETTINGS.switch_months, num(SETTINGS.switch_margin_per_month / 1e6)
    fb = short_name('fallback')
    dot = f'''digraph {{
  rankdir=LR; nodesep=0.35; ranksep=0.45;
  node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="#9aa3b2", fontname="Arial", fontsize=13, margin="0.18,0.1"];
  edge [color="#6b7587", arrowsize=0.8, fontname="Arial", fontsize=12, fontcolor="#4a5466"];
  m [label="Llega el mes M\n(se mide la ganancia\nreal de M−2)", shape=note, fillcolor="#eef3f9"];
  q1 [label="Últimos {n} meses medidos:\n¿la {base} tiene mayor ganancia\npromedio (por más de {margin} M por mes\nsi la {comp} también está medida)?", fillcolor="#f4f5f7"];
  b [label="Principal: {base}", fillcolor="{STRATS.get(SETTINGS.challenger, {}).get('color', '#fff')}22"];
  c [label="Principal: {comp}", fillcolor="{STRATS.get(SETTINGS.champion, {}).get('color', '#fff')}22"];
  q2 [label="¿La principal entrenó\nal menos una semilla\na tiempo y sin fallar?", fillcolor="#f4f5f7"];
  ok [label="Salida con la principal", fillcolor="#e6effa"];
  f [label="Salida con la {fb}", fillcolor="{STRATS.get('fallback', {}).get('color', '#fff')}22"];
  m -> q1; q1 -> b [label="sí"]; q1 -> c [label="no"]; b -> q2; c -> q2; q2 -> ok [label="sí"]; q2 -> f [label="no"];
}}'''
    st.graphviz_chart(dot, **FULL)
    items = [f'Compiten las estrategias que tienen ganancia real medida en los últimos {n} meses; la {fb} no compite. '
             f'Si solo una tiene los {n} meses, la principal es esa; si ninguna, la {comp}.',
             'Las estrategias que no son la principal predicen el mismo mes a pedido, con «Comparar estrategias»; '
             'sin ese cálculo, ese mes no tiene ganancia medida de la otra estrategia.',
             f'Por qué {margin} M: es lo que se mueve la ganancia de un mes solo por cambiar las semillas con las que se '
             f'entrenan los modelos. Una ventaja de {margin} M o menos puede ser azar; mantenida durante {n} meses, no.']
    if d.get('months'):
        months = ', '.join(mes(m) for m in d['months'])
        now = f'Con lo medido hasta hoy, la principal es la {short_name(d["principal"])}; el próximo mes se suma su M−2.'
        if d.get('mean_diff') is not None:
            diffs = ', '.join(f'{mes(m)} {mill(x)}' for m, x in zip(d['months'], d['diffs']))
            items.append(f'Hoy: {short_name(d["challenger"])} − {comp} en {months}: {diffs}; promedio '
                         f'{mill(d["mean_diff"])} por mes. ' + now)
        elif d.get('competitors'):
            items.append(f'Hoy: en {months} solo tiene{"n" if len(d["competitors"]) > 1 else ""} ganancia medida '
                         f'{", ".join("la " + short_name(c) for c in d["competitors"])}. ' + now)
        elif len(d['months']) >= n:
            items.append(f'Hoy: ninguna estrategia tiene ganancia medida en {months}. ' + now)
        else:
            items.append(f'Hoy hay {len(d["months"])} meses medidos ({months}): la principal es la {comp}.')
    bullets(items)


@st.fragment(run_every=10)
def tab_strategies():
    purpose('Qué es cada estrategia, cuándo genera la salida cada una y cómo le fue mes a mes.')
    real = q('SELECT * FROM real_metrics ORDER BY month')
    real = real[real.strategy.isin(list(STRATS))] if not real.empty else real
    pred = q('SELECT * FROM predictions ORDER BY month')
    for name, i in STRATS.items():
        items = list(i['bullets'])
        if items and i['retrains']:
            items.insert(len(items) - 1, seeds_bullet(name, i, pred))
        body = ('<ul style="margin:6px 0 0;padding-left:18px">' + ''.join(f'<li>{html.escape(b)}</li>' for b in items)
                + '</ul>') if items else f'<p>{i["description"]}</p>'
        st.markdown(f'<div class="card"><h3><span class="sw" style="background:{i["color"]}"></span>{i["title"]}'
                    f'</h3>{body}</div>',
                    unsafe_allow_html=True)
    sec('Cuándo genera la salida cada estrategia')
    selection_diagram()
    if real.empty:
        txt('Todavía no hay meses con clase completa para medir.')
        return
    months = sorted(real.month.unique())
    sec('Ganancia real por mes')
    txt('Ganancia de los clientes con enviar = 1: +1.072.500 por cada BAJA+2 contactado, −27.500 por cualquier otro '
        'contacto. Las tres estrategias predicen todos los meses; la salida la genera la principal del mes.')
    legend()
    f = fig_base(320, 'Ganancia (millones)')
    for name, i in STRATS.items():
        d = real[real.strategy == name]
        f.add_trace(go.Scatter(x=[mes(m) for m in d.month], y=d.profit / 1e6, mode='lines+markers', name=i['title'],
                               line=dict(color=i['color'], width=2), marker=dict(size=9, line=dict(color='#fff', width=2)),
                               hovertemplate='%{y:,.1f} M'))
    f.update_xaxes(type='category', categoryarray=[mes(m) for m in months])
    st.plotly_chart(f, **FULL)
    sec('AUC real por mes')
    legend()
    f = fig_base(260, 'AUC (BAJA+2)')
    for name, i in STRATS.items():
        d = real[real.strategy == name]
        f.add_trace(go.Scatter(x=[mes(m) for m in d.month], y=d.auc, mode='lines+markers', name=i['title'],
                               line=dict(color=i['color'], width=2), marker=dict(size=9, line=dict(color='#fff', width=2)),
                               hovertemplate='%{y:.4f}'))
    f.update_xaxes(type='category', categoryarray=[mes(m) for m in months])
    st.plotly_chart(f, **FULL)

    sec('Curva de ganancia de un mes')
    m = st.selectbox('Mes', months[::-1], format_func=mes, key='curve_month')
    txt('Ganancia si se contacta a cada porcentaje de clientes, de mayor a menor score. La línea punteada es el '
        'porcentaje fijado offline (el que se usó). Si el máximo de la curva queda lejos, el corte se quedó corto o largo.')
    curves = q('SELECT * FROM profit_curves WHERE month=? ORDER BY share', (int(m),))
    legend()
    f = fig_base(330, 'Ganancia (millones)', '% de clientes contactados')
    for name, i in STRATS.items():
        d = curves[curves.strategy == name]
        if d.empty:
            continue
        f.add_trace(go.Scatter(x=d.share * 100, y=d.profit / 1e6, mode='lines', name=i['title'],
                               line=dict(color=i['color'], width=2), hovertemplate='%{y:,.1f} M'))
    share = pred[(pred.month == m) & (pred.strategy == SETTINGS.champion)].share
    if len(share):
        f.add_vline(x=float(share.iloc[0]) * 100, line=dict(color=MUTED, dash='dot', width=1.5))
    st.plotly_chart(f, **FULL)
    d = real[real.month == m]
    tbl = pd.DataFrame({'Estrategia': [STRATS.get(s, {}).get('title', s) for s in d.strategy],
                        'Contactados': [num(x) for x in d.n_sent], 'BAJA+2 contactados': [num(x) for x in d.baja2_sent],
                        'BAJA+2 del mes': [num(x) for x in d.baja2_total], 'Ganancia': [mill(x) for x in d.profit],
                        'Máximo posible': [mill(x) for x in d.profit_peak], 'Al % de clientes': [pct(x) for x in d.share_peak],
                        'AUC': [num(x, 4) for x in d.auc]})
    st.dataframe(tbl, hide_index=True, **FULL)

    sec('Coincidencia entre estrategias (se sabe en el día)')
    txt(f'Qué parte de los clientes que contacta la {short_name(SETTINGS.champion)} también los contactaría cada una de las '
        'otras. Si baja mucho, '
        'las estrategias empezaron a ver clientes distintos.')
    rows = []
    for mm in sorted(pred.month.unique()):
        p = STORE / 'scores' / SETTINGS.champion / f'{mm}.parquet'
        if not p.exists():
            continue
        c = pq.read_table(p, columns=['numero_de_cliente', 'enviar']).to_pandas()
        sent = set(c.numero_de_cliente[c.enviar == 1])
        row = {'Mes': mes(mm)}
        for name in STRATS:
            if name == SETTINGS.champion:
                continue
            p2 = STORE / 'scores' / name / f'{mm}.parquet'
            if p2.exists() and sent:
                o = pq.read_table(p2, columns=['numero_de_cliente', 'enviar']).to_pandas()
                row[STRATS[name]['title']] = pct(len(sent & set(o.numero_de_cliente[o.enviar == 1])) / len(sent))
        rows.append(row)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, **FULL)


# ---------- Calidad de datos ----------
def important_base_variables(n=20) -> list[str]:
    """Las n variables originales más importantes del último modelo de la elegida (como en los chequeos)."""
    imp = q('SELECT variable, gain FROM importance WHERE strategy=? AND month=(SELECT max(month) FROM importance '
            'WHERE strategy=?) ORDER BY gain DESC', (SETTINGS.champion, SETTINGS.champion))
    out = []
    for v in imp.variable:
        base = v.rsplit('_', 1)[0] if v.rsplit('_', 1)[-1] in ('lag1', 'lag2', 'delta1', 'delta2') else v
        base = base[:-4] if base.endswith('_pct') else base      # Completa: percentil de una variable en pesos
        if base not in out:
            out.append(base)
    return out[:n]


def is_money(v: str) -> bool:
    return v.startswith('m') or v.startswith('Master_m') or v.startswith('Visa_m')


def finding(title: str, level: str, what: str, how: str, table: pd.DataFrame | None = None):
    c, lab = RESULT[level]
    st.markdown(f'<div class="card"><h3>{title} <span class="pill" style="background:{c}">{lab}</span></h3>'
                f'<p><b>Hallazgo.</b> {what}</p><p><b>Tratamiento.</b> {how}</p></div>', unsafe_allow_html=True)
    if table is not None and not table.empty:
        st.dataframe(table, hide_index=True, **FULL)


@st.fragment(run_every=10)
def tab_quality():
    purpose('Calidad de los datos de cada mes: hallazgos de los chequeos y tratamiento aplicado por el pipeline.')
    prof = q('SELECT * FROM column_profile')
    if prof.empty:
        st.info('Todavía no hay perfil de datos: correr `python main.py setup`.')
        return
    months = sorted(prof.month.unique())
    sec('Variables rotas y con cambio fuerte, mes a mes')
    txt('Variable rota: un solo valor para todos los clientes del mes, cuando en 2019 normalmente tiene varios. PSI: '
        'cuánto cambió la distribución de la variable contra 201901–201910; más de 0,25 es un cambio fuerte.')
    # Como en la alerta: el PSI fuerte se cuenta sin las rotas (esas ya se cuentan en las barras).
    prof = prof.assign(psi_sin_rotas=prof.psi.where(prof.broken == 0))
    agg = prof.groupby('month').agg(rotas=('broken', 'sum'), psi_fuerte=('psi_sin_rotas', lambda s: int((s > 0.25).sum()))).reset_index()
    f = fig_base(260, 'Variables')
    f.add_trace(go.Bar(x=[mes(m) for m in agg.month], y=agg.rotas, name='Rotas', marker_color=STATUS['grave'],
                       hovertemplate='%{y} rotas'))
    f.add_trace(go.Scatter(x=[mes(m) for m in agg.month], y=agg.psi_fuerte, name='PSI > 0,25 (sin contar las rotas)', mode='lines+markers',
                           line=dict(color=NAVY, width=2), marker=dict(size=8), hovertemplate='%{y} con PSI > 0,25'))
    f.update_layout(showlegend=True, legend=dict(orientation='h', y=1.12, x=0))
    f.update_xaxes(type='category')
    st.plotly_chart(f, **FULL)

    m = st.selectbox('Mes', months[::-1], format_func=mes, key='quality_month')
    m = int(m)
    is_2019 = m <= SETTINGS.history_last_month
    sec(f'Hallazgos y tratamiento · {mes(m)}')
    pm = prof[prof.month == m]
    important = important_base_variables()
    runs = q("SELECT run_id FROM runs WHERE flow='run' AND month=? ORDER BY run_id DESC LIMIT 1", (m,))
    alerts = (q('SELECT * FROM alerts WHERE run_id=? ORDER BY alert_id', (int(runs.run_id.iloc[0]),))
              if not runs.empty else pd.DataFrame(columns=['level', 'check_name', 'message']))
    if is_2019:
        txt('Mes de la historia 2019: se cargó en la preparación. Se muestra lo que encontraría el mismo chequeo.')

    # Archivo y columnas (solo meses procesados por el pipeline)
    if not is_2019:
        a = alerts[alerts.check_name.isin(['varios_meses', 'ids_ilegibles', 'ids_notacion_cientifica',
                                           'clientes_repetidos', 'columnas_faltantes',
                                           'columnas_sobrantes', 'valores_no_numericos'])]
        if a.empty:
            finding('Archivo y columnas', 'ok', 'El archivo contiene solo este mes, sin clientes repetidos, con todas '
                    'las columnas de 2019 y con valores numéricos válidos.', 'No requiere acción.')
        else:
            finding('Archivo y columnas', 'grave' if (a.level == 'grave').any() else 'aviso',
                    pretty(' '.join(a.message)), ' '.join(dict.fromkeys(DECISION[c] for c in a.check_name)))

    # Variables rotas
    broken = pm[pm.broken == 1].variable.tolist()
    prev = mes(add_months(m, -1))
    if broken:
        grave = [v for v in broken if v in important]
        finding(f'Variables rotas: {len(broken)}', 'grave' if grave and not is_2019 else 'aviso',
                f'{len(broken)} variables tienen un solo valor para todos los clientes (por ejemplo, todo cero), cuando '
                'en 2019 tienen varios. Indica un probable error en la carga de origen.'
                + (f' {len(grave)} están entre las 20 más importantes del modelo.' if grave else ''),
                f'Cada cliente recibe el valor que tenía en {prev}, para que el modelo no use un valor constante erróneo. '
                'Si el cliente no estaba en ese mes, el valor queda vacío.',
                pd.DataFrame({'Variable': broken,
                              'De las 20 más importantes': ['sí' if v in important else 'no' for v in broken],
                              'Se reemplaza por': [f'su valor de {prev}'] * len(broken)}))
    else:
        finding('Variables rotas', 'ok', 'Ninguna variable con un único valor.', 'No requiere acción.')

    # Faltantes inesperados (contra el máximo de 2019, como el chequeo)
    if not is_2019:
        hist = prof[prof.month <= SETTINGS.history_last_month].groupby('variable').missing_share.max()
        jumps = pm[(pm.broken == 0) & (pm.missing_share > pm.variable.map(hist).fillna(0) + 0.10)]
        if len(jumps):
            finding(f'Faltantes inesperados: {len(jumps)}', 'aviso',
                    'Estas variables superan en 10 puntos o más el máximo de valores vacíos de 2019.',
                    'Los valores vacíos se mantienen: el modelo los trata como una categoría más. Se registra la alerta '
                    'ante un posible error de carga.',
                    pd.DataFrame({'Variable': jumps.variable, 'Vacíos este mes': [pct(x) for x in jumps.missing_share],
                                  'Máximo en 2019': [pct(hist.get(v, 0)) for v in jumps.variable]}))
        else:
            finding('Faltantes inesperados', 'ok', 'Ninguna variable supera el máximo de valores vacíos de 2019.',
                    'No requiere acción.')

    # Cambio de distribución
    strong = pm[(pm.broken == 0) & (pm.psi > 0.25)].sort_values('psi', ascending=False)
    if len(strong):
        money = [v for v in strong.variable if is_money(v)]
        finding(f'Cambio de distribución: {len(strong)} variables', 'aviso',
                f'{len(strong)} variables con cambio fuerte de distribución contra 2019 (PSI > 0,25). {len(money)} son en '
                'pesos: la inflación aumenta los montos aunque el comportamiento no cambie. Las demás reflejan cambios '
                'de comportamiento (por ejemplo, mayor uso de la app).',
                'El proceso continúa. Las variables en pesos se transforman en el percentil del cliente dentro del mes, '
                'que no depende de la inflación. Las demás se mantienen: la estrategia principal se reentrena cada mes con '
                'los últimos 10 meses e incorpora el cambio.',
                pd.DataFrame({'Variable': strong.variable, 'PSI': [num(x, 2) for x in strong.psi],
                              'En pesos': ['sí' if is_money(v) else 'no' for v in strong.variable],
                              'De las 20 más importantes': ['sí' if v in important else 'no' for v in strong.variable],
                              'Tratamiento': ['percentil del mes (sin efecto de la inflación)' if is_money(v) else
                                                       'sin transformación; el reentreno incorpora el cambio' for v in strong.variable]}))
    else:
        finding('Cambio de distribución', 'ok', 'Ninguna variable con cambio fuerte contra 2019.', 'No requiere acción.')

    # Entrenamiento y salida
    if not is_2019:
        a = alerts[alerts.check_name.isin(['tiempo', 'salida']) | alerts.check_name.str.startswith('estrategia_')]
        if len(a):
            finding('Entrenamiento y salida', 'grave' if (a.level == 'grave').any() else 'aviso', pretty(' '.join(a.message)),
                    ' '.join(dict.fromkeys(DECISION.get(c, 'Se registra la alerta.') for c in a.check_name)))

    with st.expander(f'Más detalle: las 15 variables con más vacíos en {mes(m)}'):
        miss = pm.sort_values('missing_share', ascending=False).head(15)
        st.dataframe(pd.DataFrame({'Variable': miss.variable, 'Vacíos': [pct(x) for x in miss.missing_share],
                                   'Valores distintos': [num(x) for x in miss.n_distinct]}), hide_index=True, **FULL)


# ---------- Modelo ----------
HP_NAMES = {'num_leaves': 'Hojas por árbol', 'learning_rate': 'Learning rate', 'min_data_in_leaf': 'Mínimo por hoja',
            'feature_fraction': 'Fracción de variables', 'bagging_fraction': 'Fracción de filas'}
GRAY = '#9aa3b2'
HI_BEST, HI_CHOSEN = NAVY_DARK, SERIES[1]


def offline(strategy: str, key: str):
    d = q('SELECT value FROM offline WHERE strategy=? AND key=?', (strategy, key))
    return json.loads(d.value.iloc[0]) if not d.empty else None


def bullets(items):
    st.markdown('<div class="txt"><ul style="margin:0;padding-left:18px">'
                + ''.join(f'<li>{i}</li>' for i in items) + '</ul></div>', unsafe_allow_html=True)


def legend_on(f):
    f.update_layout(showlegend=True, legend=dict(orientation='h', y=1.14, x=0))
    return f


ROLLING = ('completa',)        # eligen su modelo con el rolling 2019-06 a 2019-09
OWN_SEARCH = ('completa',)     # con su propia búsqueda de Optuna (las demás usan la de la Base)
SEARCH_OF = {}                 # estrategias que usan la búsqueda de otra


def trials_of(name: str):
    """Intentos de Optuna de los que sale el modelo de la estrategia (la Fallback usa los de la Base)."""
    raw = offline(name if name in OWN_SEARCH else SEARCH_OF.get(name, 'base'), 'trials')
    return pd.DataFrame(raw) if raw else None


def chosen_trial(name: str, c: dict):
    if name in ROLLING:
        return c.get('choice', {}).get('winner_trial')
    return c.get('model_choice', {}).get('chosen_trial', c.get('search', {}).get('best_trial'))


def chart_search_history(trials: pd.DataFrame):
    t = trials.sort_values('trial')
    f = legend_on(fig_base(280, 'AUC en 2019-09', 'Intento de Optuna'))
    f.add_trace(go.Scatter(x=t.trial, y=t.valid_auc, mode='markers', name='Cada intento',
                           marker=dict(size=8, color=SERIES[0], opacity=.75), hovertemplate='intento %{x}: %{y:.5f}'))
    f.add_trace(go.Scatter(x=t.trial, y=t.valid_auc.cummax(), mode='lines', name='Mejor hasta ese intento',
                           line=dict(color=NAVY_DARK, width=2, shape='hv'), hovertemplate='%{y:.5f}'))
    f.update_yaxes(range=[t.valid_auc.quantile(.05) - .002, t.valid_auc.max() + .001])
    st.plotly_chart(f, **FULL)


def chart_speed_quality(trials: pd.DataFrame, marks: dict, tolerance: float | None):
    """AUC contra segundos por semilla: cada intento, y los marcados (mejor, elegido, candidatos)."""
    f = legend_on(fig_base(320, 'AUC en 2019-09', 'Segundos por semilla en la búsqueda'))
    f.update_layout(hovermode='closest')
    f.add_trace(go.Scatter(x=trials.seconds, y=trials.valid_auc, mode='markers', name='Intentos',
                           marker=dict(size=8, color=GRAY, opacity=.6), customdata=trials.trial,
                           hovertemplate='intento %{customdata}: AUC %{y:.5f}, %{x:.0f} s'))
    for label, (ids, color, symbol) in marks.items():
        d = trials[trials.trial.isin(ids)]
        f.add_trace(go.Scatter(x=d.seconds, y=d.valid_auc, mode='markers+text', name=label, text=d.trial,
                               textposition='top center', textfont=dict(size=11, color=INK_2),
                               marker=dict(size=13, color=color, symbol=symbol, line=dict(color='#fff', width=1.5)),
                               customdata=d.trial, hovertemplate='intento %{customdata}: AUC %{y:.5f}, %{x:.0f} s'))
    if tolerance:
        f.add_hline(y=trials.valid_auc.max() - tolerance, line=dict(color=MUTED, dash='dot', width=1.5),
                    annotation_text=f'mejor − {num(tolerance, 3)}', annotation_position='bottom right')
    f.update_yaxes(range=[trials.valid_auc.quantile(.05) - .002, trials.valid_auc.max() + .0015])
    st.plotly_chart(f, **FULL)


def chart_hp_effects(trials: pd.DataFrame, chosen):
    from plotly.subplots import make_subplots
    names = [k for k in HP_NAMES if k in trials.columns]
    f = make_subplots(rows=1, cols=len(names), shared_yaxes=True, subplot_titles=[HP_NAMES[k] for k in names],
                      horizontal_spacing=.03)
    top = trials.valid_auc.quantile(.05) - .002
    for i, k in enumerate(names, 1):
        f.add_trace(go.Scatter(x=trials[k], y=trials.valid_auc, mode='markers', showlegend=False,
                               marker=dict(size=6, color=SERIES[0], opacity=.6), hovertemplate=f'{k}: %{{x:.3g}}<br>AUC %{{y:.5f}}'),
                    row=1, col=i)
        d = trials[trials.trial == chosen]
        f.add_trace(go.Scatter(x=d[k], y=d.valid_auc, mode='markers', showlegend=False,
                               marker=dict(size=12, color=HI_CHOSEN, symbol='diamond', line=dict(color='#fff', width=1.5)),
                               hovertemplate=f'elegido · {k}: %{{x:.3g}}'), row=1, col=i)
        ticks = {'learning_rate': [0.01, 0.03, 0.1, 0.3], 'min_data_in_leaf': [20, 100, 1000, 5000]}.get(k)
        f.update_xaxes(gridcolor=GRID, linecolor=AXIS, row=1, col=i, type='log' if ticks else None,
                       tickvals=ticks, ticktext=[f'{v:g}' for v in ticks] if ticks else None)
    f.update_yaxes(gridcolor=GRID, linecolor=AXIS, range=[top, trials.valid_auc.max() + .001])
    f.update_yaxes(title='AUC', row=1, col=1)
    f.update_layout(template='plotly_white', height=260, margin=dict(l=10, r=10, t=30, b=10),
                    font=dict(family='Inter, Arial', size=12, color=INK_2), plot_bgcolor='#fff', paper_bgcolor='#fff')
    f.update_annotations(font_size=12)
    st.plotly_chart(f, **FULL)


def chart_cut(grid, curves: dict, share: float, ytitle='Ganancia (millones)'):
    f = legend_on(fig_base(300, ytitle, '% de clientes contactados'))
    x = np.array(grid) * 100
    for i, (label, (y, color, dash)) in enumerate(curves.items()):
        f.add_trace(go.Scatter(x=x, y=np.array(y) / 1e6, mode='lines', name=label,
                               line=dict(color=color, width=2, dash=dash), hovertemplate='%{y:,.1f} M'))
    f.add_vline(x=share * 100, line=dict(color=MUTED, dash='dot', width=1.5),
                annotation_text=f'contacta {pct(share)}', annotation_position='bottom right',
                annotation=dict(font=dict(size=12, color=INK_2), bgcolor='rgba(255,255,255,.9)', yshift=4))
    f.update_xaxes(range=[0, 10])
    st.plotly_chart(f, **FULL)


def chart_test_seeds(per_seed, ensemble, extra_line=None):
    f = legend_on(fig_base(190, '', 'Ganancia en 2019-10 (millones)'))
    f.update_layout(hovermode='closest')
    f.add_trace(go.Scatter(x=np.array(per_seed) / 1e6, y=[0] * len(per_seed), mode='markers', name='Cada semilla',
                           marker=dict(size=11, color=SERIES[0], opacity=.8, line=dict(color='#fff', width=1.5)),
                           hovertemplate='%{x:,.1f} M'))
    f.add_trace(go.Scatter(x=[np.mean(per_seed) / 1e6], y=[0], mode='markers', name='Promedio de las semillas',
                           marker=dict(size=16, color=NAVY_DARK, symbol='line-ns-open', line=dict(width=3)),
                           hovertemplate='%{x:,.1f} M'))
    if ensemble is not None:
        f.add_trace(go.Scatter(x=[ensemble / 1e6], y=[0], mode='markers', name='Ensamble (promedio de scores)',
                               marker=dict(size=14, color=SERIES[1], symbol='diamond', line=dict(color='#fff', width=1.5)),
                               hovertemplate='%{x:,.1f} M'))
    if extra_line:
        label, value = extra_line
        f.add_vline(x=value / 1e6, line=dict(color=MUTED, dash='dot', width=1.5), annotation_text=label)
    f.update_yaxes(visible=False)
    st.plotly_chart(f, **FULL)


def hp_table(c: dict):
    hp = c.get('hyperparameters', {})
    space = c.get('search', {}).get('spec', {}).get('space', {})
    rows = [{'Hiperparámetro': HP_NAMES.get(k, k), 'Valor': num(v, 4) if isinstance(v, float) else str(v),
             'Rango buscado': f'{space[k][0]} – {space[k][1]}' if k in space else ''} for k, v in hp.items()]
    rows.append({'Hiperparámetro': 'Árboles', 'Valor': num(c.get('num_rounds')), 'Rango buscado': 'early stopping'})
    rows.append({'Hiperparámetro': 'Undersampling (r)', 'Valor': num(c.get('r'), 2), 'Rango buscado': 'fijo'})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **FULL)


def section_production(name: str):
    pred = q('SELECT * FROM predictions WHERE strategy=? ORDER BY month', (name,))
    sec('En producción: con qué se entrenó cada mes')
    if pred.empty:
        txt('Sin predicciones registradas.')
        return
    f = fig_base(240, 'Semillas promediadas')
    f.add_trace(go.Bar(x=[mes(m) for m in pred.month], y=pred.n_seeds, marker_color=STRATS[name]['color'],
                       customdata=np.stack([[f'{mes(a)} a {mes(b)}' for a, b in zip(pred.train_first, pred.train_last)],
                                            [num(s / 60, 1) if s else 'ya guardados' for s in pred.train_seconds]], axis=-1),
                       hovertemplate='%{y} semillas · entrenada con %{customdata[0]} · %{customdata[1]} min'))
    f.update_xaxes(type='category')
    st.plotly_chart(f, **FULL)
    fb = pred[pred.fallback.notna()]
    bullets([f'Cada mes: los últimos 10 meses con clase (M−11 a M−2). El detalle de cada barra (meses y '
             f'minutos de entrenamiento) se muestra al posicionar el cursor.'] + ([f'Respaldo usado en: {", ".join(mes(m) for m in fb.month)}.']
                                                 if len(fb) else []))


def section_importance(name: str):
    pred = q('SELECT DISTINCT month FROM importance WHERE strategy=? ORDER BY month', (name,))
    sec('Variables más importantes')
    if pred.empty:
        txt('Sin modelos entrenados.')
        return
    m = st.selectbox('Mes', pred.month.tolist()[::-1], format_func=mes, key=f'imp_month_{name}')
    imp = q('SELECT * FROM importance WHERE strategy=? AND month=? ORDER BY position LIMIT 20', (name, int(m)))[::-1]
    f = fig_base(480, '', 'Ganancia de información (promedio de las semillas)')
    f.add_trace(go.Bar(y=imp.variable, x=imp.gain, orientation='h', marker_color=STRATS[name]['color'],
                       hovertemplate='%{x:,.0f}'))
    f.update_layout(hovermode='closest')
    st.plotly_chart(f, **FULL)


def model_s1(c: dict, trials: pd.DataFrame | None):
    cut, ch = c.get('cut', {}), c.get('model_choice')
    best = c.get('search', {}).get('best_trial')
    chosen = chosen_trial('base', c)
    sec('1 · Búsqueda de hiperparámetros (Optuna)')
    bullets([f'{c.get("search", {}).get("trials_done", "—")} intentos, 1 modelo por intento: entrena 2019-01 a 2019-08, '
             'mide AUC en 2019-09.',
             f'Mejor: intento {best} (AUC {num(c.get("search", {}).get("best_valid_auc"), 5)}).',
             (f'Elegido: intento {ch["chosen_trial"]}, el más rápido a menos de {num(ch["tolerance_auc"], 3)} del mejor.'
              if ch else 'Modelo vigente: el mejor intento. El próximo train aplica la regla del más rápido a menos de 0,003 del mejor.')])
    if trials is not None:
        chart_search_history(trials)
        marks = {'Mejor': ([best], HI_BEST, 'star')}
        if chosen != best:
            marks['Elegido'] = ([chosen], HI_CHOSEN, 'diamond')
        chart_speed_quality(trials, marks, ch['tolerance_auc'] if ch else 0.003)
        txt('Cada hiperparámetro contra el AUC (el rombo es el elegido):')
        chart_hp_effects(trials, chosen)
    sec('2 · Hiperparámetros del modelo')
    hp_table(c)
    curves = offline('base', 'curves')
    if curves and 'share' in c:
        sec('3 · Porcentaje a contactar')
        bullets([f'{len(cut.get("test_profit_per_seed", [])) or 20} semillas entrenadas con 2019-01 a 2019-08; curva de ganancia promedio en 2019-09.',
                 f'El máximo está en {pct(c["share"])} → ese es el porcentaje a contactar.'])
        chart_cut(curves['grid'], {'Validación 2019-09 (elige)': (curves['valid_mean'], SERIES[0], 'solid'),
                                   'Test 2019-10 (promedio de semillas)': (curves['test_mean'], SERIES[1], 'solid'),
                                   'Test 2019-10 (ensamble)': (curves['ensemble_test'], NAVY_DARK, 'dot')}, c['share'])
    if cut.get('test_profit_per_seed'):
        sec('4 · Test 2019-10 (mes no utilizado en ninguna decisión)')
        bullets([f'Promedio por semilla: {mill(cut["test_profit_mean"])} (desvío {mill(cut.get("test_profit_sd"))}).',
                 f'Ensamble de las {len(cut["test_profit_per_seed"])} semillas: {mill(cut.get("test_profit_ensemble"))}.',
                 f'AUC promedio: {num(cut.get("test_auc_mean"), 4)}.'])
        chart_test_seeds(cut['test_profit_per_seed'], cut.get('test_profit_ensemble'))


def model_s2(c: dict):
    s1 = catalog('base')
    sec('1 · Cómo se definió')
    bullets(['Copia la receta de la Base: mismas variables, modelo, árboles y porcentaje a contactar.',
             f'Entrenada una sola vez con {mes(c["train_months"][0])} a {mes(c["train_months"][-1])} '
             f'({num(c.get("train_rows"))} filas); nunca se reentrena.' if c.get('train_months') else 'Entrenada una vez.',
             '20 semillas; se promedian sus predicciones.',
             f'≈ {num((c.get("seconds_per_seed_10_months") or 0) / 60, 1)} min por semilla.',
             'No compite en el test de 2019-10: se entrenó con ese mes.'])
    if s1 and s1.get('hyperparameters') != c.get('hyperparameters'):
        st.warning('Sus hiperparámetros ya no coinciden con los de la Base: se vuelven a copiar en el próximo train.')
    sec('2 · Hiperparámetros del modelo (los de la Base)')
    hp_table(c)


def model_rolling(name: str, c: dict, trials: pd.DataFrame | None):
    """Completa: búsqueda → candidatos → rolling 2019-06 a 2019-09 → modelo y corte → test."""
    cands = c.get('candidates', [])
    choice, test = c.get('choice'), c.get('test')
    by_profit = (choice or {}).get('rule') == 'ganancia' or name == 'completa'
    n = 0
    if name in OWN_SEARCH or name in SEARCH_OF:
        n += 1
        srch = (c if name in OWN_SEARCH else catalog(SEARCH_OF[name])).get('search', {})
        spec = srch.get('spec', {})
        sec(f'{n} · Búsqueda de hiperparámetros (Optuna)')
        if not srch:
            txt('Pendiente: se corre en el próximo train.')
        else:
            tr = spec.get('train', [])
            data = f'entrena {mes(tr[0])} a {mes(tr[-1])}' if tr else 'entrena'
            bullets([f'{srch.get("trials_done", "—")} intentos, 1 modelo por intento: {data}, mide AUC en 2019-09.',
                     f'Mejor: intento {srch.get("best_trial")} (AUC {num(srch.get("best_valid_auc"), 5)}).'])
            if trials is not None:
                chart_search_history(trials)
    n += 1
    source = ('de la búsqueda' if name in OWN_SEARCH or name in SEARCH_OF else
              f'de la búsqueda de la {short_name("base")}')
    sec(f'{n} · Candidatos ({source})')
    bullets(['Intentos a menos de 0,003 de AUC del mejor que ningún otro supera en AUC y en velocidad a la vez.',
             (f'{len(cands)} candidatos: ' + ', '.join(f'{x["trial"]} ({num(x["search_seconds"])} s)' for x in cands) + '.')
             if cands else 'Pendiente.'])
    if trials is not None and cands:
        marks = {'Candidatos': ([x['trial'] for x in cands], SERIES[0], 'circle')}
        if choice:
            marks['Ganador'] = ([choice['winner_trial']], HI_CHOSEN, 'diamond')
        chart_speed_quality(trials, marks, 0.003)
    n += 1
    sec(f'{n} · Rolling 2019-06 a 2019-09')
    if not choice:
        folder = STORE / 'offline' / name / 'rolling'
        n_seeds = 2 if SETTINGS.quick_test else 20
        done = len(list(folder.glob('*/t*_s*.npy'))) if folder.exists() else 0
        total = len(cands) * 4 * n_seeds
        if total:
            bullets([f'Cada candidato, {n_seeds} semillas, en 4 meses: {total} modelos.', f'Hechos: {done} de {total}.'])
            st.progress(done / total, text=f'{done} de {total} modelos')
        else:
            txt('Pendiente: primero la búsqueda y los candidatos.')
        return
    table = pd.DataFrame(choice['table'])
    has_profit = 'profit_mean' in table.columns
    f = legend_on(fig_base(280, 'AUC del ensamble (BAJA+2)', 'Mes'))
    for i, r in table.iterrows():
        months_ = sorted(r.auc_by_month)
        win = r.trial == choice['winner_trial']
        f.add_trace(go.Scatter(x=[mes(int(m)) for m in months_], y=[r.auc_by_month[m] for m in months_],
                               mode='lines+markers', name=f'intento {r.trial}' + (' (ganador)' if win else ''),
                               line=dict(width=3 if win else 1.5, color=HI_CHOSEN if win else SERIES[0]),
                               opacity=1 if win else .55, hovertemplate='%{y:.5f}'))
    f.update_xaxes(type='category')
    st.plotly_chart(f, **FULL)
    if has_profit:
        f = legend_on(fig_base(280, 'Ganancia (millones)', f'Mes (promedio de {choice.get("rolling_seeds", 20)} semillas)'))
        for i, r in table.iterrows():
            months_ = sorted(r.profit_by_month)
            win = r.trial == choice['winner_trial']
            f.add_trace(go.Scatter(x=[mes(int(m)) for m in months_], y=[r.profit_by_month[m] / 1e6 for m in months_],
                                   mode='lines+markers', name=f'intento {r.trial}' + (' (ganador)' if win else ''),
                                   line=dict(width=3 if win else 1.5, color=HI_CHOSEN if win else SERIES[0]),
                                   opacity=1 if win else .55, hovertemplate='%{y:,.1f} M'))
        f.update_xaxes(type='category')
        st.plotly_chart(f, **FULL)
    if by_profit:
        rule = [f'Gana el de mayor ganancia promedio por mes ({choice.get("rolling_seeds", 20)} semillas, cada uno en su '
                f'porcentaje), entre los que no '
                f'quedan peor en AUC que el mejor por más que la variación entre semillas ({num(choice["tolerance_auc"], 5)}).']
    else:
        rule = [f'Gana el de mayor AUC promedio; uno más rápido gana si queda a menos de la variación entre semillas '
                f'({num(choice["tolerance_auc"], 5)}).']
    bullets([f'Cada candidato se entrena con {choice.get("rolling_seeds", 20)} semillas en cada uno de los 4 meses '
             f'({len(table)} candidatos: {len(table) * 4 * choice.get("rolling_seeds", 20)} modelos).'] + rule
            + [f'Ganador: intento {choice["winner_trial"]}.', 'Se informan las dos medidas: ganancia y AUC.'])
    cols = {'Intento': table.trial}
    if has_profit:
        cols['Ganancia por mes (promedio)'] = [mill(x) for x in table.profit_mean]
        cols['A su %'] = [pct(x) for x in table.profit_share]
    cols.update({'AUC promedio (4 meses)': [num(x, 5) for x in table.auc_mean],
                 'Desvío del AUC entre semillas': [num(x, 5) for x in table.auc_seed_sd],
                 'Segundos por semilla': [num(x) for x in table.seconds_per_seed],
                 'Ganador': ['✓' if t == choice['winner_trial'] else '' for t in table.trial]})
    st.dataframe(pd.DataFrame(cols), hide_index=True, **FULL)
    n += 1
    sec(f'{n} · Hiperparámetros del modelo')
    hp_table(c)
    rc = offline(name, 'rolling_curves')
    if rc:
        n += 1
        sec(f'{n} · Porcentaje a contactar (promedio de los 4 meses)')
        per_month = rc['by_trial'].get(str(choice['winner_trial']), {})
        curves = {f'{mes(int(m))}': (v, SERIES[0], 'dot') for m, v in sorted(per_month.items())}
        curves['Promedio de los 4 meses (elige)'] = (choice['profit_curve_mean'], NAVY_DARK, 'solid')
        bullets([f'El máximo del promedio está en {pct(c["share"])} → ese es el porcentaje a contactar.',
                 'Mejor porcentaje de cada mes: ' + ', '.join(f'{mes(int(m))} {pct(v["best_share"])}'
                                                             for m, v in sorted(choice['by_month'].items())) + '.'])
        chart_cut(rc['grid'], curves, c['share'])
    if test:
        n += 1
        sec(f'{n} · Test 2019-10 (comparación con la {short_name("base")})')
        s1_mean = catalog('base').get('cut', {}).get('test_profit_mean')
        bullets([f'{len(test.get("test_profit_per_seed", []))} semillas entrenadas con 2019-01 a 2019-09, aplicadas a 2019-10.',
                 f'Promedio por semilla: {mill(test["test_profit_mean"])}; ensamble: {mill(test.get("test_profit_ensemble"))}.',
                 f'AUC promedio: {num(test.get("test_auc_mean"), 4)}.',
                 f'La {short_name("base")}, en las mismas condiciones: {mill(s1_mean)} por semilla.' if s1_mean
                 else f'Sin test de la {short_name("base")} disponible.']
                + ([f'Modelo sin las {test["excluded_columns"]} columnas que dependen de las variables rotas de 2019-10.']
                   if test.get('excluded_columns') else []))
        chart_test_seeds(test['test_profit_per_seed'], test.get('test_profit_ensemble'),
                         (f'{short_name("base")} (promedio)', s1_mean) if s1_mean else None)


def strategy_status(name: str, c: dict) -> tuple[str, str, list[str]]:
    """(estado, color, pendientes) de la definición offline de una estrategia."""
    if not c:
        return 'Sin definir', STATUS['grave'], ['Correr `main.py train`.']
    pend = []
    if name == 'base':
        if 'model_choice' not in c:
            pend.append('Próximo train: pasar al intento más rápido a menos de 0,003 del mejor y recalcular corte y test.')
        if 'share' not in c:
            pend.append('Falta el corte y el test.')
    elif name == 'fallback':
        s1 = catalog('base')
        if s1.get('hyperparameters') != c.get('hyperparameters') or 'model_choice' not in s1:
            pend.append('Próximo train: copiar el modelo nuevo de la Base y entrenar 20 semillas.')
    elif name in ROLLING:
        if name in OWN_SEARCH and 'search' not in c:
            pend.append('Próximo train: búsqueda de hiperparámetros propia (Optuna).')
        if 'choice' not in c:
            pend.append('Próximo train: elegir candidatos, rolling 2019-06 a 2019-09, modelo y corte, y test en 2019-10.')
        elif 'test' not in c:
            pend.append('Falta el test de 2019-10.')
    return ('Definida' if not pend else 'Definida con pendientes' if 'share' in c else 'En definición',
            '#1e6b52' if not pend else STATUS['aviso'], pend)


@st.fragment(run_every=10)
def tab_model():
    purpose('Para auditar el modelo de cada estrategia: cómo se eligió con datos de 2019 y con qué se entrena cada mes.')
    name = st.radio('Estrategia', list(STRATS), format_func=lambda n: STRATS[n]['title'], horizontal=True,
                    key='model_strategy', label_visibility='collapsed')
    c = catalog(name)
    state, color, pend = strategy_status(name, c)
    trials = trials_of(name)
    chosen = chosen_trial(name, c) if c else None
    test = (c.get('cut', {}).get('test_profit_mean') if name == 'base' else
            c.get('test', {}).get('test_profit_mean') if name in ROLLING else None)
    kpis([
        ('Estado', state, f'{len(pend)} pendiente(s)' if pend else 'todo calculado', color),
        ('Modelo', f'intento {chosen}' if chosen is not None else ('el de la Base' if name == 'fallback' else '—'),
         f'{num(c.get("num_rounds"))} árboles' if c.get('num_rounds') else 'pendiente de definición', NAVY),
        ('% a contactar', pct(c.get('share')) if c.get('share') else '—', 'de los clientes, cada mes', SERIES[0]),
        ('Test 2019-10', mill(test) if test else ('no compite' if name == 'fallback' else '—'),
         'ganancia promedio por semilla', SERIES[0]),
    ])
    if pend:
        bullets([f'<b>Pendiente:</b> {p}' for p in pend])
    if name == 'base':
        model_s1(c, trials)
    elif name == 'fallback':
        model_s2(c)
    elif name in ROLLING:
        model_rolling(name, c, trials)
    else:
        sec('Definición')
        st.json(c, expanded=False)
    section_production(name)
    section_importance(name)


# ---------- Metodología ----------

DAG_STEPS = [   # (número, nombre del paso para el usuario, nombre en el código, descripción)
    ('1', 'Lectura del archivo', 'leer_archivo',
     'Valida el archivo antes de procesarlo: que el nombre indique el mes, que sea el único archivo de ese mes, que no '
     'se haya procesado, que estén los dos meses anteriores y que no haya meses posteriores. Controla el encabezado y '
     'el separador, aparta las filas mal formadas y los números de cliente inválidos, y se queda con las filas de ese '
     'mes y una fila por cliente.'),
    ('2', 'Control de columnas', 'chequear_columnas',
     'Compara las columnas con las de 2019: las que faltan se crean vacías, las que sobran se ignoran, los valores que '
     'no son números quedan vacíos y se buscan columnas con los nombres intercambiados.'),
    ('3', 'Control de contenido', 'chequear_contenido',
     'Busca variables rotas, variables con muchos más vacíos que en 2019 y variables que cambiaron fuerte contra 2019 '
     '(PSI). Solo informa: los arreglos se hacen en el paso 8.'),
    ('4', 'Incorporación a la historia', 'agregar_a_historia',
     'Incorpora el mes a la historia, donde queda disponible para los lags de los meses siguientes.'),
    ('5', 'Cálculo de clases', 'calcular_clases',
     'Con el mes nuevo, M−2 tiene su clase completa (se conoce qué clientes se dieron de baja).'),
    ('6', 'Medición de resultados reales', 'medir_meses_con_clase',
     'Ganancia y AUC reales de lo que cada estrategia predijo para M−2.'),
    ('7', 'Elección de la principal', 'elegir_principal',
     f'Con la ganancia real de los últimos {SETTINGS.switch_months} meses medidos (incluido M−2), decide qué estrategia '
     f'es la principal del mes: entre las que tienen ganancia medida en esos meses, la de mayor promedio; para '
     f'desplazar a la {short_name(SETTINGS.champion)} debe superarla por más de '
     f'{num(SETTINGS.switch_margin_per_month / 1e6)} M por mes. Si ninguna tiene los {SETTINGS.switch_months} meses, la '
     f'{short_name(SETTINGS.champion)}. Ordena los pasos siguientes según esa decisión.'),
    ('8', 'Cálculo de variables', 'variables_del_mes',
     'Prepara las variables del mes: arregla las rotas (valor del mes anterior), agrega el percentil del mes de las '
     'variables en pesos y calcula lags y deltas con M−1 y M−2.'),
    ('9', 'Salida provisoria con la Fallback', 'estrategia_fallback',
     'La Fallback predice el mes con su modelo de 2019, sin entrenar (alrededor de un minuto), y escribe '
     'output/churn_AAAAMM.csv. Desde aquí siempre hay una salida válida.'),
    ('10', 'Predicción de la principal', 'estrategia_<principal>',
     'La principal se reentrena con los últimos 10 meses con clase, con todas las semillas que entran en el tiempo, '
     'predice el mes y marca enviar = 1 para su porcentaje de clientes. Corre en un proceso aparte: si llega al '
     'límite de tiempo o se queda sin memoria, se detiene y la salida queda la de la Fallback.'),
    ('11', 'Generación de la salida', 'escribir_salida',
     'Reemplaza la salida provisoria con la lista de la principal, si terminó. Aquí termina el tiempo límite de 15 '
     'minutos.'),
    ('12', 'Cierre del mes', 'cerrar_mes',
     'Registra el archivo como procesado y controla que la salida se haya entregado en 15 minutos. El mes termina '
     'aquí y se puede procesar el siguiente.'),
    ('Opcional', 'Estrategias de comparación', 'comparar',
     'A pedido, con el botón «Comparar estrategias» del mes procesado: la estrategia que no fue '
     'principal (y la principal, si no terminó) entrena 3 semillas en un proceso aparte, con un límite de '
     f'{SETTINGS.comparison_limit_minutes:g} minutos por estrategia. No modifica la salida; su ganancia real se mide '
     'dos meses después y alimenta la elección de la principal.'),
]

DAG_DOT = r"""digraph {
  rankdir=TB; newrank=true; nodesep=0.3; ranksep=0.5;
  node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="#9aa3b2", fontname="Arial", fontsize=14, margin="0.16,0.08"];
  edge [color="#6b7587", arrowsize=0.8];
  subgraph cluster_a { label="A. Validación, historia, medición y elección de la principal (dentro del límite de 15 min)"; labeljust=l; labelloc=b; fontname="Arial"; fontsize=13; fontcolor="#6b7587"; color="#e1e4e9"; style=rounded;
    { rank=same; f [label="input/\nAAAAMM.csv", shape=note, fillcolor="#eef3f9"];
      s1 [label="1. Lectura\ndel archivo"]; s2 [label="2. Control\nde columnas"]; s3 [label="3. Control\nde contenido"];
      s4 [label="4. Incorporación\na la historia"]; s5 [label="5. Cálculo\nde clases"]; s6 [label="6. Medición de\nresultados reales"];
      s7 [label="7. Elección de\nla principal", fillcolor="#e6effa"]; } }
  subgraph cluster_b { label="B. Predicción (dentro del límite de 15 min)"; labeljust=l; labelloc=b; fontname="Arial"; fontsize=13; fontcolor="#6b7587"; color="#e1e4e9"; style=rounded;
    { rank=same; s8 [label="8. Cálculo\nde variables"]; s9 [label="9. Salida provisoria\ncon la Fallback", fillcolor="#fbf1dc"];
      s10 [label="10. Predicción\nde la principal", fillcolor="#e6effa"];
      s11 [label="11. Generación de la salida\n(fin del tiempo límite)", fillcolor="#fbf1dc"]; } }
  subgraph cluster_c { label="C. Cierre del mes y comparación opcional (fuera del límite)"; labeljust=l; labelloc=b; fontname="Arial"; fontsize=13; fontcolor="#6b7587"; color="#e1e4e9"; style=rounded;
    { rank=same; s12 [label="12. Cierre del mes"]; s13 [label="Estrategias de comparación\n(opcional, a pedido)", style="rounded,dashed"]; } }
  f -> s1 -> s2 -> s3 -> s4 -> s5 -> s6 -> s7;
  s5 -> s8; s7 -> s10; s8 -> s9 -> s10 -> s11 -> s12; s12 -> s13 [style=dashed];
}"""

# Las estrategias, para la tabla de Metodología: (variables, elige el modelo, elige el % con, se reentrena)
METHOD_ROWS = {
    'base': ('las originales; pesos → percentil del mes; lags y deltas (760)',
                'el más rápido a menos de 0,003 de AUC del mejor de la búsqueda (2019-09)', '2019-09', 'cada mes'),
    'completa': ('las de la Base + las variables en pesos en valor nominal (≈ 1.125); sin las rotas del mes a predecir',
                 'mayor ganancia en 2019-06 a 2019-09, con el AUC como control', 'promedio de 2019-06 a 2019-09',
                 'cada mes'),
    'fallback': ('las de la Base', 'el de la Base', 'el de la Base', 'nunca (modelo de 2019)'),
}


def role_of(name: str) -> str:
    n, margin = SETTINGS.switch_months, num(SETTINGS.switch_margin_per_month / 1e6)
    if name == SETTINGS.champion:
        return (f'principal, salvo que la {short_name(SETTINGS.challenger)} le gane por más de {margin} M por mes en los '
                f'últimos {n} meses medidos')
    if name == SETTINGS.challenger:
        return (f'principal si le gana a la {short_name(SETTINGS.champion)} por más de {margin} M por mes en los '
                f'últimos {n} meses medidos; si no, comparación')
    if name == 'fallback':
        return ('escribe primero una salida provisoria, que queda si la principal falla, se queda sin memoria o no '
                'termina a tiempo; referencia')
    return 'comparación'


def test_profit(name: str):
    c = catalog(name)
    return c.get('cut', {}).get('test_profit_mean') if name == 'base' else c.get('test', {}).get('test_profit_mean')


def tab_method():
    purpose('Cómo funciona el pipeline: los pasos de cada mes y qué datos se usan para qué.')
    sec('Cómo se procesa un mes')
    st.graphviz_chart(DAG_DOT, **FULL)
    st.markdown('<table class="tbl"><thead><tr><th>Paso</th><th>Descripción</th><th>Nombre en el código</th></tr>'
                '</thead><tbody>'
                + ''.join(f'<tr><td style="white-space:nowrap"><b>{n}. {html.escape(name)}</b></td>'
                          f'<td>{html.escape(what)}</td><td><code>{html.escape(code)}</code></td></tr>'
                          for n, name, code, what in DAG_STEPS)
                + '</tbody></table>', unsafe_allow_html=True)
    txt('El paso 8 no depende de los pasos 6 y 7: necesita solo el paso 5.')
    sec('Qué mes se usa para qué')
    bullets(['La clase de un mes depende de los dos siguientes: cuando llega el mes M, recién M−2 tiene clase completa.',
             'Por eso la ganancia real de cada predicción se mide dos meses después.',
             'Las estrategias se definieron solo con datos de 2019.'])
    chart_month_usage()
    sec('Las estrategias')
    rows = [(n, *METHOD_ROWS[n], role_of(n)) for n in STRATS if n in METHOD_ROWS]
    st.markdown('<table class="tbl"><thead><tr><th>Estrategia</th><th>Variables</th>'
                '<th>Elige el modelo</th><th>Elige el % a contactar con</th><th>Se reentrena</th><th>Rol</th></tr></thead><tbody>'
                + ''.join(f'<tr><td><b>{short_name(r[0])}</b></td>' + ''.join(f'<td>{x}</td>' for x in r[1:]) + '</tr>'
                          for r in rows) + '</tbody></table>', unsafe_allow_html=True)
    tests = [(n, test_profit(n)) for n in STRATS if n != 'fallback']
    tests = [(n, v) for n, v in tests if v]
    items = []
    if tests:
        items.append(f'La {short_name(SETTINGS.champion)} es la principal por defecto: tuvo la mayor ganancia en el test '
                     'de 2019-10, un mes que no se usó en ninguna otra decisión. Ganancia promedio por semilla: '
                     + '; '.join(f'{short_name(n)} {mill(v)}' for n, v in tests) + '.')
    items.append(f'Cada mes, la principal se elige con la ganancia real de los últimos {SETTINGS.switch_months} meses '
                 f'medidos (ver el diagrama en la pestaña Estrategias). El umbral de '
                 f'{num(SETTINGS.switch_margin_per_month / 1e6)} M por mes es lo que se mueve la ganancia de un mes solo '
                 'por cambiar las semillas: una ventaja menor puede ser azar.')
    items += ['La Completa usa la búsqueda de hiperparámetros y el rolling hechos con sus mismas variables; la '
              'búsqueda valida en 2019-09, que no tiene variables rotas.',
              'Variables rotas en la Completa: si el mes a predecir tiene variables rotas (un solo valor para todos '
              'los clientes), su modelo de ese mes se entrena y predice sin esas variables ni sus deltas, y conserva '
              'sus valores de los meses anteriores. En los meses de entrenamiento, una variable rota sigue con el '
              'valor del mes anterior, como en las demás.',
              'La Fallback escribe una salida provisoria antes de que empiece la principal: si la principal falla, se '
              'queda sin memoria o no termina a tiempo, esa es la salida. También muestra con datos cuánto aporta '
              'reentrenar cada mes.']
    bullets(items)
    sec('Qué decide cada chequeo')
    checks = [('Nombre inválido, más de un archivo para el mismo mes, archivo ya procesado, faltan meses anteriores '
               'o hay meses posteriores', 'stop', 'El mes no se procesa.'),
              ('Archivo vacío, sin encabezado o con un separador distinto de la coma', 'stop', 'El mes no se procesa.'),
              ('Falta numero_de_cliente o foto_mes, o ninguna fila corresponde al mes', 'stop', 'El mes no se procesa.'),
              ('Filas con una cantidad de campos distinta del encabezado', 'grave',
               'Se apartan en store/cuarentena/AAAAMM_lineas.csv y el mes continúa sin ellas. Con más del 1 % de '
               'filas así, el mes no se procesa.'),
              ('El nombre del archivo no tiene el formato AAAAMM.csv', 'aviso', 'Se toma el mes del nombre.'),
              ('El archivo trae filas de otros meses', 'aviso', 'Se usan solo las filas del mes.'),
              ('foto_mes con otro formato de fecha', 'aviso', 'Se convierte a AAAAMM.'),
              ('Número de cliente inválido (vacío, texto, con decimales, no positivo)', 'grave',
               'La fila se aparta en store/cuarentena/AAAAMM.csv con su motivo y el mes continúa sin ella.'),
              ('Número de cliente en notación científica', 'aviso',
               'Se convierte a entero; se informa cuántos no estaban el mes anterior.'),
              ('Clientes repetidos', 'aviso', 'Se conserva la primera fila.'),
              ('Falta una columna', 'aviso', 'Se crea vacía. Critical si es de las 20 más importantes.'),
              ('Sobra una columna', 'aviso', 'Se ignora.'),
              ('Nombre de columna con otras mayúsculas o espacios', 'aviso', 'Se asocia a la columna correspondiente.'),
              ('Columna repetida en el encabezado', 'aviso', 'Se usa la primera.'),
              ('Valores no numéricos, o con decimales en columnas enteras', 'aviso', 'Se tratan como vacíos.'),
              ('Columnas con los nombres intercambiados', 'aviso',
               'Se informa; no se corrige. Critical si es de las 20 más importantes.'),
              ('Variable rota', 'aviso', 'Cada cliente recibe su valor del mes anterior; la Completa además entrena '
                                         'el modelo del mes sin ella ni sus deltas. Critical si es de las 20 más importantes.'),
              ('Faltantes inesperados', 'aviso', 'El proceso continúa; el modelo trata los valores vacíos.'),
              ('Cambio fuerte de distribución', 'aviso',
               'El proceso continúa; las variables en pesos se usan también como percentil del mes, que no depende de '
               'la inflación.'),
              ('La principal entrena menos semillas que el mínimo previsto', 'aviso', 'Se predice con las semillas entrenadas.'),
              ('La principal falla, se queda sin memoria, llega al límite de tiempo o no entrena ninguna semilla',
               'grave', 'Se detiene; la salida queda la de la Fallback, escrita antes de empezar la principal.'),
              ('La ejecución se detiene a mano o su proceso termina de forma inesperada', 'grave',
               'El mes queda sin procesar; se puede reprocesar o deshacer.'),
              (f'Salida después de {SETTINGS.time_limit_minutes:g} minutos', 'grave', 'Se registra la alerta.')]
    st.markdown('<table class="tbl"><thead><tr><th>Condición</th><th>Resultado</th><th>Acción</th></tr></thead>'
                '<tbody>' + ''.join(f'<tr><td>{a}</td><td style="white-space:nowrap;color:{RESULT[b][0]};font-weight:700">'
                                    f'{RESULT[b][1]}</td><td>{c}</td></tr>' for a, b, c in checks)
                + '</tbody></table>', unsafe_allow_html=True)


def chart_month_usage():
    """Línea de tiempo: para qué se usa cada mes (2019 offline, prueba, y un mes de producción de ejemplo)."""
    months = [add_months(201901, k) for k in range(18)]       # 2019-01 … 2020-06
    idx = {m: i for i, m in enumerate(months)}
    C_OFF, C_TEST, C_PROD = SERIES[0], SERIES[1], SERIES[2]
    rows = [  # (fila, desde, hasta, color, grupo)
        ('Optuna entrena (Base y Completa)', 201901, 201908, C_OFF, 'Definir (solo 2019)'),
        ('Optuna valida · la Base elige modelo y %', 201909, 201909, C_OFF, 'Definir (solo 2019)'),
        ('Rolling · la Completa elige modelo y %', 201906, 201909, C_OFF, 'Definir (solo 2019)'),
        ('La Fallback entrena (una vez)', 201901, 201910, C_OFF, 'Definir (solo 2019)'),
        ('Test 2019-10 → principal por defecto', 201910, 201910, C_TEST, 'Probar'),
        ('Meses de prueba 2019', 201911, 201912, C_TEST, 'Probar'),
        ('2020-06: entrenamiento', 201907, 202004, C_PROD, 'Producción (ejemplo: 2020-06)'),
        ('2020-06: predicción', 202006, 202006, C_PROD, 'Producción (ejemplo: 2020-06)'),
        ('2020-06: medición de la ganancia real de M−2', 202004, 202004, C_PROD, 'Producción (ejemplo: 2020-06)'),
    ]
    f = fig_base(380, '', '')
    shown = set()
    for label, a, b, color, group in rows[::-1]:
        f.add_trace(go.Bar(y=[label], x=[idx[b] - idx[a] + 1], base=[idx[a] - 0.5], orientation='h',
                           marker=dict(color=color), width=0.6, name=group, legendgroup=group,
                           showlegend=group not in shown,
                           hovertemplate=f'{label}: {mes(a)}' + (f' a {mes(b)}' if b != a else '') + '<extra></extra>'))
        shown.add(group)
    f.update_xaxes(tickvals=list(range(len(months))), ticktext=[mes(m) for m in months], tickangle=-45,
                   range=[-0.7, len(months) - 0.3])
    f.update_layout(hovermode='closest', barmode='overlay')
    legend_on(f)
    st.plotly_chart(f, **FULL)


with tabs[0]:
    tab_execution()
    undo_section()
with tabs[1]:
    tab_quality()
with tabs[2]:
    tab_strategies()
with tabs[3]:
    tab_results()
with tabs[4]:
    tab_model()
with tabs[5]:
    tab_method()
