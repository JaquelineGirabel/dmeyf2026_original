"""Reporte de seguimiento del pipeline (Streamlit). Lee store/; no calcula modelos ni toca datos. Lo único que hace
es lanzar `main.py run <archivo>` cuando se pide procesar un mes desde la pestaña Ejecución.

Se abre con `python main.py dashboard` (o solo, al correr `main.py run` o `main.py train`). Se actualiza solo:
la pestaña Ejecución cada 2 segundos, el resto cada 10, así el resultado de un mes aparece al terminar la corrida.

Qué se sabe en el día (sin clase): cuántos clientes se contactan, alertas de datos, drift, coincidencia entre
estrategias. Qué se sabe dos meses después (con clase): ganancia y AUC reales, curva de ganancia.
"""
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

SETTINGS = load_settings()
STORE = SETTINGS.store_path
DB = STORE / 'pipeline.sqlite'

# ---------- paleta (validada: scripts de dataviz, modo claro) ----------
NAVY, NAVY_DARK = '#1f3a5f', '#14213d'
INK, INK_2, MUTED = '#1b2430', '#4a5466', '#6b7587'
GRID, AXIS, BORDER = '#eef0f3', '#cfd4db', '#e1e4e9'
GOLD = '#e0b04a'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a']        # una por estrategia, en el orden de config (nunca se recicla)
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


def strategies_info() -> dict:
    try:
        from strategies import all_strategies
        reg = all_strategies()
    except Exception:
        reg = {}
    out = {}
    for i, name in enumerate(SETTINGS.strategies):
        cls = reg.get(name)
        out[name] = {'title': getattr(cls, 'title', name), 'description': getattr(cls, 'description', ''),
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
                    f'{" (elegida)" if i["champion"] else ""}</span>' for i in STRATS.values())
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
    return strategy.split('_')[0].upper()


ELEGIDA = short_name(SETTINGS.champion)

# ---------- chequeos de un mes (los usan Ejecución y Calidad de datos) ----------
# (nombre, paso que lo hace, alertas que puede dar, qué mira)
CHECKS = [
    ('Archivo', 'leer_archivo', ['varios_meses', 'clientes_repetidos'],
     'nombre, que no esté procesado, que estén los 2 meses anteriores, que traiga ese mes, clientes repetidos'),
    ('Columnas', 'chequear_columnas', ['columnas_faltantes', 'columnas_sobrantes', 'valores_no_numericos'],
     'que estén las columnas de 2019 y que los valores sean números'),
    ('Variables rotas', 'chequear_contenido', ['variables_rotas'],
     'variables con un solo valor para todos los clientes'),
    ('Faltantes inesperados', 'chequear_contenido', ['faltantes_inesperados'],
     'variables con 10 puntos más de vacíos que el máximo de 2019'),
    ('Cambio de distribución', 'chequear_contenido', ['drift_psi'],
     'variables que cambiaron fuerte contra 2019 (PSI > 0,25)'),
]
DECISION = {
    'varios_meses': 'Se usan solo las filas del mes del archivo.',
    'clientes_repetidos': 'Se queda la primera fila de cada cliente.',
    'columnas_faltantes': 'Se crean vacías; el proceso continúa.',
    'columnas_sobrantes': 'Se ignoran.',
    'valores_no_numericos': 'Esos valores quedan vacíos.',
    'variables_rotas': 'Cada cliente recibe su valor del mes anterior.',
    'faltantes_inesperados': 'El proceso continúa; el modelo trata el valor vacío como una categoría más.',
    'drift_psi': 'El proceso continúa; las variables en pesos se transforman en percentiles del mes y la elegida se reentrena con meses '
                 'recientes.',
    'tiempo': 'Se predijo con las semillas que entraron.',
    'salida': 'La salida la escribió S2 (respaldo).',
}
RESULT = {'ok': ('#1e6b52', '✓ Passed'), 'aviso': (STATUS['aviso'], '⚠ Warning'),
          'grave': (STATUS['grave'], '✗ Critical'), 'stop': (STATUS['grave'], '✗ Blocked'),
          'none': ('#9aa3b2', '— Not run'), 'running': ('#2a78d6', '… Running')}


def shorten(msg: str, n: int = 170) -> str:
    msg = msg.split('. Las mayores')[0]
    if len(msg) <= n:
        return msg
    return msg[:n].rsplit(',', 1)[0] + '… (detalle en Calidad de datos)'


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
            msg = stop.message.iloc[0].replace('Corrida detenida: ', '') if len(stop) else 'error en el paso'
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
PHASES = {
    'leer_archivo': 'Validación del archivo', 'chequear_columnas': 'Validación de columnas',
    'chequear_contenido': 'Validación del contenido (variables rotas, faltantes, distribución)',
    'agregar_a_historia': 'Incorporación del mes a la historia', 'calcular_clases': 'Actualización de clases',
    'medir_meses_con_clase': 'Medición de la ganancia real de M−2',
    'variables_del_mes': 'Cálculo de variables del mes', 'escribir_salida': 'Generación de la salida',
    'cerrar_mes': 'Cierre del mes',
}


def phase_text(step: str) -> str:
    if step in PHASES:
        return PHASES[step]
    name = step.replace('estrategia_', '')
    if name == SETTINGS.champion:
        return f'Entrenamiento y predicción de la estrategia elegida ({short_name(name)})'
    return f'Salida entregada. Comparación: entrenamiento y predicción de {short_name(name)}'


def input_files() -> dict:
    """{mes: archivo} de input/ (los nombres que no son <yyyymm>.csv quedan con mes None)."""
    out = {}
    for p in sorted(SETTINGS.input_path.glob('*.csv')):
        stem = p.stem
        ok = len(stem) == 6 and stem.isdigit() and 1 <= int(stem) % 100 <= 12
        out[int(stem) if ok else p.name] = p
    return out


def history_months() -> list[int]:
    return sorted(int(p.stem) for p in (STORE / 'historia' / 'crudo').glob('*.parquet') if p.stem.isdigit())


def precheck(m) -> str | None:
    """Lo que se puede saber sin correr: por qué un mes nuevo no se puede procesar todavía."""
    if not isinstance(m, int):
        return f'El nombre "{m}" no es <yyyymm>.csv: no se puede procesar.'
    hist = history_months()
    later = [x for x in hist if x > m]
    if later:
        return (f'La historia ya tiene meses posteriores ({", ".join(mes(x) for x in later)}): no se reescribe el '
                'pasado.')
    missing = [add_months(m, -k) for k in (2, 1) if add_months(m, -k) not in hist]
    if missing:
        return (f'Faltan los meses anteriores {", ".join(mes(x) for x in missing)}: deben procesarse antes, en '
                'orden (sin ellos no se pueden calcular lags ni clases).')
    return None


def launch(path: Path):
    log_file = open(STORE / 'logs' / 'dashboard_corridas.log', 'a')
    subprocess.Popen([sys.executable, str(ROOT / 'main.py'), 'run', str(path), '--sin-dashboard'], cwd=str(ROOT),
                     stdout=log_file, stderr=subprocess.STDOUT, env=os.environ.copy(), start_new_session=True)
    st.session_state['launched_at'] = time.time()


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
    detail = (f' — {cur.message.iloc[0]}' if len(cur) and isinstance(cur.message.iloc[0], str) else '')
    st.info(f'Se están definiendo las estrategias (train, offline, sin límite de tiempo): paso {n_done + 1} de '
            f'{len(steps)}, {cur.step.iloc[0] if len(cur) else ""}{detail}')
    optuna_db = STORE / 'offline' / 's1_us10' / 'optuna.db'
    if len(cur) and cur.step.iloc[0] == 's1_buscar_hiperparametros' and optuna_db.exists():
        try:
            con = sqlite3.connect(f'file:{optuna_db.as_posix()}?mode=ro', uri=True, timeout=5)
            n = con.execute("SELECT count(*) FROM trials WHERE state='COMPLETE'").fetchone()[0]
            con.close()
            st.progress(min(n / 100, 1.0), text=f'Optuna: {n} intentos terminados')
        except Exception:
            pass


@st.fragment(run_every=2)
def tab_execution():
    purpose('Procesamiento de los meses de input/: estado de cada mes, resultado de los chequeos de datos y '
            'estrategia que generó la salida.')
    runs = q("SELECT * FROM runs WHERE flow='run' ORDER BY run_id")
    runs_all = q('SELECT * FROM runs ORDER BY run_id')
    if runs_all.empty:
        st.info('No hay ejecuciones registradas. Ejecutar `python main.py setup` y `python main.py train`.')
        return
    train_banner(runs_all)
    files = input_files()
    months = sorted(set(files) | set(int(m) for m in runs.month.dropna()), key=lambda x: (0, x, '') if isinstance(x, int) else (1, 0, x))

    # 1. estado de cada mes
    sec('Meses')
    chips = []
    for m in months:
        state, _ = month_state(runs, m)
        c, icon, lab = {'ok': ('#1e6b52', '✓', 'procesado'), 'fallido': (STATUS['grave'], '✗', 'falló'),
                        'en_curso': ('#2a78d6', '⟳', 'procesando'), 'pendiente': ('#9aa3b2', '○', 'sin procesar')}[state]
        name = mes(m) if isinstance(m, int) else m
        chips.append(f'<span class="chip" style="--c:{c}" title="{lab}"><b>{icon}</b> {name}</span>')
    st.markdown(f'<div class="chips">{"".join(chips)}</div>'
                '<div class="txt">✓ procesado · ✗ el último intento falló (Blocked o Error) · ⟳ procesando (Running) · '
                '○ en input/, sin procesar</div>',
                unsafe_allow_html=True)

    # 2. elegir un mes de input/
    sec('Elegir un mes')
    options = list(files)
    if not options:
        txt(f'No hay archivos en {SETTINGS.input_path}.')
        return
    if 'exec_month' not in st.session_state:
        pending = [m for m in options if month_state(runs, m)[0] != 'ok']
        st.session_state['exec_month'] = pending[0] if pending else options[-1]
    m = st.selectbox('Mes de input/', options, key='exec_month',
                     format_func=lambda x: mes(x) if isinstance(x, int) else str(x), label_visibility='collapsed')
    state, run = month_state(runs, m)
    busy = runs_all[runs_all.status == 'en_curso']
    launched = time.time() - st.session_state.get('launched_at', 0) < 8
    name = mes(m) if isinstance(m, int) else m

    if state == 'pendiente':
        reason = precheck(m)
        if reason:
            st.error(f'{name} no se puede procesar. {reason}')
        elif launched:
            st.info(f'Iniciando {name}…')
        else:
            st.info(f'{name}: mes nuevo, disponible para procesar.')
            if len(busy):
                st.caption('Hay otra corrida en curso: esperar a que termine.')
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
        detail = cur.message.iloc[0] if len(cur) and isinstance(cur.message.iloc[0], str) else ''
        st.info(f'Procesando {name}…')
        st.progress(n_done / max(len(steps), 1),
                    text=f'Paso {min(n_done + 1, len(steps))} de {len(steps)}: {phase_text(step) if step else ""}'
                         + (f' — {detail}' if detail else ''))
        limit = SETTINGS.time_limit_minutes
        minutes = delivered_minutes(run, steps)
        if minutes is None:
            el = (datetime.now() - started).total_seconds() / 60
            st.progress(min(el / limit, 1.0), text=f'Tiempo transcurrido: {num(el, 1)} de {limit:g} min (límite para entregar la salida)')
        else:
            st.progress(min(minutes / limit, 1.0), text=f'Salida entregada a los {num(minutes, 1)} min de {limit:g}. '
                                                         'Los pasos restantes son de comparación y no cuentan para el límite.')
        if len(alerts):
            sec('Alertas detectadas')
            for _, a in alerts.iterrows():
                (st.error if a.level == 'grave' else st.warning)(
                    f'{"Critical" if a.level == "grave" else "Warning"} · {a.check_name.replace("_", " ")}: '
                    f'{shorten(a.message)}')
        txt('El detalle de los chequeos se muestra al finalizar.')
    elif state == 'ok':
        minutes = delivered_minutes(run, steps)
        wrote = steps[steps.step == 'escribir_salida'].message
        source = re.search(r'\((s\d+)_', wrote.iloc[0]) if len(wrote) and isinstance(wrote.iloc[0], str) else None
        by = source.group(1).upper() if source else ELEGIDA
        st.success(f'{name} ya está procesado (el {started:%d/%m a las %H:%M}). Salida: output/churn_{m}.csv, escrita '
                   f'por {by}' + (f', entregada a los {num(minutes, 1)} min (límite '
                                  f'{SETTINGS.time_limit_minutes:g}).' if minutes is not None else '.'))
    else:
        st.error(f'{name} no se pudo procesar: {run.message or "error"}')
        if precheck(m) is None and not len(busy) and m in files:
            if st.button(f'Reprocesar {name}', disabled=launched):
                launch(files[m])
                st.rerun()

    if state != 'en_curso':
        sec(f'Chequeos de datos de {name}')
        checks_html(check_rows(run, steps, alerts))

    with st.expander('Detalle técnico: pasos de la ejecución e historial'):
        rows = []
        for _, s in steps.iterrows():
            c, lab = STEP_STATUS.get(s.status, (MUTED, s.status))
            secs = s.seconds if s.status != 'en_curso' else (datetime.now() - datetime.fromisoformat(s.started_at)).total_seconds()
            rows.append(f'<tr><td>{int(s.position)}</td><td><b>{s.step}</b><br><span style="color:{MUTED};font-size:12.5px">'
                        f'{s.description or ""}</span></td>'
                        f'<td><span class="pill" style="background:{c}">{lab}</span></td>'
                        f'<td style="text-align:right">{num(secs, 1) if secs == secs and secs is not None else ""}</td>'
                        f'<td style="font-size:13px">{s.message if isinstance(s.message, str) else ""}</td></tr>')
        st.markdown('<table class="tbl"><thead><tr><th>#</th><th>Paso</th><th>Estado</th><th>Segundos</th>'
                    f'<th>Resultado</th></tr></thead><tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)
        sec('Historial de ejecuciones del pipeline')
        txt('Registro de todas las ejecuciones: carga de la historia, preparación offline (train) y procesamiento '
            'mensual, incluidas las ejecuciones detenidas y los reprocesos. Minutos: duración de la ejecución completa.')
        last = runs_all.iloc[::-1].head(30)
        what = {'setup': 'Carga de la historia 2019', 'train': 'Preparación offline (train)', 'run': 'Procesar un mes'}
        show = pd.DataFrame({
            '#': last.run_id, 'Qué se corrió': last.flow.map(what).fillna(last.flow),
            'Mes': last.month.map(lambda x: mes(x) if x == x and x else ''),
            'Estado': last.status.map(lambda s: STEP_STATUS.get(s, ('', s))[1]),
            'Inicio': last.started_at.map(lambda s: f'{datetime.fromisoformat(s):%d/%m %H:%M}'),
            'Minutos': last.seconds.map(lambda s: num(s / 60, 1) if s == s and s is not None else ''),
            'Motivo': last.message.map(lambda s: s if isinstance(s, str) else '')})
        st.dataframe(show, hide_index=True, **FULL)


# ---------- Resultados ----------
# Si un mes se corrió más de una vez (--force), vale la última corrida que terminó bien.
LAST_OK_RUNS = "SELECT max(run_id) FROM runs WHERE flow='run' AND status='ok' GROUP BY month"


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
    """{mes: estrategia que escribió la salida}. Meses de input: lo dice el paso escribir_salida (si la elegida
    falló, fue S2). Meses de prueba 2019: la elegida."""
    out = {int(m): SETTINGS.champion for m in pred.month.unique()}
    msgs = q("SELECT r.month, s.message FROM steps s JOIN runs r ON r.run_id = s.run_id "
             f"WHERE s.step = 'escribir_salida' AND r.run_id IN ({LAST_OK_RUNS})")
    for m, msg in zip(msgs.month, msgs.message):
        hit = re.search(r'\((s\d+_[a-z0-9_]+)\)', msg or '')
        if hit:
            out[int(m)] = hit.group(1)
    return out


def results_html(months, pred, real, source, win):
    """Tabla agrupada: lo que se predijo (el día que llegó el mes) | la realidad (2 meses después) | comparación."""
    head = ('<thead><tr><th rowspan="2">Mes</th>'
            '<th colspan="2" class="grp">Predicción<br><span>el día que llegó el mes</span></th>'
            '<th colspan="5" class="grp">Realidad<br><span>se conoce 2 meses después</span></th>'
            '<th colspan="2" class="grp">Comparación</th></tr><tr>'
            '<th>Estrategia de la salida</th><th>Clientes a contactar</th>'
            '<th>BAJA+2 contactados</th><th>BAJA+2 del mes</th><th>AUC</th><th>Ganancia real</th>'
            '<th>Ganancia máxima posible</th><th>Otras estrategias (ganancia real)</th><th>Mayor ganancia</th>'
            '</tr></thead>')
    body = []
    for m in months:
        src = source[m]
        p = pred[(pred.strategy == src) & (pred.month == m)]
        r = real[(real.strategy == src) & (real.month == m)]
        cells = [f'<td><b>{mes(m)}</b></td>', f'<td>{short_name(src)}</td>',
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
                      f'<td>{mill(r.baja2_total * SETTINGS.profit_hit)}</td>', f'<td>{"<br>".join(others)}</td>',
                      f'<td>{win_label(win[m]).replace(" (empate)", "") if m in win else "—"}</td>']
        else:
            cells.append(f'<td colspan="7" style="color:{MUTED}">se conoce cuando llegue {mes(add_months(m, 2))}</td>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    st.markdown(f'<div class="scroll"><table class="tbl res">{head}<tbody>{"".join(body)}</tbody></table></div>',
                unsafe_allow_html=True)


@st.fragment(run_every=10)
def tab_results():
    purpose('Qué se predijo cada mes y cómo resultó contra la realidad, en ganancia.')
    pred = q('SELECT * FROM predictions ORDER BY month')
    real = q('SELECT * FROM real_metrics ORDER BY month')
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
    bullets(['<b>Predicción</b>: la lista churn_&lt;mes&gt;.csv que se entregó ese día. La escribe la estrategia elegida; '
             'S2 solo si la elegida falló.',
             '<b>Realidad</b>: cuando llega el mes M+2 se sabe quién se fue en M. <b>Ganancia real</b> de la lista '
             'entregada = 1.072.500 por cada BAJA+2 contactado − 27.500 por cada otro contacto.',
             '<b>Ganancia máxima posible</b>: la ganancia si se hubiera contactado exactamente a los BAJA+2 del mes (BAJA+2 × '
             '1.072.500). Es una cota superior: permite distinguir si una ganancia baja se debe al modelo o a un mes con '
             'pocas bajas.',
             '<b>Comparación</b>: las otras estrategias predijeron el mismo mes, sin escribir la salida; su ganancia real '
             'es lo que habría ganado su lista.'])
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
@st.fragment(run_every=10)
def tab_strategies():
    purpose(f'Qué es cada estrategia y cómo le fue a cada una, mes a mes. La elegida ({ELEGIDA}) escribe la salida; '
            'las otras se corren igual para comparar.')
    real = q('SELECT * FROM real_metrics ORDER BY month')
    pred = q('SELECT * FROM predictions ORDER BY month')
    for name, i in STRATS.items():
        st.markdown(f'<div class="card"><h3><span class="sw" style="background:{i["color"]}"></span>{i["title"]}'
                    f'{" · elegida" if i["champion"] else ""}</h3><p>{i["description"]}</p></div>',
                    unsafe_allow_html=True)
    if real.empty:
        txt('Todavía no hay meses con clase completa para medir.')
        return
    months = sorted(real.month.unique())
    sec('Ganancia real por mes')
    txt('Ganancia de los clientes con enviar = 1: +1.072.500 por cada BAJA+2 contactado, −27.500 por cualquier otro '
        'contacto. La elegida es la que ganó el test de 201910; si otra le gana siempre en 2020, conviene cambiarla.')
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
    txt('Qué parte de los clientes que contacta la elegida también los contactaría cada una de las otras. Si baja mucho, '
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
        a = alerts[alerts.check_name.isin(['varios_meses', 'clientes_repetidos', 'columnas_faltantes',
                                           'columnas_sobrantes', 'valores_no_numericos'])]
        if a.empty:
            finding('Archivo y columnas', 'ok', 'El archivo contiene solo este mes, sin clientes repetidos, con todas '
                    'las columnas de 2019 y con valores numéricos válidos.', 'No requiere acción.')
        else:
            finding('Archivo y columnas', 'grave' if (a.level == 'grave').any() else 'aviso',
                    ' '.join(a.message), ' '.join(dict.fromkeys(DECISION[c] for c in a.check_name)))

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
                'que no depende de la inflación. Las demás se mantienen: la estrategia elegida se reentrena cada mes con '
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
            finding('Entrenamiento y salida', 'grave' if (a.level == 'grave').any() else 'aviso', ' '.join(a.message),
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


def chosen_trial(name: str, c: dict):
    if name == 's3_robusta':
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
                annotation_text=f'contacta {pct(share)}', annotation_position='top right')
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
    chosen = chosen_trial('s1_us10', c)
    sec('1 · Búsqueda de hiperparámetros (Optuna)')
    bullets([f'{c.get("search", {}).get("trials_done", "—")} intentos: entrena 2019-01 a 2019-08, mide AUC en 2019-09.',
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
    curves = offline('s1_us10', 'curves')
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
    s1 = catalog('s1_us10')
    sec('1 · Cómo se definió')
    bullets(['Copia la receta de S1: mismas variables, modelo, árboles y porcentaje a contactar.',
             f'Entrenada una sola vez con {mes(c["train_months"][0])} a {mes(c["train_months"][-1])} '
             f'({num(c.get("train_rows"))} filas); nunca se reentrena.' if c.get('train_months') else 'Entrenada una vez.',
             f'≈ {num((c.get("seconds_per_seed_10_months") or 0) / 60, 1)} min por semilla.',
             'No compite en el test de 2019-10: se entrenó con ese mes.'])
    if s1 and s1.get('hyperparameters') != c.get('hyperparameters'):
        st.warning('Sus hiperparámetros ya no coinciden con los de S1: se vuelven a copiar en el próximo train.')
    sec('2 · Hiperparámetros del modelo (los de S1)')
    hp_table(c)


def model_s3(c: dict, trials: pd.DataFrame | None):
    cands = c.get('candidates', [])
    choice, test = c.get('choice'), c.get('test')
    sec('1 · Candidatos (de la búsqueda de S1)')
    bullets(['Intentos a menos de 0,003 de AUC del mejor que ningún otro supera en AUC y en velocidad a la vez.',
             f'{len(cands)} candidatos: ' + ', '.join(f'{x["trial"]} ({num(x["search_seconds"])} s)' for x in cands) + '.'])
    if trials is not None and cands:
        marks = {'Candidatos': ([x['trial'] for x in cands], SERIES[0], 'circle')}
        if choice:
            marks['Ganador'] = ([choice['winner_trial']], HI_CHOSEN, 'diamond')
        chart_speed_quality(trials, marks, 0.003)
    sec('2 · Rolling 2019-06 a 2019-09')
    if not choice:
        folder = STORE / 'offline' / 's3_robusta' / 'rolling'
        n_seeds = 2 if SETTINGS.quick_test else 20
        done = len(list(folder.glob('*/t*_s*.npy'))) if folder.exists() else 0
        total = len(cands) * 4 * n_seeds
        bullets([f'Cada candidato, {n_seeds} semillas, en 4 meses: {total} modelos.', f'Hechos: {done} de {total}.'])
        st.progress(done / total if total else 0, text=f'{done} de {total} modelos')
        return
    table = pd.DataFrame(choice['table'])
    f = legend_on(fig_base(280, 'AUC del ensamble (BAJA+2)', 'Mes'))
    for i, r in table.iterrows():
        months_ = sorted(r.auc_by_month)
        win = r.trial == choice['winner_trial']
        f.add_trace(go.Scatter(x=[mes(int(m)) for m in months_], y=[r.auc_by_month[m] for m in months_],
                               mode='lines+markers', name=f'intento {r.trial}' + (' (ganador)' if win else ''),
                               line=dict(width=3 if win else 1.5, color=HI_CHOSEN if win else SERIES[i % 3 if i % 3 != 1 else 0]),
                               opacity=1 if win else .55, hovertemplate='%{y:.5f}'))
    f.update_xaxes(type='category')
    st.plotly_chart(f, **FULL)
    bullets([f'Gana el de mayor AUC promedio; uno más rápido gana si queda a menos de la variación entre semillas '
             f'({num(choice["tolerance_auc"], 5)}).', f'Ganador: intento {choice["winner_trial"]}.'])
    st.dataframe(pd.DataFrame({
        'Intento': table.trial, 'AUC promedio (4 meses)': [num(x, 5) for x in table.auc_mean],
        'Desvío entre semillas': [num(x, 5) for x in table.auc_seed_sd],
        'Segundos por semilla': [num(x) for x in table.seconds_per_seed],
        'Ganador': ['✓' if t == choice['winner_trial'] else '' for t in table.trial]}), hide_index=True, **FULL)
    sec('3 · Hiperparámetros del modelo')
    hp_table(c)
    rc = offline('s3_robusta', 'rolling_curves')
    if rc:
        sec('4 · Porcentaje a contactar (promedio de los 4 meses)')
        per_month = rc['by_trial'].get(str(choice['winner_trial']), {})
        curves = {f'{mes(int(m))}': (v, SERIES[0], 'dot') for m, v in sorted(per_month.items())}
        curves['Promedio de los 4 meses (elige)'] = (choice['profit_curve_mean'], NAVY_DARK, 'solid')
        bullets([f'El máximo del promedio está en {pct(c["share"])} → ese es el porcentaje a contactar.',
                 'Mejor porcentaje de cada mes: ' + ', '.join(f'{mes(int(m))} {pct(v["best_share"])}'
                                                             for m, v in sorted(choice['by_month'].items())) + '.'])
        chart_cut(rc['grid'], curves, c['share'])
    if test:
        sec('5 · Test 2019-10 (comparación con S1)')
        s1_mean = catalog('s1_us10').get('cut', {}).get('test_profit_mean')
        bullets([f'Promedio por semilla: {mill(test["test_profit_mean"])}; ensamble: {mill(test.get("test_profit_ensemble"))}.',
                 f'S1 en las mismas condiciones: {mill(s1_mean)} por semilla.' if s1_mean else 'S1 sin test disponible.'])
        chart_test_seeds(test['test_profit_per_seed'], test.get('test_profit_ensemble'),
                         ('S1 (promedio)', s1_mean) if s1_mean else None)


def strategy_status(name: str, c: dict) -> tuple[str, str, list[str]]:
    """(estado, color, pendientes) de la definición offline de una estrategia."""
    if not c:
        return 'Sin definir', STATUS['grave'], ['Correr `main.py train`.']
    pend = []
    if name == 's1_us10':
        if 'model_choice' not in c:
            pend.append('Próximo train: pasar al intento más rápido a menos de 0,003 del mejor y recalcular corte y test.')
        if 'share' not in c:
            pend.append('Falta el corte y el test.')
    elif name == 's2_estatica':
        s1 = catalog('s1_us10')
        if s1.get('hyperparameters') != c.get('hyperparameters') or 'model_choice' not in s1:
            pend.append('Próximo train: copiar el modelo nuevo de S1 y entrenar 20 semillas.')
    elif name == 's3_robusta':
        if 'choice' not in c:
            pend.append('Próximo train: terminar el rolling, elegir modelo y corte, y testear en 2019-10.')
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
    trials_raw = offline('s1_us10', 'trials')
    trials = pd.DataFrame(trials_raw) if trials_raw else None
    chosen = chosen_trial(name, c) if c else None
    test = (c.get('cut', {}).get('test_profit_mean') if name == 's1_us10' else
            c.get('test', {}).get('test_profit_mean') if name == 's3_robusta' else None)
    kpis([
        ('Estado', state, f'{len(pend)} pendiente(s)' if pend else 'todo calculado', color),
        ('Modelo', f'intento {chosen}' if chosen is not None else ('el de S1' if name == 's2_estatica' else '—'),
         f'{num(c.get("num_rounds"))} árboles' if c.get('num_rounds') else 'pendiente de definición', NAVY),
        ('% a contactar', pct(c.get('share')) if c.get('share') else '—', 'de los clientes, cada mes', SERIES[0]),
        ('Test 2019-10', mill(test) if test else ('no compite' if name == 's2_estatica' else '—'),
         'ganancia promedio por semilla', SERIES[0]),
    ])
    if pend:
        bullets([f'<b>Pendiente:</b> {p}' for p in pend])
    if name == 's1_us10':
        model_s1(c, trials)
    elif name == 's2_estatica':
        model_s2(c)
    elif name == 's3_robusta':
        model_s3(c, trials)
    else:
        sec('Definición')
        st.json(c, expanded=False)
    section_production(name)
    section_importance(name)


# ---------- Metodología ----------
DAG_STEPS = [
    ('1', 'leer_archivo', 'Valida el archivo antes de procesarlo: que se llame <yyyymm>.csv, que no se haya procesado, que '
     'estén los dos meses anteriores (sin ellos no hay lags ni clases) y que no haya meses posteriores. Se queda con '
     'las filas de ese mes y una fila por cliente.'),
    ('2', 'chequear_columnas', 'Compara las columnas con las de 2019: las que faltan se crean vacías, las que sobran se '
     'ignoran, los valores que no son números quedan vacíos.'),
    ('3', 'chequear_contenido', 'Busca variables rotas, variables con muchos más vacíos que en 2019 y variables que '
     'cambiaron fuerte contra 2019 (PSI). Solo avisa: los arreglos se hacen en el paso 7.'),
    ('4', 'agregar_a_historia', 'Incorpora el mes a la historia, donde queda disponible para los lags de los meses siguientes.'),
    ('5', 'calcular_clases', 'Con el mes nuevo, M−2 tiene su clase completa (se conoce qué clientes se dieron de baja).'),
    ('6', 'medir_meses_con_clase', 'Ganancia y AUC reales de lo que cada estrategia predijo para M−2.'),
    ('7', 'variables_del_mes', 'Prepara las variables del mes: arregla las rotas (valor del mes anterior), pasa los pesos '
     'a ranking del mes y calcula lags y deltas con M−1 y M−2 (≈ 30 s).'),
    ('8', 'estrategia elegida', 'La elegida (S1 o S3) reentrena con los últimos 10 meses con clase todas las semillas que '
     'entren en el tiempo, predice el mes y marca enviar = 1 para su porcentaje de clientes.'),
    ('9', 'escribir_salida', 'Escribe output/churn_<yyyymm>.csv con la lista de la elegida (o de S2 si la elegida falló). '
     'Aquí termina el tiempo límite de 15 minutos.'),
    ('10–11', 'las otras estrategias', 'Fuera del tiempo límite: S2 predice con su modelo de 2019 y la otra que reentrena (S3 o '
     'S1) entrena 3 semillas y predice. Solo para comparar.'),
    ('12', 'cerrar_mes', 'Registra el archivo como procesado y controla que la salida se haya entregado en 15 minutos.'),
]

DAG_DOT = r'''digraph {
  rankdir=TB; newrank=true; nodesep=0.3; ranksep=0.5;
  node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="#9aa3b2", fontname="Arial", fontsize=14, margin="0.16,0.08"];
  edge [color="#6b7587", arrowsize=0.8];
  subgraph cluster_a { label="A. Validación, historia y medición (dentro del límite de 15 min)"; labeljust=l; labelloc=b; fontname="Arial"; fontsize=13; fontcolor="#6b7587"; color="#e1e4e9"; style=rounded;
    { rank=same; f [label="input/\nyyyymm.csv", shape=note, fillcolor="#eef3f9"];
      s1 [label="1. leer_archivo"]; s2 [label="2. chequear\ncolumnas"]; s3 [label="3. chequear\ncontenido"];
      s4 [label="4. agregar_a\nhistoria"]; s5 [label="5. calcular\nclases"]; s6 [label="6. medir M−2\n(ganancia real)"]; } }
  subgraph cluster_b { label="B. Predicción (dentro del límite de 15 min)"; labeljust=l; labelloc=b; fontname="Arial"; fontsize=13; fontcolor="#6b7587"; color="#e1e4e9"; style=rounded;
    { rank=same; s7 [label="7. variables_del_mes"]; s8 [label="8. estrategia elegida\n(S1 o S3)", fillcolor="#e6effa"];
      s9 [label="9. escribir_salida\n(fin del tiempo límite)", fillcolor="#fbf1dc"]; } }
  subgraph cluster_c { label="C. Comparación y cierre (fuera del límite)"; labeljust=l; labelloc=b; fontname="Arial"; fontsize=13; fontcolor="#6b7587"; color="#e1e4e9"; style=rounded;
    { rank=same; s10 [label="10–11. las otras estrategias\n(para comparar)"]; s12 [label="12. cerrar_mes"]; } }
  f -> s1 -> s2 -> s3 -> s4 -> s5 -> s6;
  s5 -> s7; s7 -> s8 -> s9 -> s10 -> s12;
}'''


def tab_method():
    purpose('Cómo funciona el pipeline: los pasos de cada mes y qué datos se usan para qué.')
    sec('Cómo se procesa un mes')
    st.graphviz_chart(DAG_DOT, **FULL)
    st.markdown('<table class="tbl"><thead><tr><th>Paso</th><th>Descripción</th></tr></thead><tbody>'
                + ''.join(f'<tr><td style="white-space:nowrap"><b>{n}. {name}</b></td><td>{html.escape(what)}</td></tr>'
                          for n, name, what in DAG_STEPS)
                + '</tbody></table>', unsafe_allow_html=True)
    txt('Los pasos 6 y 7 no dependen entre sí: los dos necesitan solo el paso 5.')
    sec('Qué mes se usa para qué')
    bullets(['La clase de un mes depende de los dos siguientes: cuando llega el mes M, recién M−2 tiene clase completa.',
             'Por eso la ganancia real de cada predicción se mide dos meses después.'])
    chart_month_usage()
    sec('Las tres estrategias')
    rows = [('S1', '1 mes (2019-09)', '2019-09', 'cada mes', 'compite por ser la elegida'),
            ('S3', '4 meses (2019-06 a 2019-09)', 'promedio de los 4 meses', 'cada mes', 'compite por ser la elegida'),
            ('S2', 'copia el de S1', 'copia el de S1', 'nunca (modelo de 2019)', 'respaldo y referencia')]
    st.markdown('<table class="tbl"><thead><tr><th>Estrategia</th><th>Elige el modelo mirando</th>'
                '<th>Elige el % a contactar con</th><th>Se reentrena</th><th>Rol</th></tr></thead><tbody>'
                + ''.join(f'<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td></tr>'
                          for a, b, c, d, e in rows) + '</tbody></table>', unsafe_allow_html=True)
    bullets(['La que gana el test de 2019-10 (S1 o S3) es la elegida: escribe la salida.',
             'S2 responde con datos si reentrenar conviene, y escribe la salida si la elegida falla.'])
    sec('Qué decide cada chequeo')
    checks = [('Nombre inválido, archivo ya procesado, faltan meses anteriores o hay meses posteriores', 'stop',
               'El mes no se procesa.'),
              ('El archivo trae otros meses', 'aviso', 'Se usan solo las filas del mes del nombre.'),
              ('Clientes repetidos', 'aviso', 'Se queda la primera fila.'),
              ('Falta una columna', 'aviso', 'Se crea vacía. Critical si es de las 20 más importantes.'),
              ('Sobra una columna', 'aviso', 'Se ignora.'),
              ('Variable rota', 'aviso', 'Cada cliente recibe su valor del mes anterior. Critical si es de las 20 más '
                                         'importantes.'),
              ('Faltantes inesperados', 'aviso', 'El proceso continúa; el modelo trata los valores vacíos.'),
              ('Cambio fuerte de distribución', 'aviso', 'El proceso continúa; las variables en pesos se transforman en percentiles.'),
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
        ('Optuna entrena', 201901, 201908, C_OFF, 'Definir (solo 2019)'),
        ('Optuna valida · S1 elige modelo y %', 201909, 201909, C_OFF, 'Definir (solo 2019)'),
        ('S3: rolling, elige modelo y %', 201906, 201909, C_OFF, 'Definir (solo 2019)'),
        ('S2 entrena (una vez)', 201901, 201910, C_OFF, 'Definir (solo 2019)'),
        ('Test S1 contra S3 → elegida', 201910, 201910, C_TEST, 'Probar'),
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
