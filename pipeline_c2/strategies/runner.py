"""Correr una estrategia sobre un mes: modelos -> scores -> enviar -> guardar. Y escribir la salida.

Orden de cada mes (el reloj de 15 min corre desde que entra el archivo hasta que se escribe la salida):
  1. la elegida (settings.champion: la que ganó el test de 201910) entrena todas las semillas que le entren y predice
  2. se escribe output/churn_<m>.csv con la elegida; si la elegida falló o no tiene predicción, con S2 (respaldo,
     no entrena: predice en segundos). Ahí para el reloj.
  3. las demás estrategias predicen después, fuera del reloj, solo para comparar en el tablero.

Lo que queda guardado de cada predicción:
  store/scores/<estrategia>/<m>.parquet    numero_de_cliente, score, enviar (para medir la ganancia real en m+2)
  tabla predictions                        cuántos se contactan, semillas, meses de entrenamiento, tiempos
  tabla importance                         importancia de variables (ganancia promedio de las semillas)

Si las predicciones del mes ya están guardadas (una corrida anterior que se cortó después), se reutilizan.
"""
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from config import Outcome, StopRun, log
from evaluation.metrics import send_flags
from storage import commit, now, tmp_path

from . import get_strategy

BACKUP = 'fallback'   # no entrena en producción, predice en segundos


def run_prediction(ctx, strategy, month: int, elegida: bool, backtest: bool, deadline: float | None,
                   n_seeds: int | None = None):
    store, db = ctx.store, ctx.db
    path = store.scores_path(strategy.name, month)
    if path.exists() and db.query('SELECT 1 FROM predictions WHERE strategy=? AND month=?', (strategy.name, month)):
        return Outcome(f'{strategy.name}: predicciones de {month} ya guardadas; se reutilizan.', reused=True)

    _, _, share = strategy.hyperparameters()
    months = strategy.train_months(month)
    n_seeds = n_seeds or strategy.seeds_for_run(elegida)
    # Una estrategia que no reentrena (S2) nunca entrena en producción: usa las semillas que dejó el train.
    ms = strategy.models_for(months, deadline, n_seeds, allow_train=strategy.retrains, predict_month=month)
    fallback = None
    scorer = strategy
    if not ms.boosters:
        # Sin tiempo para ninguna semilla: se usa el modelo estático (entrenado offline con 201901–201910).
        static = get_strategy(BACKUP, ctx)
        ms = static.models_for(static.train_months(month), None, allow_train=False)
        if not ms.boosters:
            raise StopRun('No hubo tiempo para entrenar y no está guardado el modelo de la estrategia Fallback.')
        fallback = f'modelo estático {ms.months[0]}–{ms.months[-1]}'
        scorer = static     # sus modelos usan sus variables (receta de S2), no las de la estrategia que falló
        ctx.alert('grave', 'tiempo', f'{label_of(strategy)}: no hubo tiempo para entrenar; se predijo con la '
                  f'estrategia Fallback.')
    elif ms.stopped_by_time and len(ms.boosters) < strategy.n_seeds:
        # (la elegida llena el tiempo, así que siempre termina cortada: solo se avisa si no llegó al mínimo)
        ctx.alert('aviso', 'tiempo', f'{label_of(strategy)}: por tiempo se entrenaron {len(ms.boosters)} semillas '
                  f'(mínimo previsto: {strategy.n_seeds}).')

    ids, scores, predict_seconds = scorer.score(ms, month)
    sent = send_flags(scores, ids, share)
    tmp = tmp_path(path)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({'numero_de_cliente': ids, 'score': scores, 'enviar': sent}), tmp)
    commit(tmp, path)

    db.replace_rows('predictions', {'strategy': strategy.name, 'month': month}, [{
        'strategy': strategy.name, 'month': month, 'champion': int(elegida), 'backtest': int(backtest),
        'n_clients': len(ids), 'n_sent': int(sent.sum()), 'share': share, 'score_mean': float(scores.mean()),
        'n_seeds': len(ms.boosters), 'train_first': ms.months[0], 'train_last': ms.months[-1],
        'train_rows': ms.train_rows, 'train_seconds': ms.train_seconds, 'predict_seconds': predict_seconds,
        'fallback': fallback, 'created_at': now()}])
    gain = np.mean([b.feature_importance(importance_type='gain') for b in ms.boosters], axis=0)
    names = ms.boosters[0].feature_name()
    top = np.argsort(-gain)[:50]
    db.replace_rows('importance', {'strategy': strategy.name, 'month': month}, [
        {'strategy': strategy.name, 'month': month, 'variable': names[j], 'gain': float(gain[j]), 'position': k + 1}
        for k, j in enumerate(top)])
    trained = f'{ms.trained_now} semillas entrenadas en {ms.train_seconds:,.0f} s' if ms.trained_now else \
        'modelos ya guardados'
    return Outcome(f'{label_of(strategy)} predijo {month} con {len(ms.boosters)} semillas '
                   f'(entrenadas con {ms.months[0]}–{ms.months[-1]}; {trained}); contacta {int(sent.sum()):,} '
                   f'de {len(ids):,} ({share:.1%}).' + (f' Fallback: {fallback}.' if fallback else ''))


def label_of(strategy) -> str:
    return strategy.label or strategy.name.split('_')[0].upper()


def write_output(ctx) -> Outcome:
    """output/churn_<m>.csv con la recomendación de la elegida (o de S2 si la elegida no pudo). Para el reloj."""
    m, s = ctx.month, ctx.settings
    source = ctx.state.get('principal', s.champion)
    path = ctx.store.scores_path(source, m)
    if not path.exists() or not ctx.db.query('SELECT 1 FROM predictions WHERE strategy=? AND month=?', (source, m)):
        source = BACKUP
        if source == ctx.state.get('principal', s.champion):
            raise StopRun(f'La estrategia principal no tiene predicciones para {m}.')
        ctx.alert('grave', 'salida', f'La estrategia principal no generó la predicción de {m}; la salida se generó '
                  f'con la estrategia Fallback.')
        backup = get_strategy(source, ctx)
        o = run_prediction(ctx, backup, m, elegida=False, backtest=False, deadline=None)
        log.info(f'Respaldo: {o.message}')
        path = ctx.store.scores_path(source, m)
    t = pq.read_table(path).to_pandas()
    t = t.sort_values(['score', 'numero_de_cliente'], ascending=[False, True])
    t['posicion'] = np.arange(1, len(t) + 1)
    t['estrategia'] = source
    out = t.rename(columns={'score': 'probabilidad'})[['numero_de_cliente', 'probabilidad', 'enviar', 'posicion',
                                                       'estrategia']]
    out['probabilidad'] = out['probabilidad'].round(6)
    dest = s.output_path / f'churn_{m}.csv'
    tmp = tmp_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.sort_values('numero_de_cliente').to_csv(tmp, index=False)
    commit(tmp, dest)
    elapsed = time.time() - ctx.state['started']
    ctx.state['delivered_seconds'] = elapsed
    ctx.state['delivered_by'] = source
    log.info(f'Salida: {dest} ({elapsed / 60:,.1f} min desde que entró el archivo)')
    return Outcome(f'{dest.name}: {len(out):,} clientes, {int(out.enviar.sum()):,} con enviar = 1 ({source}); '
                   f'entregada a los {elapsed / 60:,.1f} min.')


def elegida_budget(ctx) -> float:
    """Segundos que tiene la elegida para entrenar en una corrida normal: límite − reserva final − ≈ 1 min de
    lectura, chequeos, variables y salida. Se usa para simular el backtest."""
    s = ctx.settings
    return s.time_limit_minutes * 60 - s.time_reserve_seconds - 60


def choose_principal_step(ctx) -> Outcome:
    """La principal del mes (strategies/selection.py): la que entrena contra el reloj y genera la salida."""
    from .selection import evaluate, label
    s = ctx.settings
    d = evaluate(ctx.db, s)
    ctx.state['principal'] = d['principal']
    name = label(ctx, d['principal'])
    if not d['enough']:
        return Outcome(f'Principal: {name}. Hay {len(d["months"])} meses medidos de las dos estrategias; se necesitan '
                       f'{s.switch_months} para comparar.')
    a, b = label(ctx, d['challenger']), label(ctx, d['default'])
    months = ', '.join(f'{m // 100}-{m % 100:02d}' for m in d['months'])
    diff = f'{d["mean_diff"] / 1e6:+.1f}'.replace('.', ',').replace('-', '−')
    return Outcome(f'Principal: {name}. {a} − {b} en {months}: {diff} M por mes en promedio '
                   f'(umbral {s.switch_margin_per_month / 1e6:,.0f} M).')


def predict_step(name: str, elegida: bool):
    def step(ctx) -> Outcome:
        strategy = get_strategy(name, ctx)
        # Solo la elegida corre contra el reloj; las demás corren después de escribir la salida.
        deadline = ctx.state.get('deadline') if elegida else None
        return run_prediction(ctx, strategy, ctx.month, elegida, backtest=False, deadline=deadline)
    return step


def backtest_step(ctx) -> Outcome:
    """Predice los meses 2019 de backtest de cada estrategia (201911 y 201912), como si el pipeline ya corriera:
    la elegida con las semillas que le entrarían en el tiempo de una corrida normal; las demás con las suyas."""
    msgs = []
    for name in ctx.settings.strategies:
        strategy = get_strategy(name, ctx)
        for m in strategy.backtest_months():
            t0 = time.perf_counter()
            elegida = name == ctx.settings.champion
            deadline = time.time() + elegida_budget(ctx) if elegida and strategy.retrains else None
            o = run_prediction(ctx, strategy, m, elegida=elegida, backtest=True, deadline=deadline)
            log.info(f'[backtest] {o.message} ({time.perf_counter() - t0:,.0f} s)')
            msgs.append(f'{name} {m}')
    return Outcome('Backtest: ' + ', '.join(msgs) + '.')
