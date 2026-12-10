"""Correr una estrategia sobre un mes: modelos -> scores -> enviar -> guardar. Y escribir la salida.

Orden de cada mes (el reloj de 15 min corre desde que entra el archivo hasta que se escribe la salida):
  1. la Fallback predice con su modelo ya entrenado (no entrena: ~1 min) y escribe output/churn_<m>.csv. Desde ahí
     siempre hay una salida válida.
  2. la principal del mes (strategies/selection.py) entrena las semillas que le entren y predice. Corre en un proceso
     aparte: si se queda sin memoria o llega al límite de tiempo, se la termina y la salida queda la de la Fallback.
  3. se escribe output/churn_<m>.csv con la principal (si terminó). Ahí para el reloj.
  4. las demás estrategias predicen después, fuera del reloj y también en un proceso aparte, solo para comparar.

Lo que queda guardado de cada predicción:
  store/scores/<estrategia>/<m>.parquet    numero_de_cliente, score, enviar (para medir la ganancia real en m+2)
  tabla predictions                        cuántos se contactan, semillas, meses de entrenamiento, tiempos
  tabla importance                         importancia de variables (ganancia promedio de las semillas)

Si las predicciones del mes ya están guardadas (una corrida anterior que se cortó después), se reutilizan.
"""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from config import ROOT, Outcome, StopRun, StrategyAborted, log, peak_memory_gb
from evaluation.metrics import send_flags
from storage import commit, now, tmp_path, write_text_atomic

from . import get_strategy

BACKUP = 'fallback'   # no entrena en producción, predice en segundos


def run_prediction(ctx, strategy, month: int, elegida: bool, backtest: bool, deadline: float | None,
                   n_seeds: int | None = None, static_fallback: bool = True):
    """static_fallback: si no hubo tiempo para ninguna semilla, predecir con el modelo de la Fallback (backtest).
    En producción es False: la Fallback ya predijo el mes y escribió la salida."""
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
    if not ms.boosters and not static_fallback:
        raise StopRun(f'{label_of(strategy)}: no hubo tiempo para entrenar ninguna semilla.')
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


def _write_csv(ctx, source: str) -> tuple:
    """output/churn_<m>.csv con las predicciones de `source` (escritura atómica: quien lo lea ve el anterior o el
    nuevo completo). Devuelve (archivo, filas, contactos, segundos desde que entró el archivo)."""
    m, s = ctx.month, ctx.settings
    t = pq.read_table(ctx.store.scores_path(source, m)).to_pandas()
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
    return dest, len(out), int(out.enviar.sum()), time.time() - ctx.state['started']


def _has_prediction(ctx, name: str) -> bool:
    return ctx.store.scores_path(name, ctx.month).exists() and bool(
        ctx.db.query('SELECT 1 FROM predictions WHERE strategy=? AND month=?', (name, ctx.month)))


def release_duckdb(ctx):
    """La conexión DuckDB de la lectura y los chequeos ya no hace falta: se cierra para liberar su memoria antes de
    las estrategias."""
    con = ctx.state.pop('con', None)
    if con is not None:
        con.close()


def fallback_step(ctx) -> Outcome:
    """Primer paso de las estrategias: la Fallback predice con su modelo ya entrenado y escribe la salida provisoria."""
    release_duckdb(ctx)
    try:
        o = run_prediction(ctx, get_strategy(BACKUP, ctx), ctx.month, elegida=False, backtest=False, deadline=None)
    except StopRun as e:            # no detiene la corrida: la principal todavía puede generar la salida
        raise StrategyAborted(str(e), 'detenido') from e
    dest, n, sent, elapsed = _write_csv(ctx, BACKUP)
    ctx.state['delivered_seconds'] = elapsed
    ctx.state['delivered_by'] = BACKUP
    log.info(f'Salida provisoria: {dest} ({elapsed / 60:,.1f} min desde que entró el archivo)')
    return Outcome(f'{o.message} Salida provisoria escrita a los {elapsed / 60:,.1f} min; se reemplaza si la '
                   f'principal termina a tiempo.', reused=o.reused)


def write_output(ctx) -> Outcome:
    """output/churn_<m>.csv con la principal; si no terminó, queda (o se escribe) la de la Fallback. Para el reloj."""
    s = ctx.settings
    source = ctx.state.get('principal', s.champion)
    if not _has_prediction(ctx, source):
        source = BACKUP
        if source == ctx.state.get('principal', s.champion):
            raise StopRun(f'La estrategia principal no tiene predicciones para {ctx.month}.')
        if not ctx.state.get('principal_failed'):
            ctx.alert('grave', 'salida', f'La estrategia principal no generó la predicción de {ctx.month}; la salida '
                      f'se generó con la estrategia Fallback.')
        if not _has_prediction(ctx, source):
            o = run_prediction(ctx, get_strategy(source, ctx), ctx.month, elegida=False, backtest=False,
                               deadline=None)
            log.info(f'Fallback: {o.message}')
    dest, n, sent, elapsed = _write_csv(ctx, source)
    ctx.state['delivered_seconds'] = elapsed
    ctx.state['delivered_by'] = source
    log.info(f'Salida: {dest} ({elapsed / 60:,.1f} min desde que entró el archivo)')
    return Outcome(f'{dest.name}: {n:,} clientes, {sent:,} con enviar = 1 ({source}); '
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
    months = ', '.join(f'{m // 100}-{m % 100:02d}' for m in d['months'])
    if len(d['months']) < s.switch_months:
        return Outcome(f'Principal: {name}. Hay {len(d["months"])} meses con ganancia real medida; se necesitan '
                       f'{s.switch_months} para comparar.')
    if not d['competitors']:
        return Outcome(f'Principal: {name}. Ninguna estrategia tiene ganancia real medida en {months}.')
    if d['mean_diff'] is None:
        mean = f'{d["means"][d["principal"]] / 1e6:,.1f}'.replace('.', ',')
        which = 'la única' if len(d['competitors']) == 1 else 'la de mayor ganancia promedio entre las'
        return Outcome(f'Principal: {name}. Es {which} con ganancia real medida en {months} ({mean} M por mes en '
                       'promedio).')
    a, b = label(ctx, d['challenger']), label(ctx, d['default'])
    diff = f'{d["mean_diff"] / 1e6:+.1f}'.replace('.', ',').replace('-', '−')
    return Outcome(f'Principal: {name}. {a} − {b} en {months}: {diff} M por mes en promedio '
                   f'(umbral {s.switch_margin_per_month / 1e6:,.0f} M).')


def predict_step(name: str, elegida: bool):
    """Paso de una estrategia que entrena (Base, Completa): corre en un proceso aparte (run_isolated).
    La principal corre contra el reloj; las demás, a pedido (flujo comparar), con su propio límite."""
    def step(ctx) -> Outcome:
        release_duckdb(ctx)
        s = ctx.settings
        if elegida:
            soft = ctx.state['deadline']                                   # no empezar una semilla que no entra
            hard = ctx.state['started'] + s.time_limit_minutes * 60 - s.kill_margin_seconds
        else:
            soft, hard = None, time.time() + s.comparison_limit_minutes * 60
        try:
            return run_isolated(ctx, name, elegida, soft, hard)
        except StrategyAborted:
            if elegida:
                ctx.state['principal_failed'] = True
            raise
    return step


def run_isolated(ctx, name: str, elegida: bool, soft: float | None, hard: float) -> Outcome:
    """Corre run_prediction de la estrategia en otro proceso (`main.py estrategia`) y lo vigila cada medio segundo:
      - a la hora `hard` lo termina (límite de tiempo);
      - si la memoria disponible de la máquina baja de min_free_memory_share del total, lo termina (memoria);
      - si el sistema operativo lo mata (falta de memoria), esta corrida sigue y lo informa.
    Lo que la estrategia ya guardó (semillas entrenadas) queda en store/ y se reutiliza si se vuelve a correr."""
    s = ctx.settings
    label = label_of(get_strategy(name, ctx))
    if time.time() >= hard:
        raise StrategyAborted(f'{label}: no quedaba tiempo para entrenar.', 'detenido')
    result = ctx.store.root / 'tmp' / f'corrida_{ctx.run_id}_{name}.json'
    result.parent.mkdir(parents=True, exist_ok=True)
    result.unlink(missing_ok=True)
    cmd = [sys.executable, str(ROOT / 'main.py')]
    if ctx.args.get('config'):
        cmd += ['--config', str(ctx.args['config'])]
    cmd += ['estrategia', name, str(ctx.month), '--corrida', str(ctx.run_id), '--paso', ctx.state['current_step'],
            '--resultado', str(result)] + (['--principal'] if elegida else []) + \
        (['--limite', repr(soft)] if soft is not None else [])
    total = psutil.virtual_memory().total
    floor = s.min_free_memory_share * total
    reason, available = None, None
    child = subprocess.Popen(cmd, cwd=str(ROOT), env=os.environ.copy())
    try:
        while child.poll() is None:
            if time.time() >= hard:
                reason = 'tiempo'
                break
            available = psutil.virtual_memory().available
            if available < floor:
                reason = 'memoria'
                break
            time.sleep(0.5)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    gb = lambda x: f'{x / 1024**3:,.1f}'.replace('.', ',')
    if reason == 'tiempo':
        what = (f'se alcanzó el límite de {s.time_limit_minutes:g} min' if elegida else
                f'superó los {s.comparison_limit_minutes:g} min previstos para las estrategias de comparación')
        raise StrategyAborted(f'{label}: {what} y se detuvo su entrenamiento.', 'detenido')
    if reason == 'memoria':
        raise StrategyAborted(f'{label}: memoria insuficiente (quedaban {gb(available)} GB libres de {gb(total)} GB); '
                              f'se detuvo su entrenamiento.')
    out = json.loads(result.read_text()) if result.exists() else {}
    result.unlink(missing_ok=True)
    code = child.returncode
    if code == 0:
        return Outcome(out.get('message', ''), reused=bool(out.get('reused')))
    if code == 2:
        raise StrategyAborted(out.get('message') or f'{label}: se detuvo.', 'detenido')
    if code == 3:
        raise StrategyAborted(f'{label}: memoria insuficiente; se detuvo su entrenamiento.')
    if code < 0:
        if -code == 9:
            raise StrategyAborted(f'{label}: el sistema operativo terminó el proceso, normalmente por falta de '
                                  f'memoria.')
        raise StrategyAborted(f'{label}: el proceso terminó por una señal del sistema ({-code}).')
    raise StrategyAborted(f'{label}: {out.get("message") or "error inesperado"}.')


def strategy_child(ctx, name: str, elegida: bool, deadline: float | None, result) -> int:
    """El proceso que corre una estrategia (main.py estrategia). Escribe el resultado en `result` (JSON) y sale con
    0 (ok), 1 (error), 2 (se detuvo: StopRun) o 3 (memoria insuficiente)."""
    try:        # Linux: si falta memoria, que el sistema termine este proceso y no la corrida que lo vigila
        with open('/proc/self/oom_score_adj', 'w') as f:
            f.write('1000')
    except OSError:
        pass
    parent = os.getppid()

    def orphan_guard():     # si la corrida que lo lanzó ya no existe (la mató el sistema), este proceso termina
        while True:
            time.sleep(1)
            if os.getppid() != parent:
                os._exit(4)
    threading.Thread(target=orphan_guard, daemon=True).start()
    code, out = 0, {}
    try:
        o = run_prediction(ctx, get_strategy(name, ctx), ctx.month, elegida, backtest=False, deadline=deadline,
                           static_fallback=False)
        out = {'message': o.message, 'reused': o.reused}
    except StopRun as e:
        code, out = 2, {'message': str(e)}
    except MemoryError:
        code, out = 3, {'message': 'memoria insuficiente'}
    except Exception as e:
        log.exception(f'{name}: error')
        code, out = 1, {'message': f'{type(e).__name__}: {e}'}
    log.info(f'{name}: memoria máxima del proceso {peak_memory_gb():.2f} GB')
    write_text_atomic(result, json.dumps(out))
    return code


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
