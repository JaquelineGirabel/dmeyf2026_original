"""Orquestador: qué pasos tiene cada flujo, en qué orden, y qué pasa cuando uno falla.

Un flujo es una lista ordenada de pasos (el DAG está dibujado en el README). Cada paso:
  - vive en una carpeta (su "componente": ingestion/, quality/, features/, ...),
  - recibe el contexto de la corrida y devuelve un Outcome (mensaje + si reutilizó algo),
  - es reutilizable: si lo que produce ya está en store/, lo lee en vez de recalcularlo.
    Por eso, si una corrida se corta a la mitad, volver a lanzarla sigue desde donde quedó.

Qué pasa cuando un paso no termina bien:
  - StopRun (un chequeo decide "pinchar", p. ej. faltan meses anteriores): la corrida queda 'detenida', el
    motivo queda como alerta grave en el dashboard y los pasos siguientes no corren.
  - Una estrategia que falla no detiene la corrida. La Fallback corre primero y deja escrita la salida; la principal
    corre después en un proceso aparte (strategies/runner.py, run_isolated): si se queda sin memoria, llega al límite
    de tiempo o tiene un error, se la termina y la salida queda la de la Fallback. Queda alerta.
  - Detener (botón del dashboard o `main.py detener`): el proceso recibe SIGTERM; el paso en curso queda 'detenido'
    y la corrida 'detenida'. Si el proceso ya no existe (lo mató el sistema), la corrida se cierra como 'error'.
  - La principal del mes se decide en el paso elegir_principal (strategies/selection.py), después de medir M-2;
    ahí se reordenan los pasos que siguen.
  - Cualquier otra excepción: la corrida queda 'error' con el detalle, y no se sigue.

Cada inicio y fin de paso se escribe en la base (tabla steps): el dashboard lo lee en vivo.

Flujos:
  setup  carga la historia 201901–201912, calcula clases y perfila las variables
  train  define las estrategias con datos 2019 (búsqueda, corte, test, modelo estático, backtest)
  run       procesa un mes de input/: la salida se entrega en ≤ 15 minutos; después predicen las demás estrategias
  deshacer  saca de la historia un mes y los posteriores (para volver a procesarlos); no toca 2019
"""
import os
import signal
import time
import traceback
from dataclasses import dataclass
from typing import Callable

import evaluation
import features.steps as fsteps
import ingestion
import quality
from config import Context, Outcome, RunCancelled, StopRun, StrategyAborted, log
from strategies import get_strategy
from strategies import runner


@dataclass
class Step:
    name: str
    component: str          # carpeta donde vive el código del paso
    description: str
    run: Callable[[Context], Outcome]
    optional: bool = False  # si falla, se avisa y se sigue (estrategias: la salida tiene respaldo)


def build_flow(flow: str, ctx: Context) -> list[Step]:
    s = ctx.settings
    if flow == 'setup':
        return [
            Step('cargar_historia', 'ingestion',
                 'Carga los meses 201901–201912 del archivo crudo, un parquet por mes', ingestion.load_history),
            Step('calcular_clases', 'ingestion',
                 'Calcula clase_ternaria de cada cliente y mes a partir de su presencia', ingestion.update_labels),
            Step('perfilar_historia', 'quality',
                 'Perfil de cada variable por mes, variables rotas y referencia del PSI (201901–201910)',
                 quality.profile_history),
        ]
    if flow == 'train':
        steps = [Step('variables_historia', 'features',
                      'Variables de 201901–201912: arreglo de rotas, ranking de pesos, lags y deltas',
                      fsteps.history_features)]
        for name in s.strategies:
            for step_name, component, description, fn in get_strategy(name, ctx).offline_steps():
                steps.append(Step(step_name, component, description, fn))
        steps.append(Step('backtest_2019', 'strategies',
                          'Predice 201911 y 201912 como si el pipeline ya funcionara (ganancia real desde 202001)',
                          runner.backtest_step))
        return steps
    if flow == 'run':
        return [
            Step('leer_archivo', 'ingestion', 'Nombre, ya procesado, meses anteriores, un solo mes, repetidos',
                 ingestion.read_file),
            Step('chequear_columnas', 'quality', 'Columnas faltantes o sobrantes, valores no numéricos',
                 quality.check_columns),
            Step('chequear_contenido', 'quality', 'Variables rotas, faltantes inesperados, PSI contra 2019',
                 quality.check_content),
            Step('agregar_a_historia', 'ingestion', 'Guarda el mes en la historia', ingestion.append_month),
            Step('calcular_clases', 'ingestion', 'Recalcula las clases: el mes M-2 queda completo',
                 ingestion.update_labels),
            Step('medir_meses_con_clase', 'evaluation', 'Ganancia y AUC reales de lo que se predijo para M-2',
                 evaluation.measure),
            Step('elegir_principal', 'strategies',
                 f'Elige la estrategia principal del mes con la ganancia real de los últimos {s.switch_months} meses '
                 'medidos', runner.choose_principal_step, optional=True),
            *run_tail(s, s.champion),     # plan provisorio: se rehace cuando elegir_principal decide
        ]
    if flow == 'comparar':
        # Opcional, a pedido y fuera del límite de tiempo: las estrategias que todavía no predijeron el mes (la que no
        # fue principal, o la principal si no terminó). No toca la salida.
        done = {r[0] for r in ctx.db.query('SELECT strategy FROM predictions WHERE month=?', (ctx.month,))} \
            if ctx.month else set()
        return [
            Step('variables_del_mes', 'features', 'Variables del mes (ya calculadas al procesarlo)',
                 fsteps.month_features),
            *[Step(f'estrategia_{n}', 'strategies', 'Predice el mes para comparar; no modifica la salida',
                   runner.predict_step(n, elegida=False), optional=True)
              for n in s.strategies if n != runner.BACKUP and n not in done],
        ]
    if flow == 'deshacer':
        return [
            Step('borrar_meses', 'ingestion',
                 'Saca de la historia el mes y los posteriores, con sus variables, predicciones, mediciones y salidas',
                 ingestion.remove_months),
            Step('calcular_clases', 'ingestion', 'Recalcula las clases con la historia que queda',
                 ingestion.update_labels),
        ]
    raise ValueError(f'Flujo desconocido: {flow}')


def run_tail(s, principal: str) -> list[Step]:
    """Los pasos del mes que dependen de cuál es la principal: la Fallback deja una salida; la principal entrena
    contra el reloj y la reemplaza. El mes termina ahí: las demás estrategias se calculan aparte, a pedido
    (flujo comparar)."""
    return [
        Step('variables_del_mes', 'features', 'Variables del mes nuevo (usa M-1 y M-2 ya guardados)',
             fsteps.month_features),
        Step(f'estrategia_{runner.BACKUP}', 'strategies',
             'Predice el mes con su modelo ya entrenado y escribe una salida provisoria',
             runner.fallback_step, optional=True),
        Step(f'estrategia_{principal}', 'strategies',
             'Estrategia principal: entrena las semillas que entran en el tiempo disponible y predice el mes',
             runner.predict_step(principal, elegida=True), optional=True),
        Step('escribir_salida', 'strategies',
             'Escribe output/churn_AAAAMM.csv con la principal (queda la de la Fallback si la principal no terminó). '
             'Fin del tiempo límite',
             runner.write_output),
        Step('cerrar_mes', 'evaluation', 'Registra el archivo como procesado y controla los 15 minutos',
             evaluation.close_month),
    ]


FLOW_NAMES = ['setup', 'train', 'run', 'comparar', 'deshacer']
CANCELLED = 'Ejecución detenida por el usuario.'


def _cancel(signum, frame):
    raise RunCancelled()


def describe(flow: str, ctx: Context) -> str:
    lines = [f'Flujo "{flow}":']
    for i, st in enumerate(build_flow(flow, ctx), 1):
        lines.append(f'  {i:>2}. {st.name:<28} [{st.component}/]  {st.description}')
    return '\n'.join(lines)


def run_flow(flow: str, ctx: Context) -> str:
    """Corre los pasos del flujo en orden. Devuelve el estado final: ok | detenida | error."""
    steps = build_flow(flow, ctx)
    db = ctx.db
    ctx.state['started'] = time.time()
    ctx.state['deadline'] = ctx.state['started'] + ctx.settings.time_limit_minutes * 60 \
        - ctx.settings.time_reserve_seconds if flow == 'run' else None
    ctx.run_id = db.start_run(flow, ctx.month, pid=os.getpid())
    previous = signal.signal(signal.SIGTERM, _cancel)
    db.plan_steps(ctx.run_id, steps)
    log.info(f'Corrida {ctx.run_id}: flujo "{flow}"' + (f', mes {ctx.month}' if ctx.month else ''))
    start = time.perf_counter()
    status, message = 'ok', None
    i = 0
    while i < len(steps):
        step = steps[i]
        i += 1
        db.step_started(ctx.run_id, step.name)
        ctx.state['current_step'] = step.name
        t0 = time.perf_counter()
        try:
            outcome = step.run(ctx) or Outcome()
        except RunCancelled:
            seconds = time.perf_counter() - t0
            db.step_ended(ctx.run_id, step.name, 'detenido', seconds, CANCELLED)
            ctx.alert('aviso', step.name, CANCELLED)
            log.warning(f'[{step.name}] {CANCELLED}')
            status, message = 'detenida', CANCELLED
            break
        except StopRun as e:
            seconds = time.perf_counter() - t0
            db.step_ended(ctx.run_id, step.name, 'detenido', seconds, str(e))
            ctx.alert('grave', step.name, f'Ejecución detenida: {e}')
            log.error(f'[{step.name}] corrida detenida: {e}')
            status, message = 'detenida', str(e)
            break
        except Exception as e:
            seconds = time.perf_counter() - t0
            aborted = isinstance(e, StrategyAborted)
            detail = str(e) if aborted else f'{type(e).__name__}: {e}'
            db.step_ended(ctx.run_id, step.name, e.status if aborted else 'error', seconds, detail)
            if aborted:
                log.error(f'[{step.name}] {detail}')
            else:
                log.error(f'[{step.name}] error:\n{traceback.format_exc()}')
            if step.optional and step.name == 'elegir_principal':
                ctx.alert('aviso', step.name, f'No se pudo elegir la principal del mes: {detail}. Se usa la '
                          f'principal por defecto.')
                continue
            if step.optional:
                champion = flow == 'run' and \
                    step.name == f'estrategia_{ctx.state.get("principal", ctx.settings.champion)}'
                backup = flow == 'run' and step.name == f'estrategia_{runner.BACKUP}'
                ctx.alert('grave' if champion or backup else 'aviso', step.name,
                          (f'{detail} ' if aborted else f'Error en la estrategia: {detail}. ')
                          + ('La salida queda con la estrategia Fallback.' if champion else
                             'No hay salida provisoria; la salida depende de la principal.' if backup else
                             'La salida no se ve afectada.'))
                continue
            ctx.alert('grave', step.name, f'Error inesperado: {detail}')
            status, message = 'error', detail
            break
        seconds = time.perf_counter() - t0
        db.step_ended(ctx.run_id, step.name, 'reutilizado' if outcome.reused else 'ok', seconds, outcome.message)
        log.info(f'[{step.name}] {seconds:,.1f} s — {outcome.message}')
        if step.name == 'elegir_principal' and ctx.state.get('principal', ctx.settings.champion) != ctx.settings.champion:
            steps[i:] = run_tail(ctx.settings, ctx.state['principal'])
            db.replan_steps(ctx.run_id, i + 1, steps[i:])
    total = time.perf_counter() - start
    signal.signal(signal.SIGTERM, previous)
    db.end_run(ctx.run_id, status, total, message)
    log.info(f'Corrida {ctx.run_id} terminada: {status} en {total:,.1f} s')
    con = ctx.state.pop('con', None)
    if con is not None:
        con.close()
    return status
