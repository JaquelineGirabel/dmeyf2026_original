"""Fallback: el modelo de 2019, sin reentrenar nunca.

Misma receta que la Base (mismas variables, hiperparámetros, undersampling y porcentaje a contactar), pero entrenada
una sola vez con 201901–201910 (el reentreno final de la opción A) y usada tal cual en todos los meses de 2020.
Como se entrena offline, sin límite de tiempo, promedia 20 semillas (como la definición de las estrategias).

Para qué sirve:
  - Responde con datos la pregunta "¿sirve reentrenar cada mes con hiperparámetros elegidos en 2019?":
    el dashboard compara su ganancia real con la de la Base, mes a mes.
  - Es la red de seguridad: si la principal falla o no le alcanza el tiempo para ninguna semilla, la salida sale de la Fallback
    (no entrena en producción: predice en segundos). No compite en el test de 201910 porque se entrenó con él.
"""
from config import Outcome, StopRun, month_range
from strategies.core import Strategy

TRAIN = month_range(201901, 201910)


class Fallback(Strategy):
    name = 'fallback'
    title = 'Fallback'
    label = 'Fallback'
    bullets = ('Misma receta que la Base: variables, LightGBM con undersampling del 10 % en cada árbol, '
               'hiperparámetros y porcentaje a contactar.',
               'Entrenada una sola vez con 2019-01 a 2019-10; no se reentrena.',
               'Predice en segundos: genera la salida si la estrategia principal falla o no llega a entrenar en el '
               'tiempo disponible.',
               'Semillas: 20, entrenadas una sola vez offline; se promedian sus predicciones.',
               'Sirve de referencia para medir cuánto aporta reentrenar cada mes.')
    description = ('La receta de la Base entrenada una sola vez con 201901–201910 y nunca reentrenada. '
                   'Fallback si la principal falla.')
    model_family = 'us10_v1'      # la misma familia que la Base: comparten los modelos de 201901–201910
    r = 0.1
    retrains = False

    def __init__(self, ctx):
        super().__init__(ctx)
        self.n_seeds = 2 if ctx.settings.quick_test else 20

    def train_months(self, month):
        return TRAIN

    def backtest_months(self):
        # 201911 no: con un modelo que usa 201910, predecir 201911 no es posible en producción
        # (la clase de 201910 recién se conoce en 201912).
        return [201912]

    def offline_steps(self):
        return [('fallback_entrenar_modelo', 'modeling',
                 'Copia la receta de la Base y entrena sus semillas con 201901–201910', step_train_static)]


def step_train_static(ctx) -> Outcome:
    from strategies.base.recipe import Base
    s1, s2 = Base(ctx), Fallback(ctx)
    c1 = s1.catalog()
    if 'share' not in c1:
        raise StopRun('La Fallback copia la receta de la Base: falta terminar la definición de la Base')
    s2.write_catalog({'strategy': s2.name, 'copied_from': s1.name, 'hyperparameters': c1['hyperparameters'],
                      'num_rounds': c1['num_rounds'], 'share': c1['share'], 'r': c1['r'], 'train_months': TRAIN})
    ms = s2.models_for(TRAIN)
    if not ms.trained_now:
        return Outcome(f'Modelos 201901–201910 ya guardados ({len(ms.boosters)} semillas); se reutilizan.', reused=True)
    per_seed = sum(ms.seed_seconds) / len(ms.seed_seconds)
    s2.write_catalog({'seconds_per_seed_10_months': per_seed, 'train_rows': ms.train_rows})
    return Outcome(f'{len(ms.boosters)} semillas con 201901–201910 ({ms.train_rows:,} filas): '
                   f'{per_seed:,.0f} s por semilla (es lo que tarda la Base en producción).')
