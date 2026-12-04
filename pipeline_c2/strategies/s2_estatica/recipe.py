"""S2: el modelo de 2019, sin reentrenar nunca.

Misma receta que S1 (mismas variables, hiperparámetros, undersampling y porcentaje a contactar), pero entrenada
una sola vez con 201901–201910 (el reentreno final de la opción A) y usada tal cual en todos los meses de 2020.
Como se entrena offline, sin límite de tiempo, promedia 20 semillas (como la definición de las estrategias).

Para qué sirve:
  - Responde con datos la pregunta "¿sirve reentrenar cada mes con hiperparámetros elegidos en 2019?":
    el dashboard compara su ganancia real con la de S1, mes a mes.
  - Es el respaldo: si la elegida falla o no le alcanza el tiempo para ninguna semilla, la salida sale de S2
    (no entrena en producción: predice en segundos). No compite en el test de 201910 porque se entrenó con él.
"""
from config import Outcome, StopRun, month_range
from strategies.base import Strategy

TRAIN = month_range(201901, 201910)


class S2(Strategy):
    name = 's2_estatica'
    title = 'S2 · Modelo 2019 estático'
    description = ('La receta de S1 entrenada una sola vez con 201901–201910 y nunca reentrenada. '
                   'Respaldo si la elegida falla.')
    model_family = 'us10_v1'      # la misma familia que S1: comparten los modelos de 201901–201910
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
        return [('s2_entrenar_modelo_estatico', 'modeling',
                 'Copia la receta de S1 y entrena sus semillas con 201901–201910', step_train_static)]


def step_train_static(ctx) -> Outcome:
    from strategies.s1_us10.recipe import S1
    s1, s2 = S1(ctx), S2(ctx)
    c1 = s1.catalog()
    if 'share' not in c1:
        raise StopRun('S2 copia la receta de S1: falta terminar la definición de S1')
    s2.write_catalog({'strategy': s2.name, 'copied_from': s1.name, 'hyperparameters': c1['hyperparameters'],
                      'num_rounds': c1['num_rounds'], 'share': c1['share'], 'r': c1['r'], 'train_months': TRAIN})
    ms = s2.models_for(TRAIN)
    if not ms.trained_now:
        return Outcome(f'Modelos 201901–201910 ya guardados ({len(ms.boosters)} semillas); se reutilizan.', reused=True)
    per_seed = sum(ms.seed_seconds) / len(ms.seed_seconds)
    s2.write_catalog({'seconds_per_seed_10_months': per_seed, 'train_rows': ms.train_rows})
    return Outcome(f'{len(ms.boosters)} semillas con 201901–201910 ({ms.train_rows:,} filas): '
                   f'{per_seed:,.0f} s por semilla (es lo que tarda S1 en producción).')
