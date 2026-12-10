"""Completa: la receta de la Base con todo lo que se le agregó.

Tres diferencias con la Base (strategies/base/recipe.py):
  1. Variables (receta fe_v2): cada variable en pesos queda en pesos (nominal) y además se agrega su percentil del
     mes como <variable>_pct; las dos llevan lags y deltas (≈ 1.125 variables, contra 760 de la Base). El percentil
     protege de la inflación pero pierde la magnitud; con las dos, cada árbol usa la que le sirve.
  2. Modelo y corte elegidos en 4 meses de 2019 (strategies/completa/rolling.py): búsqueda de Optuna propia
     (entrena 201901–201908, valida 201909) → candidatos → rolling 201906–201909 con 15 semillas por candidato y mes
     → el de mayor ganancia promedio, con el AUC como control → corte = máximo de la ganancia promedio → test 201910
     con 20 semillas.
  3. Variables rotas del mes que se predice: el modelo de M se entrena y predice SIN las columnas que dependen del
     valor roto de M: la variable, sus deltas (delta1 = M − M-1 y delta2 = M − M-2) y, si es en pesos, también su
     percentil del mes y los deltas del percentil. Sus lags (los valores de M-1 y M-2, que son reales) quedan. En los
     meses de entrenamiento no cambia nada: una variable que se rompió en un mes pasado sigue con el arreglo de
     siempre (el valor del mes anterior). Si M no tiene variables rotas, el modelo usa todas.

Variable rota en un mes: un solo valor para todos los clientes (todo cero, todo igual o todo vacío) cuando en 2019
normalmente tiene más de uno (quality/profile.py, is_broken). Es la misma definición que usan las alertas.

Por qué el punto 3 (prueba de 2026-12-07, 10 semillas, 201906–201909): rompiendo en el mes a predecir las 3 o las 6
variables más importantes, copiar el valor del mes anterior perdió 14 y 26 M por mes contra el modelo sano; entrenar
sin ellas perdió 2–3 M.

Historia: es la que se definió como S6 (s6_rotas). Su búsqueda de hiperparámetros se hizo como la de S4 (descartada:
la misma receta sin el punto 3); como la búsqueda valida 201909, que no tiene rotas, es exactamente la de esta receta.
En el rolling, los meses sin rotas (201907–201909) se copiaron de S4 (modelos idénticos); 201906, con 2 rotas, y el
test 201910, con 14, se entrenaron con esta receta.
Producción, cada mes M: últimos 10 meses con clase (M-11 … M-2), sin las rotas de M.
"""
from config import StopRun
from modeling.data import feature_names
from quality import is_money
from strategies.completa.rolling import RollingStrategy

PCT_SUFFIX = '_pct'


class Completa(RollingStrategy):
    name = 'completa'
    title = 'Completa'
    label = 'Completa'
    bullets = ('Variables: las de la Base más las variables en pesos en valor nominal, con sus lags y deltas.',
               'Modelo: LightGBM con undersampling del 10 % en cada árbol, con hiperparámetros de su propia búsqueda '
               'con Optuna.',
               'Elección del modelo: entre los mejores candidatos de la búsqueda, el de mayor ganancia promedio en '
               '2019-06 a 2019-09, con el AUC como control.',
               'Porcentaje a contactar: el de mayor ganancia promedio en esos cuatro meses.',
               'Variables rotas: si el mes a predecir trae variables rotas, el modelo de ese mes se entrena y predice '
               'sin ellas ni sus deltas; conserva sus valores de los meses anteriores. Si no hay rotas, usa todas.',
               'Semillas offline: cada intento de la búsqueda entrena 1 modelo; en el rolling, cada candidato se '
               'entrena con 15 semillas en cada mes; el test de 2019-10 usa 20 semillas.',
               'Producción: se reentrena cada mes con los últimos 10 meses con clase.')
    description = ('La receta de la Base con las variables en pesos también en valor nominal, el modelo y el corte '
                   'elegidos por ganancia en el rolling 201906–201909, y el modelo de cada mes sin las variables rotas '
                   'de ese mes ni sus deltas.')
    feature_recipe = 'fe_v2'          # variables en pesos en nominal y en percentil del mes, con lags y deltas
    model_family = 'us10_fe_v2'
    short = 'completa'
    trials_source = 'completa'        # su propia búsqueda de hiperparámetros
    choice_rule = 'ganancia'          # mayor ganancia promedio en el rolling, con el AUC como control
    rolling_seeds = 15                # 15 semillas por candidato y mes (no 20), por tiempo: tiene ≈ 1.125 variables

    def broken_variables(self, month: int) -> list[str]:
        db = self.ctx.db
        if not db.query('SELECT 1 FROM column_profile WHERE month=? LIMIT 1', (month,)):
            raise StopRun(f'Completa: el mes {month} no tiene perfil de calidad; no se sabe qué variables están rotas')
        return sorted(r[0] for r in db.query('SELECT variable FROM column_profile WHERE month=? AND broken=1',
                                             (month,)))

    def excluded_columns(self, month: int) -> list[str]:
        names = set(feature_names(self.ctx.store, self.feature_recipe, month))
        out = []
        for v in self.broken_variables(month):
            bases = [v] + ([f'{v}{PCT_SUFFIX}'] if is_money(v) else [])
            for b in bases:
                out += [c for c in (b, f'{b}_delta1', f'{b}_delta2') if c in names]
        return out
