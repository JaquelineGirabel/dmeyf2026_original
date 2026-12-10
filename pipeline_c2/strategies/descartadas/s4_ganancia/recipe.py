"""S4 (descartada el 2026-12-09): la Completa sin el tratamiento de las variables rotas del mes.

Variables en pesos en nominal y percentil (fe_v2), modelo elegido por ganancia en el rolling 201906–201909 (15
semillas por candidato y mes) con el AUC como control. Resultado: intento 19, corte 3,5 %; test 201910: 292,6 ± 4,7 M
por semilla. En los meses sin variables rotas es exactamente el modelo de la Completa, así que dejó de correr.

Su búsqueda de hiperparámetros es la que usa la Completa: se movió a la Completa (store/offline/completa/optuna.db y la
tabla offline 'completa'). Sus predicciones del rolling (copiadas en la Completa en los meses sin rotas) están en
store/descartadas/offline/s4_ganancia/ y sus predicciones mensuales en store/descartadas/scores/s4_ganancia/.
Para volver a correrla: registrarla en strategies/__init__.py y agregar 's4_ganancia' a `strategies` en
config/settings.py.
"""
from strategies.completa.rolling import RollingStrategy


class S4(RollingStrategy):
    name = 's4_ganancia'
    title = 'S4 · Elegida por ganancia, pesos nominales y percentil'
    description = ('La receta de la Base con las variables en pesos en las dos versiones (nominal y percentil del mes) '
                   'y el modelo elegido por ganancia en 201906–201909, con el AUC como control.')
    feature_recipe = 'fe_v2'
    model_family = 'us10_fe_v2'
    short = 'S4'
    trials_source = 'completa'        # la búsqueda (es la misma: valida 201909, sin variables rotas)
    choice_rule = 'ganancia'
    rolling_seeds = 15
    offline_dir = 'descartadas/offline'
