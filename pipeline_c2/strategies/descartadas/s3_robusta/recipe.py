"""S3 (descartada el 2026-12-09): la receta de la Base con el modelo y el corte elegidos en el rolling 201906–201909.

Tomaba los candidatos de la búsqueda de la Base y elegía el de mayor AUC promedio en los 4 meses, con 20 semillas por
candidato y mes; uno más rápido ganaba si quedaba a menos de la variación entre semillas. Resultado: eligió el mismo
modelo que la Base (intento 99), con corte 3,3 % en vez de 3,2 %; test 201910: 286,2 ± 4,3 M por semilla (Base: 286,5).
Daba lo mismo que la Base: sirvió como verificación de que la regla de la Base elige bien.

Su código común (rolling, elección, test) está en strategies/completa/rolling.py. Sus resultados offline están en
store/descartadas/offline/s3_robusta/ y sus predicciones en store/descartadas/scores/s3_robusta/. Para volver a
correrla: registrarla en strategies/__init__.py y agregar 's3_robusta' a `strategies` en config/settings.py.
"""
from strategies.completa.rolling import RollingStrategy


class S3(RollingStrategy):
    name = 's3_robusta'
    title = 'S3 · Modelo elegido en 4 meses de 2019'
    description = ('La receta de la Base con el modelo elegido entre los mejores de su búsqueda mirando 4 meses de 2019 '
                   '(201906–201909) con 20 semillas; si uno más rápido es igual de bueno, gana el más rápido.')
    model_family = 'us10_v1'     # la misma familia que la Base: si gana su configuración, comparten modelos
    short = 'S3'
    trials_source = 'base'       # los candidatos salen de la búsqueda de la Base
    choice_rule = 'auc'
    offline_dir = 'descartadas/offline'
