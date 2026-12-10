"""S7: S4 reentrenada con los últimos 4 meses con clase, en vez de 10.

Lo único que cambia respecto de S4 es la ventana de entrenamiento, en todos los pasos:
  - búsqueda de Optuna propia: entrena 201905–201908 (4 meses) y valida 201909 con AUC. Los hiperparámetros que
    dependen del tamaño de los datos (mínimo de clientes por hoja, número de árboles) se eligen para 4 meses;
  - rolling 201906–201909: cada mes T entrena con T-5 … T-2 (201906 entrena 201901–201904, igual que S4, porque antes
    no hay datos);
  - test 201910: entrena 201905–201908;
  - producción, cada mes M: M-5 … M-2.
Todo lo demás es S4: pesos nominales y percentil (fe_v2), clase BAJA+1 y BAJA+2, undersampling 10 % por árbol,
elección del modelo por ganancia con el AUC como control, corte por la ganancia promedio de 201906–201909.

Qué puede ganar: cada semilla tarda menos (≈ 40 % de las filas de 10 meses), así que en los 15 minutos la elegida
promedia más semillas, y el modelo se adapta más rápido a cambios recientes. Qué puede perder: menos bajas por modelo
(más ruido). Con datos de 2019 la comparación es parcial: en el rolling, 201906 ya entrena con 4 meses en las dos
ventanas, y 201907–201909 comparan 4 meses contra 5, 6 y 7; el test 201910 compara 4 contra 8.
"""
from strategies.descartadas.s4_ganancia.recipe import S4


class S7(S4):
    name = 's7_ventana4'
    title = 'S7 · S4 con ventana de 4 meses'
    description = ('Como S4 (pesos nominales y percentil, modelo elegido por ganancia), pero cada modelo se entrena con '
                   'los últimos 4 meses con clase en vez de 10, también en su búsqueda de hiperparámetros propia '
                   '(201905–201908).')
    model_family = 'us10_fe_v2_4m'    # otra familia: sus tiempos por semilla no se mezclan con los de 10 meses
    short = 'S7'
    trials_source = 's7_ventana4'     # su propia búsqueda
    window = 4
