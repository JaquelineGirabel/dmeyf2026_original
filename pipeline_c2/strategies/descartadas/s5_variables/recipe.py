"""S5: S4 + 17 variables nuevas (receta fe_v3), con su propia búsqueda de hiperparámetros.

S4 es S3 con las variables en pesos en las dos versiones (nominal y percentil del mes) y el modelo elegido por
ganancia (con el AUC como control). S5 suma a eso 17 variables nuevas (detalle en features/build.py, receta fe_v3),
cada una con lags y deltas:
  1. Fechas relativas al mes (8): las fechas de Visa y Master (fultimo_cierre, Fvencimiento, Finiciomora,
     fechaalta) son días del calendario y su valor depende más del mes que del cliente. <fecha>_rel = valor menos la
     mediana del mes: "este cliente está X días antes o después que los demás".
  2. Sumas que un árbol no arma solo (4): LightGBM corta de a una variable; si un cliente baja un poco en cada canal,
     ningún corte lo ve y la suma sí. ctrx_canales_total (transacciones de todos los canales, sin la app móvil, vacía
     hasta 201906), mtarjetas_consumo_total y mtarjetas_saldo_total (Visa + Master; en pesos y en percentil, como
     las demás en pesos), cproductos_con_uso.
  3. Valor sobre el máximo de los últimos 6 meses (5): "este cliente está al 30 % de su mejor mes", para
     ctrx_quarter, mcaja_ahorro, mtarjeta_visa_consumo, mpayroll y mcuentas_saldo.
Todo lo demás es S4: clase BAJA+1 y BAJA+2, undersampling 10 % por árbol, elección del modelo por ganancia en
201906–201909 con el AUC como control, corte por la ganancia promedio de esos 4 meses, test 201910.

Paso a paso (offline, solo datos 2019): búsqueda Optuna propia (entrena 201901–201908, valida 201909 con AUC, como la
de S1) → candidatos → rolling 201906–201909 con 20 semillas → modelo y corte → test 201910.
Producción, cada mes M: igual que S1 y S3 (últimos 10 meses con clase, M-11 … M-2).
"""
from strategies.descartadas.s4_ganancia.recipe import S4


class S5(S4):
    name = 's5_variables'
    title = 'S5 · S4 con variables nuevas'
    description = ('Como S4 (pesos nominales y percentil, modelo elegido por ganancia), con 17 variables nuevas y sus '
                   'lags y deltas: fechas relativas al mes, sumas entre canales y tarjetas, productos con uso, y valor '
                   'sobre el máximo de los últimos 6 meses. Búsqueda de hiperparámetros propia.')
    feature_recipe = 'fe_v3'
    model_family = 'us10_fe_v3'
    short = 'S5'
    trials_source = 's5_variables'    # su propia búsqueda
