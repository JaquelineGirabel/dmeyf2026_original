"""Ingeniería de variables, mes a mes. Cada mes se calcula una sola vez y queda guardado en tres capas:

  store/features/<receta>/arreglado/<m>.parquet   paso 1: variables rotas reemplazadas por el valor del mes anterior
  store/features/<receta>/preparado/<m>.parquet   paso 2: variables en pesos convertidas en percentil dentro del mes
  store/features/<receta>/final/<m>.parquet       paso 3: + lag1, lag2, delta1, delta2 de cada variable

El mismo código arma los meses de entrenamiento (offline) y el mes nuevo (producción): no hay dos
implementaciones que puedan diferir. Para el mes m solo hacen falta las capas ya guardadas de m-1 y m-2.

Recetas (RECIPES):
  fe_v1  las variables en pesos se reemplazan por su percentil del mes (S1, S2, S3).
  fe_v2  las variables en pesos quedan en pesos (nominal) y se agrega su percentil como <variable>_pct; los dos
         llevan lags y deltas (S4, S6).
  fe_v3  fe_v2 + 17 variables nuevas (S5), calculadas sobre la capa arreglada (pesos nominales), con lags y deltas:
           - fechas relativas al mes: <fecha>_rel = valor - mediana del mes (las 8 fechas de Visa y Master);
           - sumas: ctrx_canales_total (transacciones de todos los canales), mtarjetas_consumo_total y
             mtarjetas_saldo_total (Visa + Master; como las demás en pesos, quedan en pesos y suman su
             percentil <variable>_pct), cproductos_con_uso;
           - <variable>_ratiomax6 = valor / máximo de los últimos 6 meses (el mes y los 5 anteriores que haya),
             para ctrx_quarter, mcaja_ahorro, mtarjeta_visa_consumo, mpayroll y mcuentas_saldo.

Detalle de cada paso (README, "Estrategia S1, paso a paso"):
  1. Variable rota en m (un solo valor para todos, cuando en 2019 normalmente tiene varios): cada cliente
     recibe su valor *arreglado* de m-1. Si no estaba en m-1, queda vacía.
  2. Variable en pesos (empieza con m, Master_m o Visa_m): positivos -> percentil entre los positivos del mes
     (0 a 1]; negativos -> menos el percentil entre los negativos (por tamaño); cero queda cero; vacío, vacío.
  3. lag k = valor preparado del cliente exactamente k meses antes (vacío si no estaba);
     delta k = valor de hoy - lag k.
"""
import json

from config import StopRun, add_months, log
from quality import is_money
from storage import commit, tmp_path, write_text_atomic

KEYS = ('numero_de_cliente', 'foto_mes')
LAGS = (1, 2)
RECIPES = {
    'fe_v1': {'rank_money': True, 'keep_nominal': False},
    'fe_v2': {'rank_money': True, 'keep_nominal': True},
    'fe_v3': {'rank_money': True, 'keep_nominal': True, 'extras': 'v1'},
}
PCT_SUFFIX = '_pct'

# ---- variables nuevas de fe_v3 (S5) ----
DATE_VARS = ['Visa_fultimo_cierre', 'Visa_Fvencimiento', 'Visa_Finiciomora', 'Visa_fechaalta',
             'Master_fultimo_cierre', 'Master_Fvencimiento', 'Master_Finiciomora', 'Master_fechaalta']
# Transacciones de todos los canales. Fuera: cmobile_app_trx (vacía hasta 201906: crearía un salto falso) y
# cpayroll_trx / cpayroll2_trx (acreditaciones de sueldo, no uso de un canal).
CHANNEL_TRX = ['ctarjeta_debito_transacciones', 'ctarjeta_visa_transacciones', 'ctarjeta_master_transacciones',
               'chomebanking_transacciones', 'ccajas_transacciones', 'ccallcenter_transacciones', 'catm_trx',
               'catm_trx_other']
CARD_CONSUMPTION = ['Visa_mconsumototal', 'Master_mconsumototal']
CARD_BALANCE = ['Visa_msaldototal', 'Master_msaldototal']
# Productos con uso en el mes (cada grupo suma 1 si alguna de sus columnas es > 0). Sin la app móvil (ver arriba).
PRODUCT_USE = [
    ['ctarjeta_debito_transacciones'], ['ctarjeta_visa_transacciones'], ['ctarjeta_master_transacciones'],
    ['cpayroll_trx', 'cpayroll2_trx'],
    ['cprestamos_personales', 'cprestamos_prendarios', 'cprestamos_hipotecarios'], ['cplazo_fijo'],
    ['cinversion1', 'cinversion2'],
    ['cseguro_vida', 'cseguro_auto', 'cseguro_vivienda', 'cseguro_accidentes_personales'],
    ['ccuenta_debitos_automaticos', 'ctarjeta_visa_debitos_automaticos', 'ctarjeta_master_debitos_automaticos'],
    ['chomebanking_transacciones'],
]
RATIO_VARS = ['ctrx_quarter', 'mcaja_ahorro', 'mtarjeta_visa_consumo', 'mpayroll', 'mcuentas_saldo']
RATIO_MONTHS = 6


def extra_columns() -> list[str]:
    return ([f'{v}_rel' for v in DATE_VARS]
            + ['ctrx_canales_total', 'mtarjetas_consumo_total', 'mtarjetas_saldo_total', 'cproductos_con_uso']
            + [f'{v}_ratiomax6' for v in RATIO_VARS])


EXTRA_MONEY = ['mtarjetas_consumo_total', 'mtarjetas_saldo_total']     # llevan percentil del mes, como las de pesos


def prepared_columns(names: list[str], opts: dict) -> list[str]:
    """Columnas de la capa preparada: las originales, el percentil aparte (fe_v2, fe_v3) y las variables nuevas
    (fe_v3)."""
    cols = list(names)
    if opts['keep_nominal']:
        cols += [f'{v}{PCT_SUFFIX}' for v in names if is_money(v)]
    if opts.get('extras'):
        cols += extra_columns()
        if opts['keep_nominal']:
            cols += [f'{v}{PCT_SUFFIX}' for v in EXTRA_MONEY]
    return cols


def _sum_sql(cols: list[str]) -> str:
    """Suma tratando el vacío como 0; vacía solo si todas están vacías."""
    any_value = 'coalesce(' + ', '.join(f'c."{c}"' for c in cols) + ')'
    total = ' + '.join(f'coalesce(c."{c}", 0)' for c in cols)
    return f'CASE WHEN {any_value} IS NULL THEN NULL ELSE {total} END'


def _extras_source(store, recipe, m, fixed_path) -> str:
    """SELECT con la capa arreglada del mes + las variables nuevas de fe_v3 (sobre valores nominales)."""
    months = [add_months(m, -k) for k in range(RATIO_MONTHS) if store.has_month(add_months(m, -k))]
    hist_cols = ', '.join(f'"{v}"' for v in RATIO_VARS)
    union = ' UNION ALL '.join(f'SELECT numero_de_cliente, {hist_cols} FROM {_q(_layer(store, recipe, "arreglado", mm))}'
                               for mm in months)
    maxes = ', '.join(f'max("{v}") AS "__mx_{v}"' for v in RATIO_VARS)
    medians = ', '.join(f'median("{v}") AS "__md_{v}"' for v in DATE_VARS)
    extras = [f'c."{v}" - med."__md_{v}" AS "{v}_rel"' for v in DATE_VARS]
    extras.append(f'{_sum_sql(CHANNEL_TRX)} AS ctrx_canales_total')
    extras.append(f'{_sum_sql(CARD_CONSUMPTION)} AS mtarjetas_consumo_total')
    extras.append(f'{_sum_sql(CARD_BALANCE)} AS mtarjetas_saldo_total')
    uses = ' + '.join('CASE WHEN ' + ' OR '.join(f'coalesce(c."{c}", 0) > 0' for c in group) + ' THEN 1 ELSE 0 END'
                      for group in PRODUCT_USE)
    extras.append(f'{uses} AS cproductos_con_uso')
    extras += [f'CASE WHEN h."__mx_{v}" > 0 THEN c."{v}" / h."__mx_{v}" END AS "{v}_ratiomax6"' for v in RATIO_VARS]
    return (f'(SELECT c.*, {", ".join(extras)} FROM {_q(fixed_path)} c '
            f'LEFT JOIN (SELECT numero_de_cliente, {maxes} FROM ({union}) GROUP BY 1) h '
            f'ON h.numero_de_cliente = c.numero_de_cliente '
            f'CROSS JOIN (SELECT {medians} FROM {_q(fixed_path)}) med)')


def _layer(store, recipe: str, layer: str, m: int):
    return store.root / 'features' / recipe / layer / f'{m}.parquet'


def final_path(store, recipe: str, m: int):
    return _layer(store, recipe, 'final', m)


def _check_spec(store, recipe: str, spec: dict):
    """Si la receta cambia, los archivos viejos no sirven: hay que avisar en vez de mezclarlos."""
    path = store.root / 'features' / recipe / 'receta.json'
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise StopRun(f'La receta de variables "{recipe}" cambió respecto de lo guardado. '
                          f'Usar otro nombre de receta o borrar store/features/{recipe}/.')
    else:
        write_text_atomic(path, json.dumps(spec, indent=2))


def _copy(con, sql: str, path):
    tmp = tmp_path(path)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    commit(tmp, path)


def _q(path) -> str:
    return f"read_parquet('{path.as_posix()}')"


def build_month(ctx, recipe: str, m: int) -> bool:
    """Asegura las tres capas del mes m (y de los meses anteriores que falten). Devuelve True si calculó algo."""
    store, db = ctx.store, ctx.db
    if recipe not in RECIPES:
        raise StopRun(f'Receta de variables desconocida: {recipe}')
    opts = RECIPES[recipe]
    names = [c['name'] for c in store.read_schema()['columns'] if c['name'] not in KEYS]
    spec = {'version': 1, 'variables': names, 'rank_money': opts['rank_money'], 'lags': list(LAGS),
            'broken_rule': 'valor arreglado del mes anterior'}
    if opts['keep_nominal']:
        spec['keep_nominal'] = True
    if opts.get('extras'):
        spec['extras'] = {'version': opts['extras'], 'columns': extra_columns(), 'channels': CHANNEL_TRX,
                          'products': PRODUCT_USE, 'ratio_months': RATIO_MONTHS}
    _check_spec(store, recipe, spec)
    if final_path(store, recipe, m).exists():
        return False
    if not store.has_month(m):
        raise StopRun(f'Falta el mes {m} en la historia para calcular variables')

    con = ctx.duckdb()
    # Capas 1 y 2 de m-2, m-1 y m (las de meses anteriores ya existen o se calculan acá, en orden).
    for k in (2, 1, 0):
        mm = add_months(m, -k)
        if store.has_month(mm):
            _build_prepared(con, store, db, recipe, mm, names, opts)

    # Capa 3: lags y deltas sobre la capa preparada.
    cur = _q(_layer(store, recipe, 'preparado', m))
    joins, select = [], ['c.numero_de_cliente', 'c.foto_mes']
    for k in LAGS:
        p = _layer(store, recipe, 'preparado', add_months(m, -k))
        src = _q(p) if p.exists() else f'(SELECT * FROM {cur} WHERE false)'
        joins.append(f'LEFT JOIN {src} l{k} ON l{k}.numero_de_cliente = c.numero_de_cliente')
    for v in prepared_columns(names, opts):
        q = f'"{v}"'
        select.append(f'CAST(c.{q} AS FLOAT) AS {q}')
        for k in LAGS:
            select.append(f'CAST(l{k}.{q} AS FLOAT) AS "{v}_lag{k}"')
        for k in LAGS:
            select.append(f'CAST(c.{q} - l{k}.{q} AS FLOAT) AS "{v}_delta{k}"')
    _copy(con, f'SELECT {", ".join(select)} FROM {cur} c {" ".join(joins)} ORDER BY c.numero_de_cliente',
          final_path(store, recipe, m))
    con.close()
    return True


def _build_prepared(con, store, db, recipe, m, names, opts):
    fixed_path = _layer(store, recipe, 'arreglado', m)
    prepared_path = _layer(store, recipe, 'preparado', m)
    if not fixed_path.exists():
        broken = {r[0] for r in db.query('SELECT variable FROM column_profile WHERE month=? AND broken=1', (m,))}
        if not db.query('SELECT 1 FROM column_profile WHERE month=? LIMIT 1', (m,)):
            raise StopRun(f'El mes {m} no tiene perfil de calidad: no se sabe qué variables están rotas')
        prev = _layer(store, recipe, 'arreglado', add_months(m, -1))
        if not prev.exists() and store.has_month(add_months(m, -1)):
            # el arreglo encadena meses: primero el mes anterior
            _build_prepared(con, store, db, recipe, add_months(m, -1), names, opts)
        raw = _q(store.raw_path(m))
        if broken and prev.exists():
            cols = ', '.join(f'p."{v}" AS "{v}"' if v in broken else f'c."{v}"' for v in names)
            sql = (f'SELECT c.numero_de_cliente, c.foto_mes, {cols} FROM {raw} c '
                   f'LEFT JOIN {_q(prev)} p ON p.numero_de_cliente = c.numero_de_cliente ORDER BY c.numero_de_cliente')
        else:
            sql = f'SELECT * FROM {raw} ORDER BY numero_de_cliente'
        _copy(con, sql, fixed_path)
        if broken:
            log.info(f'{m}: {len(broken)} variables rotas reemplazadas por el valor del mes anterior')
    if not prepared_path.exists():
        source = _q(fixed_path)
        if opts.get('extras'):
            # el máximo de 6 meses necesita la capa arreglada de los 5 meses anteriores: primero esos meses, en orden
            for k in range(RATIO_MONTHS - 1, 0, -1):
                mm = add_months(m, -k)
                if store.has_month(mm) and not _layer(store, recipe, 'arreglado', mm).exists():
                    _build_prepared(con, store, db, recipe, mm, names, opts)
            source = _extras_source(store, recipe, m, fixed_path)
        cols = []
        for v in names:
            q = f'"{v}"'
            if opts['rank_money'] and is_money(v):
                rank = (f'CASE WHEN {q} > 0 THEN cume_dist() OVER (PARTITION BY {q} > 0 ORDER BY {q}) '
                        f'WHEN {q} < 0 THEN -cume_dist() OVER (PARTITION BY {q} < 0 ORDER BY {q} DESC) '
                        f'ELSE {q} END')
                if opts['keep_nominal']:
                    cols.append(q)
                    cols.append(f'{rank} AS "{v}{PCT_SUFFIX}"')
                else:
                    cols.append(f'{rank} AS {q}')
            else:
                cols.append(q)
        if opts.get('extras'):
            for v in extra_columns():
                q = f'"{v}"'
                if opts['rank_money'] and v in EXTRA_MONEY:
                    rank = (f'CASE WHEN {q} > 0 THEN cume_dist() OVER (PARTITION BY {q} > 0 ORDER BY {q}) '
                            f'WHEN {q} < 0 THEN -cume_dist() OVER (PARTITION BY {q} < 0 ORDER BY {q} DESC) '
                            f'ELSE {q} END')
                    if opts['keep_nominal']:
                        cols.append(q)
                        cols.append(f'{rank} AS "{v}{PCT_SUFFIX}"')
                    else:
                        cols.append(f'{rank} AS {q}')
                else:
                    cols.append(q)
        _copy(con, f'SELECT numero_de_cliente, foto_mes, {", ".join(cols)} FROM {source} '
                   f'ORDER BY numero_de_cliente', prepared_path)
