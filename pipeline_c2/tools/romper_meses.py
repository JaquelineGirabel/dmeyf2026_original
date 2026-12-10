"""Arma versiones rotas de 202007 y 202008 para probar los chequeos del pipeline y lo que muestra el dashboard.

    python tools/romper_meses.py --permitir-meses-de-clase [--fuente <crudo>] [--destino <carpeta>]
        por defecto: data/competencia_02_crudo.csv.gz  ->  ../meses rotos/

Cada variante queda en su propia carpeta, con el archivo ya nombrado <yyyymm>.csv (listo para copiar a input/) y un
QUE_TIENE.md con lo que se rompió y lo que debería mostrar el pipeline. El índice y el protocolo de prueba están en
LEEME.md, en la carpeta de destino.

Los meses 202007 y 202008 son los de la clase: este script solo los copia y los rompe de forma mecánica (no mira
sus valores ni sus clases para decidir nada). Por eso pide --permitir-meses-de-clase, igual que make_inputs.py.
Todo es reproducible: los clientes y filas afectados salen de un generador con semilla fija.

La DuckDB usa 2 hilos y 3 GB de memoria, para poder correrlo con otra tarea pesada en la máquina.
"""
import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SEED = 20261208
SALDOS = ['mcuentas_saldo', 'mcaja_ahorro', 'mcuenta_corriente', 'mcaja_ahorro_adicional',
          'mcuenta_corriente_adicional', 'mplazo_fijo_pesos']
PLACEHOLDER = '\x1f'       # se reemplaza por una coma suelta al escribir (para comas sin comillas)


# ---------------------------------------------------------------- utilidades
def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def connect(tmp: Path):
    con = duckdb.connect()
    con.execute('SET threads=2')
    con.execute("SET memory_limit='3GB'")
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    con.execute('SET preserve_insertion_order=true')
    con.execute('SET enable_progress_bar=false')
    return con


def write(con, select_sql: str, path: Path, header, delim=',', bom=False, crlf=False, blank_tail=0,
          cut_last_field=frozenset()):
    """Escribe el resultado de select_sql. header: lista de nombres (se escribe tal cual, aunque se repitan) o None
    (sin encabezado). cut_last_field: números de fila de datos (desde 0) a las que se les saca el último campo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    con.execute(f"COPY ({select_sql}) TO '{tmp.as_posix()}' (HEADER false, DELIMITER '{delim}')")
    nl = b'\r\n' if crlf else b'\n'
    with open(tmp, 'rb') as fi, open(path, 'wb') as fo:
        if bom:
            fo.write(b'\xef\xbb\xbf')
        if header is not None:
            fo.write(delim.join(header).encode() + nl)
        for i, line in enumerate(fi):
            line = line.rstrip(b'\r\n').replace(PLACEHOLDER.encode(), b',')
            if i in cut_last_field:
                line = line.rsplit(delim.encode(), 1)[0]
            fo.write(line + nl)
        fo.write(nl * blank_tail)
    tmp.unlink()
    n = sum(1 for _ in open(path, 'rb'))
    return n


def describe(folder: Path, title: str, broken: list[str], expected: list[str], notes: list[str] = ()):
    lines = [f'# {title}', '', '## Qué tiene roto', ''] + [f'- {b}' for b in broken]
    lines += ['', '## Qué debería mostrar el pipeline', '',
              'Según el código al 2026-12-08 (la prueba lo confirma o no):', ''] + [f'- {e}' for e in expected]
    if notes:
        lines += ['', '## Notas', ''] + [f'- {x}' for x in notes]
    lines += ['', f'Uso: copiar `{next(folder.glob("*.csv")).name}` de esta carpeta a `input/` y procesarlo desde el '
              'dashboard.', '']
    (folder / 'QUE_TIENE.md').write_text('\n'.join(lines))


# ---------------------------------------------------------------- variantes
def v0(con, cols, m, dest):
    f = dest / f'{m}_v0_control' / f'{m}.csv'
    n = write(con, f'SELECT {", ".join(q(c) for c in cols)} FROM b{m} ORDER BY CAST(numero_de_cliente AS BIGINT)',
              f, cols)
    describe(f.parent, f'{m} · v0 · control (sin tocar)',
             ['Nada: es el mes tal como está en el crudo, con el formato de la consigna.'],
             ['Ninguna alerta de formato ni de columnas.',
              'Las alertas que aparezcan acá (por ejemplo, PSI alto en variables en pesos por la inflación) son las '
              'normales del mes: sirven de referencia para leer las otras variantes.'])
    return n


def v1(con, cols, rng, dest):
    """Formato y estructura: todo junto, el archivo se debería poder procesar."""
    m = 202007
    ids = con.execute('SELECT CAST(numero_de_cliente AS BIGINT) FROM b202007').fetchnumpy()
    ids = np.sort(next(iter(ids.values())))
    pick = rng.permutation(ids)
    used = 0

    def take(k):
        nonlocal used
        out = pick[used:used + k]
        used += k
        return out
    sci_ok, sci_lossy, empty_ids, text_ids, dec_ids = take(40), take(10), take(10), take(5), take(5)
    ar, na, dash, half, dups = take(int(0.02 * len(ids))), take(int(0.01 * len(ids))), take(int(0.01 * len(ids))), \
        take(int(0.01 * len(ids))), take(200)
    new_id = {int(i): f'{i:.{len(str(i)) - 1}e}' for i in sci_ok}
    new_id |= {int(i): f'{i:.4e}' for i in sci_lossy}
    new_id |= {int(i): '' for i in empty_ids} | {int(i): 'abc' for i in text_ids} | {int(i): f'{i}.5' for i in dec_ids}
    con.register('id_nuevo', pd.DataFrame({'id': list(new_id), 'v': list(new_id.values())}))
    rent = con.execute(f"SELECT CAST(numero_de_cliente AS BIGINT) AS id, TRY_CAST(mrentabilidad AS DOUBLE) AS x "
                       f"FROM b202007 WHERE CAST(numero_de_cliente AS BIGINT) IN ({','.join(map(str, ar))})").df()
    rent = rent.dropna()
    rent['v'] = [f'{x:,.2f}'.replace(',', '#').replace('.', ',').replace('#', '.') for x in rent.x]   # 1.234,56
    con.register('rent_ar', rent[['id', 'v']])
    for name, arr in [('con_na', na), ('con_guion', dash), ('con_medio', half), ('repetidos', dups)]:
        con.register(name, pd.DataFrame({'id': arr.astype('int64')}))
    con.execute("CREATE OR REPLACE TABLE de_junio AS SELECT * FROM b202006 USING SAMPLE reservoir(300 ROWS) "
                f"REPEATABLE ({SEED % 1000})")

    drop = {'mcaja_ahorro', 'ccajeros_propios_descuentos'}
    keep = [c for c in cols if c not in drop]
    order = list(rng.permutation(keep))
    expr = {c: q(c) for c in keep}
    expr['numero_de_cliente'] = ('CASE WHEN _src = 0 AND n.id IS NOT NULL THEN n.v ELSE u.numero_de_cliente END')
    expr['mrentabilidad'] = 'CASE WHEN _src = 0 AND r.id IS NOT NULL THEN r.v ELSE u.mrentabilidad END'
    expr['mcomisiones'] = "CASE WHEN _src = 0 AND a.id IS NOT NULL THEN 'N/A' ELSE u.mcomisiones END"
    expr['mactivos_margen'] = "CASE WHEN _src = 0 AND g.id IS NOT NULL THEN '-' ELSE u.mactivos_margen END"
    expr['cproductos'] = "CASE WHEN _src = 0 AND h.id IS NOT NULL THEN u.cproductos || '.5' ELSE u.cproductos END"
    expr['cliente_antiguedad'] = "CASE WHEN u.cliente_antiguedad IS NULL THEN NULL ELSE u.cliente_antiguedad || '.0' END"
    # nombres intercambiados: la columna que se llama mcuentas_saldo trae mtarjeta_visa_consumo y al revés
    expr['mcuentas_saldo'], expr['mtarjeta_visa_consumo'] = 'u.mtarjeta_visa_consumo', 'u.mcuentas_saldo'
    header_of = {c: c for c in keep}
    header_of['cliente_edad'], header_of['Visa_status'] = ' Cliente_Edad', 'VISA_STATUS'
    out_cols = ['Unnamed: 0'] + order[:5] + ['cproductos'] + order[5:] + ['clase_ternaria']   # cproductos repetida
    select = []
    for i, c in enumerate(out_cols):
        if c == 'Unnamed: 0':
            select.append('CAST(row_number() OVER (ORDER BY _orden, _src) - 1 AS VARCHAR) AS c0')
        elif c == 'clase_ternaria':
            select.append(f"'CONTINUA' AS c{i}")
        else:
            select.append(f'{expr[c]} AS c{i}')
    header = [('Unnamed: 0' if c == 'Unnamed: 0' else 'clase_ternaria' if c == 'clase_ternaria' else header_of[c])
              for c in out_cols]
    sql = f"""
        WITH u AS (
            SELECT 0 AS _src, CAST(numero_de_cliente AS BIGINT) AS _orden, * FROM b202007
            UNION ALL SELECT 1, CAST(numero_de_cliente AS BIGINT), * FROM b202007
                      WHERE CAST(numero_de_cliente AS BIGINT) IN (SELECT id FROM repetidos)
            UNION ALL SELECT 2, CAST(numero_de_cliente AS BIGINT), * FROM de_junio)
        SELECT {', '.join(select)}
        FROM u LEFT JOIN id_nuevo n ON n.id = u._orden LEFT JOIN rent_ar r ON r.id = u._orden
               LEFT JOIN con_na a ON a.id = u._orden LEFT JOIN con_guion g ON g.id = u._orden
               LEFT JOIN con_medio h ON h.id = u._orden
        ORDER BY _orden, _src"""
    f = dest / '202007_v1_formato' / '202007.csv'
    n = write(con, sql, f, header, bom=True, crlf=True, blank_tail=2)
    describe(f.parent, '202007 · v1 · formato y estructura (se debería poder procesar)', [
        'Marca BOM al inicio y fin de línea de Windows (CRLF); dos líneas vacías al final.',
        'Columnas en otro orden; una columna índice `Unnamed: 0` al principio y `clase_ternaria` (= CONTINUA) al '
        'final.',
        'Faltan `mcaja_ahorro` (de las más importantes) y `ccajeros_propios_descuentos` (menor).',
        '`cproductos` aparece dos veces en el encabezado.',
        'Encabezado ` Cliente_Edad` (espacio y mayúsculas) y `VISA_STATUS` (mayúsculas).',
        '**Nombres intercambiados:** la columna `mcuentas_saldo` trae los valores de `mtarjeta_visa_consumo` y al '
        'revés.',
        f'`mrentabilidad` con formato argentino (`1.234,56`, entre comillas) en {len(rent):,} filas (2 %).',
        f'`mcomisiones` = `N/A` y `mactivos_margen` = `-` en {len(na):,} filas cada una (1 %).',
        f'`cproductos` con decimales (`3.5`) en {len(half):,} filas (1 %).',
        '`cliente_antiguedad` escrita como `12.0` en todas las filas (válido: no debería avisar).',
        '200 clientes repetidos (fila duplicada exacta).',
        '50 números de cliente en notación científica: 40 exactos (`2.9183981e+07`) y 10 que pierden dígitos '
        '(`2.9184e+07`).',
        '20 números de cliente inválidos: 10 vacíos, 5 `abc`, 5 con decimales (`29183981.5`).',
        '300 filas de 202006 (`foto_mes` = 202006) mezcladas.',
    ], [
        'Se procesa (no se detiene).',
        'Archivo: aviso de filas de otro mes (300 de 202006), cuarentena grave de 20 números de cliente '
        '(store/cuarentena/202007.csv), aviso de 50 en notación científica (de ellos, unos 10 no estaban en 202006), '
        'aviso de clientes repetidos.',
        'Columnas: faltan 2 (grave por `mcaja_ahorro`), sobran `Unnamed: 0` y `clase_ternaria`, 2 nombres '
        'normalizados, `cproductos` repetida, valores no numéricos en 3 columnas, decimales en `cproductos`, y '
        '**`mcuentas_saldo ↔ mtarjeta_visa_consumo` intercambiadas** (grave: las dos están entre las más '
        'importantes). No debería avisar por `cliente_antiguedad`.',
        'Variables rotas: `mcaja_ahorro` (creada vacía, un solo valor) y `ccajeros_propios_descuentos`.',
    ], ['Los 20 clientes en cuarentena y los 10 que pierden dígitos no aparecen como tales en 202007: en la clase de '
        '202005 cuentan como bajas. Es un efecto chico (30 de unos 150.000).'])
    return n


def v1_fatal(con, cols, rng, dest):
    out = []
    plain = ', '.join(q(c) for c in cols)
    order = 'ORDER BY CAST(numero_de_cliente AS BIGINT)'
    # b) punto y coma y coma decimal (exportación de Excel en castellano)
    f = dest / '202007_v1b_punto_y_coma' / '202007.csv'
    sel = ', '.join(f"replace({q(c)}, '.', ',')" for c in cols)
    out.append(write(con, f'SELECT {sel} FROM b202007 {order}', f, cols, delim=';'))
    describe(f.parent, '202007 · v1b · separador punto y coma', [
        'Separador `;` y coma decimal en todos los valores (como lo exporta Excel en castellano).'],
        ['Se detiene en leer_archivo: "El encabezado tiene una sola columna: el separador no es coma, como pide la '
         'consigna (parece ser \";\")". No hay salida.'])
    # c) sin encabezado
    f = dest / '202007_v1c_sin_encabezado' / '202007.csv'
    out.append(write(con, f'SELECT {plain} FROM b202007 {order}', f, None))
    describe(f.parent, '202007 · v1c · sin encabezado', ['La primera fila ya es un cliente.'],
             ['Se detiene en leer_archivo: "La primera fila son datos y no nombres de columnas: el archivo no tiene '
              'encabezado". No hay salida.'])
    # d) comas decimales sin comillas en una columna
    f = dest / '202007_v1d_comas_sin_comillas' / '202007.csv'
    sel = ', '.join(f"replace({q(c)}, '.', '{PLACEHOLDER}')" if c == 'mrentabilidad' else q(c) for c in cols)
    out.append(write(con, f'SELECT {sel} FROM b202007 {order}', f, cols))
    describe(f.parent, '202007 · v1d · comas decimales sin comillas', [
        '`mrentabilidad` con coma decimal y sin comillas (`1234,56`): cada fila con decimales tiene un campo de más.'],
        ['Se detiene en leer_archivo con el motivo: cuántas filas no tienen los campos del encabezado, un ejemplo de '
         'línea y la causa probable (comas decimales sin comillas). Antes del cambio del 2026-12-08 terminaba en un '
         'error técnico de DuckDB. No hay salida.'])
    # e) pocas filas cortadas (se apartan y el mes sigue)
    n = con.execute('SELECT count(*) FROM b202007').fetchone()[0]
    cut = frozenset(int(i) for i in rng.choice(n, 150, replace=False))
    f = dest / '202007_v1e_filas_cortadas' / '202007.csv'
    out.append(write(con, f'SELECT {plain} FROM b202007 {order}', f, cols, cut_last_field=cut))
    describe(f.parent, '202007 · v1e · 150 filas con un campo menos', [
        '150 filas (0,1 %) elegidas al azar perdieron su último campo, como en una transmisión que se cortó.'],
        ['Se procesa. Alerta grave en Archivo: 150 filas mal formadas, apartadas en '
         'store/cuarentena/202007_lineas.csv (debajo del 1 % tolerado).'],
        ['Esos 150 clientes no aparecen en 202007: en la clase de 202005 cuentan como bajas.'])
    return out


def v2(con, cols, rng, dest):
    ids = next(iter(con.execute('SELECT CAST(numero_de_cliente AS BIGINT) FROM b202007').fetchnumpy().values()))
    half = rng.choice(ids, len(ids) // 2, replace=False)
    third = rng.choice(ids, int(0.35 * len(ids)), replace=False)
    con.register('mitad', pd.DataFrame({'id': half.astype('int64')}))
    con.register('tercio', pd.DataFrame({'id': third.astype('int64')}))
    expr = {c: f'b.{q(c)}' for c in cols}
    expr['ctrx_quarter'] = "'0'"
    expr['mcaja_ahorro'] = "CASE WHEN h.id IS NOT NULL THEN '0' ELSE b.mcaja_ahorro END"
    expr['Visa_status'] = 'CASE WHEN t.id IS NOT NULL THEN NULL ELSE b.Visa_status END'
    sql = (f'SELECT {", ".join(expr[c] for c in cols)} FROM b202007 b '
           'LEFT JOIN mitad h ON h.id = CAST(b.numero_de_cliente AS BIGINT) '
           'LEFT JOIN tercio t ON t.id = CAST(b.numero_de_cliente AS BIGINT) ORDER BY CAST(b.numero_de_cliente AS BIGINT)')
    f = dest / '202007_v2_variables_rotas' / '202007.csv'
    n = write(con, sql, f, cols)
    describe(f.parent, '202007 · v2 · variables importantes rotas, total y parcialmente', [
        '`ctrx_quarter` (la más importante, 19 %) = 0 para todos los clientes.',
        '`mcaja_ahorro` (9,6 %) = 0 para la mitad de los clientes, elegidos al azar.',
        '`Visa_status` (6,9 %) vacía para el 35 % de los clientes, elegidos al azar.',
    ], [
        '`ctrx_quarter`: variable rota, grave (está entre las más importantes). Todas las estrategias la arreglan '
        'con el valor del mes anterior; S6 entrena el modelo del mes sin su valor actual ni sus deltas.',
        '`mcaja_ahorro`: NO es "rota" para la regla actual (tiene más de un valor). Solo debería aparecer en el PSI, '
        'mezclada con las variables en pesos que ya salen altas por la inflación. Hueco conocido.',
        '`Visa_status`: aviso de faltantes inesperados (si supera en 10 puntos el máximo de 2019), no grave aunque '
        'sea importante. Hueco conocido.',
    ])
    return n


def v3(con, cols, rng, dest):
    expr = {c: q(c) for c in cols}
    for c in SALDOS:
        expr[c] = (f'CASE WHEN TRY_CAST({q(c)} AS DOUBLE) IS NULL THEN {q(c)} '
                   f'ELSE CAST(round(TRY_CAST({q(c)} AS DOUBLE) / 1000, 2) AS VARCHAR) END')
    f = dest / '202007_v3_unidades' / '202007.csv'
    n = write(con, f'SELECT {", ".join(expr[c] for c in cols)} FROM b202007 ORDER BY CAST(numero_de_cliente AS BIGINT)',
              f, cols)
    describe(f.parent, '202007 · v3 · saldos en miles de pesos', [
        'Seis variables de saldos llegan divididas por 1.000 (como si la fuente pasara a informar miles de pesos): '
        + ', '.join(f'`{c}`' for c in SALDOS) + '.'],
        ['Ningún chequeo de formato ni de columnas avisa (son números válidos).',
         'Solo el PSI las marca, con el texto "esperable por inflación": queda escondido. Hueco conocido.',
         'Efecto esperado en los modelos: S1 y S3 usan el percentil dentro del mes, que no cambia con la escala, así '
         'que casi no deberían notarlo. S4 y S6 también usan el valor nominal y sus deltas contra 202006, que quedan '
         'mal.'])
    return n


def stale(con, cols, m, prev, share, rng, table):
    """Tabla con los ids de `share` de los clientes de m que también están en prev (llevan su fila de prev)."""
    both = next(iter(con.execute(f'SELECT CAST(numero_de_cliente AS BIGINT) FROM b{m} WHERE numero_de_cliente IN '
                                 f'(SELECT numero_de_cliente FROM b{prev})').fetchnumpy().values()))
    pick = rng.choice(both, int(share * len(both)), replace=False)
    con.register(table, pd.DataFrame({'id': pick.astype('int64')}))
    return len(pick)


def v4(con, cols, rng, dest):
    k = stale(con, cols, 202007, 202006, 0.30, rng, 'viejos')
    expr = ', '.join("'202007'" if c == 'foto_mes' else f'CASE WHEN s.id IS NOT NULL THEN p.{q(c)} ELSE b.{q(c)} END'
                     for c in cols)
    sql = (f'SELECT {expr} FROM b202007 b LEFT JOIN viejos s ON s.id = CAST(b.numero_de_cliente AS BIGINT) '
           'LEFT JOIN b202006 p ON p.numero_de_cliente = b.numero_de_cliente ORDER BY CAST(b.numero_de_cliente AS BIGINT)')
    f = dest / '202007_v4_desactualizado' / '202007.csv'
    n = write(con, sql, f, cols)
    describe(f.parent, '202007 · v4 · mes desactualizado para el 30 % de los clientes', [
        f'{k:,} clientes (30 % de los que también están en 202006, al azar) traen exactamente su fila de 202006, con '
        '`foto_mes` = 202007, como si la fuente no se hubiera actualizado para ellos.'],
        ['Hoy no debería detectarse: no hay variables constantes y la distribución casi no cambia.',
         'Efecto: los deltas de esos clientes dan 0 y parecen clientes estables; también ensucia los lags de 202008.',
         'Referencia medida en la historia: el 0 % de los clientes repite su fila del mes anterior.'])
    return n


def v5(con, cols, rng, dest):
    ids = np.sort(next(iter(con.execute('SELECT CAST(numero_de_cliente AS BIGINT) FROM b202007').fetchnumpy().values())))
    k = int(0.08 * len(ids))
    start = int(0.40 * len(ids))
    block = ids[start:start + k]
    rest = np.setdiff1d(ids, block)
    changed = rng.choice(rest, int(0.03 * len(ids)), replace=False)
    taken = set(ids.tolist())
    mapping = {}
    for i in changed:
        s = str(i)
        for d in range(1, 10):
            new = int(s[:-1] + str((int(s[-1]) + d) % 10))
            if new not in taken:
                mapping[int(i)] = new
                taken.add(new)
                break
    con.register('bloque', pd.DataFrame({'id': block.astype('int64')}))
    con.register('cambio', pd.DataFrame({'id': list(mapping), 'nuevo': list(mapping.values())}).astype('int64'))
    expr = ', '.join('CAST(coalesce(c.nuevo, CAST(b.numero_de_cliente AS BIGINT)) AS VARCHAR)' if c == 'numero_de_cliente'
                     else f'b.{q(c)}' for c in cols)
    sql = (f'SELECT {expr} FROM b202007 b LEFT JOIN cambio c ON c.id = CAST(b.numero_de_cliente AS BIGINT) '
           'WHERE CAST(b.numero_de_cliente AS BIGINT) NOT IN (SELECT id FROM bloque) '
           'ORDER BY coalesce(c.nuevo, CAST(b.numero_de_cliente AS BIGINT))')
    f = dest / '202007_v5_clientes' / '202007.csv'
    n = write(con, sql, f, cols)
    describe(f.parent, '202007 · v5 · clientes faltantes y números de cliente cambiados', [
        f'Falta un bloque contiguo de {len(block):,} números de cliente (8 %: del {block[0]} al {block[-1]}), como '
        'una partición de la extracción que falló.',
        f'{len(mapping):,} clientes (3 %) tienen el último dígito del número cambiado (pasan a ser clientes "nuevos").'],
        ['Hoy no debería detectarse: no hay control de cuántos clientes de 202006 faltan en 202007.',
         f'Efecto: el cálculo de clases marca a los ≈ {len(block) + len(mapping):,} clientes que "desaparecen" como '
         'BAJA+2 de 202005 (las reales son unas 600 por mes): la ganancia y el AUC reales de 202005 que muestra el '
         'dashboard quedan mal. Los "nuevos" no tienen lags.',
         'Referencia medida en la historia: del mes anterior faltan entre 0,3 % y 0,6 % de los clientes, y el 97–99 % '
         'de los clientes del mes ya estaba el mes anterior.'])
    return n


def m8(con, cols, rng, dest):
    k = stale(con, cols, 202008, 202007, 0.10, rng, 'viejos8')
    ids = next(iter(con.execute('SELECT CAST(numero_de_cliente AS BIGINT) FROM b202008').fetchnumpy().values()))
    con.register('cuarenta', pd.DataFrame({'id': rng.choice(ids, int(0.40 * len(ids)), replace=False).astype('int64')}))
    expr = {}
    for c in cols:
        base = f'CASE WHEN s.id IS NOT NULL THEN p.{q(c)} ELSE b.{q(c)} END'
        expr[c] = "'202008'" if c == 'foto_mes' else base
    expr['mcaja_ahorro'] = "'0'"
    expr['Visa_status'] = 'NULL'
    expr['ctrx_quarter'] = f"CASE WHEN f.id IS NOT NULL THEN '0' ELSE {expr['ctrx_quarter']} END"
    order = list(rng.permutation(cols))
    sql = (f'SELECT CAST(row_number() OVER (ORDER BY CAST(b.numero_de_cliente AS BIGINT)) - 1 AS VARCHAR), '
           f'{", ".join(expr[c] for c in order)} FROM b202008 b '
           'LEFT JOIN viejos8 s ON s.id = CAST(b.numero_de_cliente AS BIGINT) '
           'LEFT JOIN b202007 p ON p.numero_de_cliente = b.numero_de_cliente '
           'LEFT JOIN cuarenta f ON f.id = CAST(b.numero_de_cliente AS BIGINT) '
           'ORDER BY CAST(b.numero_de_cliente AS BIGINT)')
    f = dest / '202008_combinado' / '202008.csv'
    n = write(con, sql, f, ['Unnamed: 0'] + order)
    describe(f.parent, '202008 · combinado (varias fallas a la vez, como podría venir en la clase)', [
        '`mcaja_ahorro` = 0 y `Visa_status` vacía para todos los clientes (rotas del todo, las dos importantes).',
        '`ctrx_quarter` = 0 para el 40 % de los clientes (rota en parte).',
        f'{k:,} clientes (10 % de los que también están en 202007) traen su fila de 202007 sin cambios.',
        'Columnas en otro orden y una columna índice `Unnamed: 0`.'],
        ['Se procesa. Archivo y formato sin problemas; aviso de columna sobrante (`Unnamed: 0`).',
         '`mcaja_ahorro` y `Visa_status`: variables rotas, grave. Las arreglan todas las estrategias y S6 entrena sin '
         'ellas.',
         '`ctrx_quarter` al 40 %: hoy solo la marcaría el PSI. Hueco conocido.',
         'Las filas repetidas de 202007: hoy no se detectan. Hueco conocido.'],
        ['Necesita 202007 en la historia. Las filas repetidas se copian del 202007 sin tocar (v0): para que sean '
         'idénticas al mes anterior, el último 202007 procesado tiene que ser el v0.'])
    return n


INDEX = """# Meses rotos para probar el pipeline

Generados con `python tools/romper_meses.py --permitir-meses-de-clase` (pipeline_c2), semilla {seed}, el {date}.
Cada carpeta tiene el archivo ya nombrado `<yyyymm>.csv`, listo para copiar a `input/`, y un `QUE_TIENE.md` con lo
que tiene roto y lo que debería mostrar el pipeline.

| Carpeta | Qué prueba | ¿Se procesa? |
|---|---|---|
| `202007_v0_control` | 202007 sin tocar: referencia de las alertas normales del mes | sí |
| `202007_v1_formato` | formato y estructura (BOM, CRLF, columnas faltantes, sobrantes, repetidas, intercambiadas, texto en números, decimales en enteros, ids raros, filas de otro mes, repetidos) | sí |
| `202007_v1b_punto_y_coma` | separador `;` | no: se detiene con motivo |
| `202007_v1c_sin_encabezado` | sin encabezado | no: se detiene con motivo |
| `202007_v1d_comas_sin_comillas` | comas decimales sin comillas | no: se detiene con motivo |
| `202007_v1e_filas_cortadas` | 150 filas con un campo menos | sí, las aparta |
| `202007_v2_variables_rotas` | variables importantes rotas del todo y en parte | sí |
| `202007_v3_unidades` | saldos en miles de pesos | sí |
| `202007_v4_desactualizado` | 30 % de los clientes con su fila de 202006 | sí |
| `202007_v5_clientes` | 8 % de clientes faltantes y 3 % con el número cambiado | sí |
| `202008_v0_control` | 202008 sin tocar | sí |
| `202008_combinado` | varias fallas a la vez | sí |

## Protocolo de prueba (cuando termine el train)

1. Copiar a `input/` el `202007.csv` de `202007_v0_control` y procesarlo desde el dashboard (pestaña Ejecución).
2. Para cada variante: reemplazar `input/202007.csv` por el de la variante. El dashboard marca el mes con ↻ y ofrece
   **Reemplazar 2020-07 con la versión de input/**. Mirar la tabla de chequeos y la pestaña Calidad de datos.
   Las que se detienen (v1b, v1c, v1d) no tocan la historia: 202007 queda como estaba.
3. Volver a poner el v0 y reemplazar, así 202007 queda limpio antes de seguir.
4. Copiar `202008_combinado/202008.csv` a `input/` y procesarlo.
5. Para dejar todo como antes de la prueba: en el dashboard, desplegable **Volver atrás**, deshacer desde 2020-07
   (saca 202007 y 202008 de la historia, con sus resultados, registro, salidas y archivos de `input/`). Por terminal:
   `python main.py deshacer 202007 --confirmar --borrar-input`.

El tiempo de 15 minutos solo vale con la máquina libre (sin el train corriendo).
"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fuente', default=str(REPO / 'data' / 'competencia_02_crudo.csv.gz'))
    p.add_argument('--junio', default=str(REPO / 'tools' / 'entradas_simuladas' / '202006.csv'),
                   help='202006.csv limpio (para las filas de otro mes y el mes desactualizado)')
    p.add_argument('--destino', default=str(REPO.parent / 'meses rotos'))
    p.add_argument('--permitir-meses-de-clase', action='store_true')
    a = p.parse_args(argv)
    if not a.permitir_meses_de_clase:
        p.error('202007 y 202008 son meses de la clase: usar --permitir-meses-de-clase')
    dest = Path(a.destino).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / '.tmp_duckdb'
    con = connect(tmp)
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    src = Path(a.fuente).expanduser().resolve().as_posix()
    con.execute(f"CREATE TABLE crudo AS SELECT * FROM read_csv('{src}', header=true, all_varchar=true) "
                "WHERE CAST(foto_mes AS INTEGER) IN (202007, 202008)")
    cols = [c[0] for c in con.execute('DESCRIBE crudo').fetchall() if c[0] != 'clase_ternaria']
    for m in (202007, 202008):
        con.execute(f'CREATE TABLE b{m} AS SELECT {", ".join(q(c) for c in cols)} FROM crudo '
                    f'WHERE CAST(foto_mes AS INTEGER) = {m}')
    con.execute('DROP TABLE crudo')
    con.execute(f"CREATE TABLE b202006 AS SELECT {', '.join(q(c) for c in cols)} "
                f"FROM read_csv('{Path(a.junio).resolve().as_posix()}', header=true, all_varchar=true)")
    print(f'Lectura: {time.perf_counter() - t0:,.0f} s')
    made = {}
    made['202007_v0_control'] = v0(con, cols, 202007, dest)
    made['202008_v0_control'] = v0(con, cols, 202008, dest)
    made['202007_v1_formato'] = v1(con, cols, rng, dest)
    for k, n in zip(['v1b', 'v1c', 'v1d', 'v1e'], v1_fatal(con, cols, rng, dest)):
        made[f'202007_{k}'] = n
    made['202007_v2_variables_rotas'] = v2(con, cols, rng, dest)
    made['202007_v3_unidades'] = v3(con, cols, rng, dest)
    made['202007_v4_desactualizado'] = v4(con, cols, rng, dest)
    made['202007_v5_clientes'] = v5(con, cols, rng, dest)
    made['202008_combinado'] = m8(con, cols, rng, dest)
    con.close()
    for f in tmp.glob('*'):
        f.unlink()
    tmp.rmdir() if tmp.exists() else None
    (dest / 'LEEME.md').write_text(INDEX.format(seed=SEED, date=time.strftime('%Y-%m-%d')))
    print(json.dumps(made, indent=1))
    print(f'Listo en {time.perf_counter() - t0:,.0f} s: {dest}')


if __name__ == '__main__':
    main()
