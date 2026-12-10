"""Paso 'cargar_historia' (flujo setup): el archivo crudo de la competencia -> un parquet por mes.

Solo se cargan los meses de la historia permitida (201901–201912 por defecto): la consigna dice que
las estrategias se definen únicamente con ese período. Los meses de 2020 entran después, de a uno,
por input/.

- Las columnas de texto que en realidad son números (tmobile_app, cmobile_app_trx) se convierten con
  TRY_CAST: lo que no es número queda vacío.
- Cada mes se escribe ordenado por numero_de_cliente.
- Se guarda el esquema de referencia (nombres y tipos de las columnas originales): los chequeos de cada
  mes nuevo comparan contra él.
- Si la historia ya está cargada desde el mismo archivo, no se vuelve a cargar.
"""
from pathlib import Path

from config import Outcome, StopRun, log, month_range, timed
from storage import commit, tmp_path

KEY_COLS = ['numero_de_cliente', 'foto_mes']


def load_history(ctx) -> Outcome:
    s, store = ctx.settings, ctx.store
    source = Path(ctx.args['history_file']).expanduser().resolve()
    if not source.exists():
        raise StopRun(f'No existe el archivo de historia: {source}')
    expected = month_range(s.history_first_month, s.history_last_month)
    spec = {'source': source.name, 'source_bytes': source.stat().st_size, 'months': expected}

    schema = store.read_schema()
    if schema and schema.get('source_spec') == spec and all(store.has_month(m) for m in expected):
        return Outcome(f'Historia ya cargada ({expected[0]}–{expected[-1]}, {len(expected)} meses); se reutiliza.',
                       reused=True)

    con = ctx.duckdb()
    src = source.as_posix()
    columns = con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{src}')").fetchall()
    names = [c[0] for c in columns]
    missing_keys = [k for k in KEY_COLS if k not in names]
    if missing_keys:
        raise StopRun(f'El archivo de historia no tiene las columnas clave {missing_keys}')
    text_cols = [name for name, dtype, *_ in columns if dtype == 'VARCHAR']
    replace = ''
    if text_cols:
        replace = ' REPLACE (' + ', '.join(f'TRY_CAST("{c}" AS DOUBLE) AS "{c}"' for c in text_cols) + ')'
        log.info(f'Columnas de texto convertidas a número: {text_cols}')

    with timed('historia: lectura del archivo crudo'):
        con.execute(f"""
            CREATE TABLE crudo AS
            SELECT *{replace} FROM read_csv_auto('{src}')
            WHERE foto_mes BETWEEN {expected[0]} AND {expected[-1]}
        """)
    found = [r[0] for r in con.execute('SELECT DISTINCT foto_mes FROM crudo ORDER BY 1').fetchall()]
    if found != expected:
        raise StopRun(f'La historia debería tener los meses {expected[0]}–{expected[-1]} completos; '
                      f'faltan {sorted(set(expected) - set(found))}')
    dup = con.execute('SELECT count(*) FROM (SELECT numero_de_cliente, foto_mes FROM crudo '
                      'GROUP BY ALL HAVING count(*) > 1)').fetchone()[0]
    if dup:
        raise StopRun(f'La historia tiene {dup} clientes repetidos dentro de un mismo mes')

    rows = {}
    with timed('historia: un parquet por mes'):
        for m in expected:
            path = store.raw_path(m)
            tmp = tmp_path(path)
            con.execute(f"""
                COPY (SELECT * FROM crudo WHERE foto_mes = {m} ORDER BY numero_de_cliente)
                TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """)
            commit(tmp, path)
            rows[m] = con.execute(f'SELECT count(*) FROM crudo WHERE foto_mes = {m}').fetchone()[0]

    types = con.execute('DESCRIBE crudo').fetchall()
    con.close()
    store.write_schema({
        'source_spec': spec,
        'columns': [{'name': n, 'type': t} for n, t, *_ in types],
        'text_columns_converted': text_cols,
        'rows_per_month': {str(m): n for m, n in rows.items()},
    })
    total = sum(rows.values())
    return Outcome(f'{len(expected)} meses cargados ({expected[0]}–{expected[-1]}), {total:,} filas, '
                   f'{len(types)} columnas.')
