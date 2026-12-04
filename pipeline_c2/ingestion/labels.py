"""Paso 'calcular_clases': clase_ternaria de cada cliente y mes, a partir de quién aparece en cada mes.

Regla (la misma lógica de z101_target_sql): para un cliente presente en el mes m,
  - CONTINUA  si aparece en m+2
  - BAJA+1    si no aparece en m+1 (y tampoco en m+2, o m+2 todavía no llegó)
  - BAJA+2    si aparece en m+1 y no aparece en m+2
  - vacío     si todavía no se sabe (faltan meses)

Por eso, cuando llega el mes M, recién ahí el mes M-2 tiene su clase completa, y del mes M-1 solo se
sabe quién es BAJA+1. Se recalcula sobre toda la historia cada vez que entra un mes: solo usa
numero_de_cliente y foto_mes, así que tarda segundos.
"""
from config import Outcome, StopRun
from storage import commit, tmp_path


def update_labels(ctx) -> Outcome:
    store = ctx.store
    months = store.months()
    if not months:
        raise StopRun('No hay meses en la historia: primero hay que correr `main.py setup`.')
    con = ctx.duckdb()
    tmp = tmp_path(store.labels_path)
    con.execute(f"""
        COPY (
            WITH p AS (
                SELECT numero_de_cliente, foto_mes, (foto_mes // 100) * 12 + foto_mes % 100 AS idx
                FROM read_parquet('{store.raw_glob()}')
            ),
            lim AS (SELECT max(idx) AS last FROM p)
            SELECT a.numero_de_cliente, a.foto_mes,
                CASE
                    WHEN a.idx + 2 <= lim.last AND m2.numero_de_cliente IS NOT NULL THEN 'CONTINUA'
                    WHEN a.idx + 1 <= lim.last AND m1.numero_de_cliente IS NULL
                         AND (a.idx + 2 > lim.last OR m2.numero_de_cliente IS NULL) THEN 'BAJA+1'
                    WHEN a.idx + 2 <= lim.last AND m1.numero_de_cliente IS NOT NULL
                         AND m2.numero_de_cliente IS NULL THEN 'BAJA+2'
                    ELSE NULL
                END AS clase_ternaria
            FROM p a CROSS JOIN lim
            LEFT JOIN p m1 ON m1.numero_de_cliente = a.numero_de_cliente AND m1.idx = a.idx + 1
            LEFT JOIN p m2 ON m2.numero_de_cliente = a.numero_de_cliente AND m2.idx = a.idx + 2
            ORDER BY a.foto_mes, a.numero_de_cliente
        ) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    commit(tmp, store.labels_path)
    counts = con.execute(f"""
        SELECT foto_mes,
               count(*) FILTER (WHERE clase_ternaria = 'BAJA+2') AS b2,
               count(*) FILTER (WHERE clase_ternaria = 'BAJA+1') AS b1,
               count(*) FILTER (WHERE clase_ternaria IS NULL) AS sin_clase
        FROM read_parquet('{store.labels_path.as_posix()}') GROUP BY 1 ORDER BY 1
    """).fetchall()
    con.close()
    complete = [m for m, _, _, unknown in counts if unknown == 0]
    ctx.state['label_counts'] = counts
    last_complete = complete[-1] if complete else None
    partial = [m for m, _, _, unknown in counts if unknown > 0]
    return Outcome(f'Clase completa hasta {last_complete}; sin clase completa: {partial}.')
