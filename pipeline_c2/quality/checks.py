"""Pasos de calidad de datos.

  perfilar_historia   (setup)  perfil de cada mes de la historia + referencia para variables rotas y PSI
  chequear_columnas   (run)    están todas las columnas originales, sobran columnas, valores que no son números,
                               decimales en columnas enteras, columnas con los nombres intercambiados
  chequear_contenido  (run)    variables rotas, faltantes inesperados, PSI contra la referencia

Qué decide cada chequeo (también en el README):
  - Falta una columna original: se crea vacía y se avisa; es grave si es de las 20 más importantes del modelo.
  - Sobra una columna: se ignora y se avisa.
  - Valores que no son números (o infinitos) en una columna numérica: quedan vacíos y se avisa.
  - Valores con decimales en una columna que en 2019 es entera (3.5 en cproductos): quedan vacíos y se avisa.
  - Dos columnas que parecen tener los nombres intercambiados: se avisa (grave si alguna es de las 20 más
    importantes). No se corrigen.
  - Variable rota: se avisa (grave si es de las 20 más importantes). El arreglo lo decide cada estrategia.
  - Faltantes inesperados (10 puntos más que el máximo de la historia): se avisa; LightGBM los maneja.
  - PSI alto: se avisa. Las variables en pesos cambian por la inflación: S1 las convierte en ranking.
"""
from config import Outcome, StopRun, add_months, log

from . import profile as qp

TOP_IMPORTANT = 20
MISSING_JUMP = 0.10
SWAP_SAMPLE = 30_000      # clientes de la muestra para el chequeo de columnas intercambiadas
SWAP_GAP = 0.05           # brecha mínima para avisar (ver swapped_columns)


def is_money(var: str) -> bool:
    """Variables en pesos: empiezan con 'm' (mcuentas_saldo) o 'Master_m' / 'Visa_m' (Visa_msaldototal)."""
    return var.startswith('m') or var.startswith('Master_m') or var.startswith('Visa_m')


def important_variables(db, strategy: str, n=TOP_IMPORTANT) -> set:
    """Las n variables originales más importantes del último modelo de la estrategia (si ya hay uno).
    Una variable cuenta si ella o alguno de sus lags/deltas está entre las más importantes."""
    rows = db.query('SELECT variable, gain FROM importance WHERE strategy = ? AND month = '
                    '(SELECT max(month) FROM importance WHERE strategy = ?) ORDER BY gain DESC', (strategy, strategy))
    out = []
    for var, _ in rows:
        base = var.rsplit('_', 1)[0] if var.rsplit('_', 1)[-1] in ('lag1', 'lag2', 'delta1', 'delta2') else var
        base = base[:-4] if base.endswith('_pct') else base      # S4: percentil de una variable en pesos
        if base not in out:
            out.append(base)
    return set(out[:n])


def profile_history(ctx) -> Outcome:
    s, store, db = ctx.settings, ctx.store, ctx.db
    schema = store.read_schema()
    names = qp.variables(schema)
    months = [m for m in store.months() if m <= s.history_last_month]
    ref_months = [m for m in months if m <= s.reference_last_month]
    existing = {r[0] for r in db.query('SELECT DISTINCT month FROM column_profile')}
    ref = qp.load_reference(store)
    if ref and ref['months'] == ref_months and set(months) <= existing:
        return Outcome('Perfil de la historia ya calculado; se reutiliza.', reused=True)

    con = ctx.duckdb()
    profiles = {m: qp.profile(con, f"read_parquet('{store.raw_path(m).as_posix()}')", names) for m in months}
    varies = qp.broken_reference(profiles)
    psi_ref = qp.psi_reference(con, [store.raw_path(m).as_posix() for m in ref_months], names)
    qp.save_reference(store, varies, psi_ref, ref_months)
    summary = []
    for m in months:
        psis = qp.month_psi(con, f"read_parquet('{store.raw_path(m).as_posix()}')", psi_ref)
        rows = [{'month': m, 'variable': v, 'n_distinct': nd, 'missing_share': ms,
                 'broken': int(qp.is_broken(nd, varies[v])), 'psi': psis.get(v)}
                for v, (nd, ms) in profiles[m].items()]
        db.replace_rows('column_profile', {'month': m}, rows)
        broken = [r['variable'] for r in rows if r['broken']]
        if broken:
            summary.append(f'{m}: {len(broken)}')
    con.close()
    return Outcome(f'Perfil de {len(months)} meses; referencia PSI {ref_months[0]}–{ref_months[-1]}. '
                   f'Variables rotas por mes: {", ".join(summary) or "ninguna"}.')


def check_columns(ctx) -> Outcome:
    """Arma la tabla `nuevo` con exactamente las columnas y tipos de la referencia."""
    con, store = ctx.state['con'], ctx.store
    schema = store.read_schema()
    expected = [c['name'] for c in schema['columns']]
    types = {c['name']: c['type'] for c in schema['columns']}
    received = [r[0] for r in con.execute('DESCRIBE entrada').fetchall()]
    missing = [c for c in expected if c not in received]
    extra = [c for c in received if c not in expected and '__repetida' not in c]   # las repetidas ya se avisaron
    important = important_variables(ctx.db, ctx.settings.champion)

    if missing:
        grave = [c for c in missing if c in important]
        ctx.alert('grave' if grave else 'aviso', 'columnas_faltantes',
                  f'Faltan {len(missing)} columnas; se completan como vacías: {", ".join(missing)}.'
                  + (f' Incluye variables importantes del modelo: {", ".join(grave)}.' if grave else ''))
    if extra:
        ctx.alert('aviso', 'columnas_sobrantes', f'Columnas no reconocidas; se ignoran: {", ".join(extra)}.')

    # Un valor sirve si es un número finito; en una columna de enteros, además, sin parte decimal (3.0 sirve, 3.5 no:
    # DuckDB lo redondearía a 4 sin avisar). Los que no sirven quedan vacíos y se cuentan.
    select, failures, decimals = [], [], []
    for c in expected:
        if c in received:
            d = f'TRY_CAST("{c}" AS DOUBLE)'
            if types[c] == 'BIGINT':
                select.append(f'CASE WHEN {d} = floor({d}) THEN TRY_CAST("{c}" AS BIGINT) END AS "{c}"')
                decimals.append(f'count(*) FILTER (WHERE {d} <> floor({d}))')
            else:
                select.append(f'CASE WHEN NOT isinf({d}) THEN TRY_CAST("{c}" AS {types[c]}) END AS "{c}"')
                decimals.append('0')
            failures.append(f'count(*) FILTER (WHERE "{c}" IS NOT NULL AND ({d} IS NULL OR isinf({d})))')
        else:
            select.append(f'CAST(NULL AS {types[c]}) AS "{c}"')
    con.execute(f'CREATE OR REPLACE TABLE nuevo AS SELECT {", ".join(select)} FROM entrada ORDER BY numero_de_cliente')
    present = [c for c in expected if c in received]
    counts = con.execute(f'SELECT {", ".join(failures + decimals)} FROM entrada').fetchone() if failures else []
    bad = {c: n for c, n in zip(present, counts[:len(present)]) if n}
    dec = {c: n for c, n in zip(present, counts[len(present):]) if n}
    if bad:
        ctx.alert('aviso', 'valores_no_numericos',
                  'Valores no numéricos; se tratan como vacíos: '
                  + ', '.join(f'{c} ({n:,})' for c, n in bad.items()) + '.')
    if dec:
        ctx.alert('aviso', 'decimales_en_enteros',
                  'Valores con decimales en columnas enteras; se tratan como vacíos: '
                  + ', '.join(f'{c} ({n:,})' for c, n in dec.items()) + '.')
    con.execute('DROP TABLE entrada')
    swaps = swapped_columns(con, store, ctx.month)
    if swaps:
        grave = [f'{a} ↔ {b}' for a, b, _ in swaps if a in important or b in important]
        ctx.alert('grave' if grave else 'aviso', 'columnas_intercambiadas',
                  'Posible intercambio de columnas (no se corrige): ' + ', '.join(f'{a} ↔ {b}' for a, b, g in swaps)
                  + '.' + (f' Incluye variables importantes del modelo: {", ".join(grave)}.' if grave else ''))
    return Outcome(f'{len(expected)} columnas esperadas; faltan {len(missing)}, sobran {len(extra)}, '
                   f'con valores no numéricos: {len(bad)}, con decimales en enteros: {len(dec)}, '
                   f'pares que parecen intercambiados: {len(swaps)}.')


def swapped_columns(con, store, m) -> list[tuple[str, str, float]]:
    """Pares de columnas que parecen haber llegado con los nombres intercambiados.

    Para cada cliente, el valor de una variable en M se parece mucho al de la MISMA variable en M-1. Con una muestra
    de 30.000 clientes que están en M, M-1 y M-2 se calcula la correlación de rangos de cada variable de M con cada
    variable del mes de referencia (vacío = el valor más bajo). Si v y w se intercambiaron, v de M se parece más a w
    que a v, y lo mismo al revés. Brecha del par = el menor de esos dos excesos.
    Mes de referencia del par: M-1; si v o w está constante en M-1 (rota, como 47 variables de 202006), M-2.
    Calibrado con los meses 201901–202006: la mayor brecha real fue 0,002 contra M-1 y 0,005 contra M-2;
    intercambios simulados en 202005: 0,08 (dos variables muy parecidas) a 0,68. Umbral: 0,05."""
    import numpy as np
    refs = [f"read_parquet('{store.raw_path(add_months(m, -k)).as_posix()}')" for k in (1, 2)]
    names = [c['name'] for c in store.read_schema()['columns'] if c['name'] not in ('numero_de_cliente', 'foto_mes')]
    sel = ', '.join(f'"{c}"::DOUBLE AS "{c}"' for c in names)
    con.execute(f'''CREATE OR REPLACE TEMP TABLE _muestra AS
                    SELECT * FROM (SELECT numero_de_cliente FROM nuevo
                                   WHERE numero_de_cliente IN (SELECT numero_de_cliente FROM {refs[0]})
                                     AND numero_de_cliente IN (SELECT numero_de_cliente FROM {refs[1]}))
                    USING SAMPLE reservoir({SWAP_SAMPLE} ROWS) REPEATABLE (7)''')
    frames = [con.execute(f'SELECT {sel} FROM {t} JOIN _muestra USING (numero_de_cliente) '
                          'ORDER BY numero_de_cliente').df() for t in ['nuevo'] + refs]
    con.execute('DROP TABLE _muestra')
    if len(frames[0]) < 1000:
        return []

    def centered(df):
        r = df.rank(pct=True).fillna(0.0).to_numpy(np.float64, copy=True)
        r -= r.mean(axis=0)
        sd = r.std(axis=0)
        return r, np.where(sd < 1e-9, np.nan, sd)       # columna constante (rota o vacía): no participa
    a, sa = centered(frames[0])
    excess, valid = [], []
    for df in frames[1:]:
        b, sb = centered(df)
        corr = (a.T @ b) / len(a) / np.outer(sa, sb)    # corr[v, w] = variable v de M contra w de la referencia
        excess.append(corr - np.diag(corr)[:, None])
        ok = ~np.isnan(sb)
        valid.append(np.outer(ok, ok))
    excess = np.where(valid[0], excess[0], excess[1])   # el par se mide contra M-1 si las dos variables sirven ahí
    gap = np.minimum(excess, excess.T)
    np.fill_diagonal(gap, np.nan)
    gap = np.where(np.isnan(gap), -1.0, gap)
    out, used = [], set()
    for i, j in zip(*np.unravel_index(np.argsort(-gap, axis=None), gap.shape)):
        if gap[i, j] <= SWAP_GAP:
            break
        if i < j and i not in used and j not in used:
            out.append((names[i], names[j], float(gap[i, j])))
            used |= {i, j}
    return out


def check_content(ctx) -> Outcome:
    con, store, db, m = ctx.state['con'], ctx.store, ctx.db, ctx.month
    ref = qp.load_reference(store)
    if ref is None:
        raise StopRun('Falta la referencia de calidad. Ejecutar main.py setup.')
    names = qp.variables(store.read_schema())
    prof = qp.profile(con, 'nuevo', names)
    psis = qp.month_psi(con, 'nuevo', ref['psi'])
    history_missing = {v: mx for v, mx in db.query(
        'SELECT variable, max(missing_share) FROM column_profile WHERE month <= ? GROUP BY 1',
        (ctx.settings.history_last_month,))}

    rows = [{'month': m, 'variable': v, 'n_distinct': nd, 'missing_share': ms,
             'broken': int(qp.is_broken(nd, ref['varies_share'].get(v, 0))), 'psi': psis.get(v)}
            for v, (nd, ms) in prof.items()]
    db.replace_rows('column_profile', {'month': m}, rows)
    important = important_variables(db, ctx.settings.champion)

    broken = [r['variable'] for r in rows if r['broken']]
    ctx.state['broken'] = broken
    if broken:
        grave = [v for v in broken if v in important]
        ctx.alert('grave' if grave else 'aviso', 'variables_rotas',
                  f'{len(broken)} variables con un único valor para todos los clientes: {", ".join(broken)}'
                  + '.' + (f' Incluye variables importantes del modelo: {", ".join(grave)}.' if grave else ''))

    jumps = [r for r in rows if not r['broken'] and r['missing_share'] > history_missing.get(r['variable'], 0) + MISSING_JUMP]
    if jumps:
        ctx.alert('aviso', 'faltantes_inesperados',
                  'Proporción de vacíos superior a la histórica: ' + ', '.join(
                      f"{r['variable']} ({r['missing_share']:.0%})" for r in jumps) + '.')

    strong = sorted([r for r in rows if (r['psi'] or 0) > qp.PSI_STRONG and not r['broken']],
                    key=lambda r: -r['psi'])
    if strong:
        money = sum(is_money(r['variable']) for r in strong)
        top = ', '.join(f"{r['variable']} ({r['psi']:.2f})" for r in strong[:15])
        ctx.alert('aviso', 'drift_psi',
                  f'{len(strong)} variables con un cambio de distribución alto respecto de 2019 (PSI > '
                  f'{qp.PSI_STRONG}); {money} son montos en pesos, afectados por la inflación. Principales: {top}.')
    log.info(f'Contenido {m}: {len(broken)} rotas, {len(jumps)} con faltantes inesperados, {len(strong)} con PSI alto')
    return Outcome(f'Variables rotas: {len(broken)}; faltantes inesperados: {len(jumps)}; PSI > {qp.PSI_STRONG}: '
                   f'{len(strong)}.')
