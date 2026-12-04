"""Pasos de calidad de datos.

  perfilar_historia   (setup)  perfil de cada mes de la historia + referencia para variables rotas y PSI
  chequear_columnas   (run)    están todas las columnas originales, sobran columnas, valores que no son números
  chequear_contenido  (run)    variables rotas, faltantes inesperados, PSI contra la referencia

Qué decide cada chequeo (también en el README):
  - Falta una columna original: se crea vacía y se avisa; es grave si es de las 20 más importantes del modelo.
  - Sobra una columna: se ignora y se avisa.
  - Valores que no son números en una columna numérica: quedan vacíos y se avisa.
  - Variable rota: se avisa (grave si es de las 20 más importantes). El arreglo lo decide cada estrategia.
  - Faltantes inesperados (10 puntos más que el máximo de la historia): se avisa; LightGBM los maneja.
  - PSI alto: se avisa. Las variables en pesos cambian por la inflación: S1 las convierte en ranking.
"""
from config import Outcome, StopRun, log

from . import profile as qp

TOP_IMPORTANT = 20
MISSING_JUMP = 0.10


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
    extra = [c for c in received if c not in expected]
    important = important_variables(ctx.db, ctx.settings.champion)

    if missing:
        grave = [c for c in missing if c in important]
        ctx.alert('grave' if grave else 'aviso', 'columnas_faltantes',
                  f'Faltan {len(missing)} columnas originales; se crean vacías: {", ".join(missing)}'
                  + (f'. Entre las más importantes del modelo: {", ".join(grave)}' if grave else ''))
    if extra:
        ctx.alert('aviso', 'columnas_sobrantes', f'Columnas que no estaban en la historia, se ignoran: {", ".join(extra)}')

    select, failures = [], []
    for c in expected:
        if c in received:
            select.append(f'TRY_CAST("{c}" AS {types[c]}) AS "{c}"')
            failures.append(f'count(*) FILTER (WHERE "{c}" IS NOT NULL AND TRY_CAST("{c}" AS {types[c]}) IS NULL)')
        else:
            select.append(f'CAST(NULL AS {types[c]}) AS "{c}"')
    con.execute(f'CREATE OR REPLACE TABLE nuevo AS SELECT {", ".join(select)} FROM entrada ORDER BY numero_de_cliente')
    present = [c for c in expected if c in received]
    bad = con.execute(f'SELECT {", ".join(failures)} FROM entrada').fetchone() if failures else []
    bad = {c: n for c, n in zip(present, bad) if n}
    if bad:
        ctx.alert('aviso', 'valores_no_numericos',
                  'Valores que no son números (quedan vacíos): ' + ', '.join(f'{c} ({n:,})' for c, n in bad.items()))
    con.execute('DROP TABLE entrada')
    return Outcome(f'{len(expected)} columnas esperadas; faltan {len(missing)}, sobran {len(extra)}, '
                   f'columnas con valores no numéricos: {len(bad)}.')


def check_content(ctx) -> Outcome:
    con, store, db, m = ctx.state['con'], ctx.store, ctx.db, ctx.month
    ref = qp.load_reference(store)
    if ref is None:
        raise StopRun('Falta la referencia de calidad: correr `main.py setup`.')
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
                  f'{len(broken)} variables rotas (un solo valor para todos los clientes): {", ".join(broken)}'
                  + (f'. Entre las más importantes del modelo: {", ".join(grave)}' if grave else ''))

    jumps = [r for r in rows if not r['broken'] and r['missing_share'] > history_missing.get(r['variable'], 0) + MISSING_JUMP]
    if jumps:
        ctx.alert('aviso', 'faltantes_inesperados',
                  'Más vacíos que en toda la historia: ' + ', '.join(
                      f"{r['variable']} ({r['missing_share']:.0%})" for r in jumps))

    strong = sorted([r for r in rows if (r['psi'] or 0) > qp.PSI_STRONG and not r['broken']],
                    key=lambda r: -r['psi'])
    if strong:
        money = sum(is_money(r['variable']) for r in strong)
        top = ', '.join(f"{r['variable']} ({r['psi']:.2f})" for r in strong[:15])
        ctx.alert('aviso', 'drift_psi',
                  f'{len(strong)} variables con PSI > {qp.PSI_STRONG} contra 2019 ({money} en pesos, esperable por '
                  f'inflación). Las mayores: {top}')
    log.info(f'Contenido {m}: {len(broken)} rotas, {len(jumps)} con faltantes inesperados, {len(strong)} con PSI alto')
    return Outcome(f'Variables rotas: {len(broken)}; faltantes inesperados: {len(jumps)}; PSI > {qp.PSI_STRONG}: '
                   f'{len(strong)}.')
