"""Perfil de las variables de un mes y PSI contra los meses de referencia.

- Perfil: para cada variable, cuántos valores distintos tiene en el mes y qué parte está vacía.
- Variable rota en un mes: tiene un solo valor para todos los clientes (todo cero, todo igual o todo vacío)
  y en la historia 2019 normalmente tiene más de uno (en al menos la mitad de los meses).
- PSI (Population Stability Index): compara la distribución de la variable en el mes contra la de los meses
  de referencia (201901–201910, los meses con los que se definieron las estrategias), en 10 tramos por
  cuantiles + un tramo para los vacíos. Los tramos se calculan una sola vez y se guardan. Cuanto más alto,
  más cambió la variable: < 0,10 estable; 0,10–0,25 cambio moderado; > 0,25 cambio fuerte.
"""
import json

import numpy as np

from storage import write_text_atomic

KEY_COLS = ('numero_de_cliente', 'foto_mes')
PSI_BINS = 10
PSI_EPS = 1e-4
PSI_MODERATE = 0.10
PSI_STRONG = 0.25


def variables(schema: dict) -> list[str]:
    return [c['name'] for c in schema['columns'] if c['name'] not in KEY_COLS]


def profile(con, relation: str, names: list[str]) -> dict:
    """{variable: (n_distinct, missing_share)} de una tabla o parquet de DuckDB (un solo mes)."""
    parts = []
    for c in names:
        parts += [f'count(DISTINCT "{c}")', f'count(*) FILTER (WHERE "{c}" IS NULL)']
    row = con.execute(f'SELECT count(*), {", ".join(parts)} FROM {relation}').fetchone()
    n = row[0]
    return {c: (row[1 + 2 * i], row[2 + 2 * i] / n if n else 0.0) for i, c in enumerate(names)}


def broken_reference(history_profiles: dict) -> dict:
    """Qué parte de los meses de la historia tiene más de un valor, por variable."""
    out = {}
    months = list(history_profiles)
    for var in next(iter(history_profiles.values())):
        out[var] = sum(history_profiles[m][var][0] >= 2 for m in months) / len(months)
    return out


def is_broken(n_distinct: int, varies_share: float) -> bool:
    return n_distinct <= 1 and varies_share >= 0.5


# ---- PSI ----
def psi_reference(con, raw_files: list[str], names: list[str]) -> dict:
    files = ', '.join(f"'{f}'" for f in raw_files)
    ref = {}
    for c in names:
        values = con.execute(f'SELECT "{c}"::DOUBLE FROM read_parquet([{files}])').fetchnumpy()
        v = next(iter(values.values()))
        v = np.asarray(v.filled(np.nan) if hasattr(v, 'filled') else v, dtype=float)
        ok = v[~np.isnan(v)]
        if len(ok) == 0:
            continue
        edges = np.unique(np.quantile(ok, np.linspace(0, 1, PSI_BINS + 1)[1:-1]))
        shares = _bin_shares(v, edges)
        ref[c] = {'edges': edges.tolist(), 'shares': shares.tolist()}
    return ref


def _bin_shares(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Proporción de valores en cada tramo; el último lugar es el tramo de vacíos."""
    nan = np.isnan(v)
    idx = np.searchsorted(edges, v[~nan], side='right')
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    counts = np.append(counts, nan.sum())
    return counts / max(len(v), 1)


def psi(v: np.ndarray, ref: dict) -> float:
    actual = _bin_shares(np.asarray(v, dtype=float), np.asarray(ref['edges']))
    expected = np.asarray(ref['shares'])
    a, e = np.maximum(actual, PSI_EPS), np.maximum(expected, PSI_EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def month_psi(con, relation: str, ref: dict) -> dict:
    cols = list(ref)
    select = ', '.join(f'"{c}"::DOUBLE AS "{c}"' for c in cols)
    arrays = con.execute(f'SELECT {select} FROM {relation}').fetchnumpy()
    out = {}
    for c in cols:
        v = arrays[c]
        v = np.asarray(v.filled(np.nan) if hasattr(v, 'filled') else v, dtype=float)
        out[c] = psi(v, ref[c])
    return out


def save_reference(store, broken_ref: dict, psi_ref: dict, months: list[int]):
    write_text_atomic(store.root / 'referencia' / 'calidad.json',
                      json.dumps({'months': months, 'varies_share': broken_ref, 'psi': psi_ref}))


def load_reference(store) -> dict | None:
    path = store.root / 'referencia' / 'calidad.json'
    return json.loads(path.read_text()) if path.exists() else None
