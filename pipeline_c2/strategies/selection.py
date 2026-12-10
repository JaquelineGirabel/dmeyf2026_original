"""Qué estrategia es la principal del mes: la que entrena contra el reloj y genera la salida.

Regla (acordada el 2026-12-09; generalizada el 2026-12-10, cuando las estrategias de comparación pasaron a correr
a pedido):
  se toman los últimos `switch_months` (3) meses con ganancia real medida de alguna estrategia que reentrena (Base,
  Completa; la Fallback no compite). Compiten las que tienen ganancia medida en esos 3 meses.
  - Si compiten varias, es la de mayor ganancia promedio; para desplazar a la principal por defecto (Completa) debe
    superarla por más de `switch_margin_per_month` (5 M) por mes en promedio.
  - Si compite una sola, es esa.
  - Si no compite ninguna, o hay menos de 3 meses medidos, la principal por defecto.

Por qué 5 M: es lo que se mueve la diferencia de ganancia entre las dos en un mismo mes solo por cambiar las semillas
(medido en el rolling de 2019, con 3 semillas de la Base y 4 de la Completa: 4,6 a 5,2 M). Una ventaja menor puede ser
azar; durante 3 meses, para que no alcance con un mes de suerte.

Se decide después de medir M-2 (paso medir_meses_con_clase), así entra el último mes con clase completa.
Si la principal falla o no llega a entrenar ninguna semilla, la salida la genera la Fallback (runner.write_output).
"""
from . import get_strategy

FALLBACK = 'fallback'      # no compite: es la salida de reserva


def label(ctx, name: str) -> str:
    st = get_strategy(name, ctx)
    return st.label or name.split('_')[0].upper()


def evaluate(db, settings) -> dict:
    """La decisión y sus datos, sin correr nada (también la usa el dashboard).
    Ventana: los últimos `switch_months` meses con ganancia real medida de alguna estrategia que reentrena. Compiten
    las que tienen ganancia medida en los tres (mismos meses: la ganancia cambia mucho de un mes a otro). Una sola →
    esa. Varias → la de mayor promedio; para desplazar a la principal por defecto debe superarla por más de
    `switch_margin_per_month` por mes. Ninguna, o menos de 3 meses medidos → la principal por defecto."""
    default = settings.champion
    n, margin = settings.switch_months, settings.switch_margin_per_month
    candidates = [x for x in settings.strategies if x != FALLBACK]
    out = {'default': default, 'challenger': settings.challenger, 'months': [], 'diffs': [], 'mean_diff': None,
           'principal': default, 'enough': False, 'competitors': [], 'means': {}}
    if not candidates:
        return out
    marks = ','.join('?' * len(candidates))
    rows = db.query(f'SELECT month, strategy, profit FROM real_metrics WHERE strategy IN ({marks})',
                    tuple(candidates))
    by_month = {}
    for m, st, p in rows:
        by_month.setdefault(int(m), {})[st] = p
    window = sorted(by_month)[-n:]
    out['months'] = window
    if len(window) < n:
        return out
    competitors = [c for c in candidates if all(c in by_month[m] for m in window)]
    out['competitors'] = competitors
    if not competitors:
        return out
    means = {c: sum(by_month[m][c] for m in window) / n for c in competitors}
    out['means'] = means
    out['enough'] = True
    if default not in competitors:
        out['principal'] = max(competitors, key=lambda c: means[c])
        return out
    others = [c for c in competitors if c != default]
    if not others:
        return out                       # solo la principal por defecto tiene los 3 meses
    best = max(others, key=lambda c: means[c])
    out['challenger'] = best
    out['diffs'] = [by_month[m][best] - by_month[m][default] for m in window]
    out['mean_diff'] = means[best] - means[default]
    out['principal'] = best if out['mean_diff'] > margin else default
    return out
