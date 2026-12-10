"""Qué estrategia es la principal del mes: la que entrena contra el reloj y genera la salida.

Regla (acordada el 2026-12-09):
  si en los últimos `switch_months` meses medidos (3) la retadora (Base) le ganó a la principal por defecto
  (Completa) por más de `switch_margin_per_month` (5 M) por mes en promedio, la principal del mes es la retadora;
  si no, la principal por defecto. Con menos de 3 meses medidos de las dos, la principal por defecto.

Por qué 5 M: es lo que se mueve la diferencia de ganancia entre las dos en un mismo mes solo por cambiar las semillas
(medido en el rolling de 2019, con 3 semillas de la Base y 4 de la Completa: 4,6 a 5,2 M). Una ventaja menor puede ser
azar; durante 3 meses, para que no alcance con un mes de suerte.

Se decide después de medir M-2 (paso medir_meses_con_clase), así entra el último mes con clase completa.
Si la principal falla o no llega a entrenar ninguna semilla, la salida la genera la Fallback (runner.write_output).
"""
from . import get_strategy


def label(ctx, name: str) -> str:
    st = get_strategy(name, ctx)
    return st.label or name.split('_')[0].upper()


def evaluate(db, settings) -> dict:
    """La decisión y sus datos, sin correr nada (también la usa el dashboard)."""
    default, challenger = settings.champion, settings.challenger
    n, margin = settings.switch_months, settings.switch_margin_per_month
    out = {'default': default, 'challenger': challenger, 'months': [], 'diffs': [], 'mean_diff': None,
           'principal': default, 'enough': False}
    if not challenger or challenger == default or challenger not in settings.strategies:
        return out
    rows = db.query('SELECT month, strategy, profit FROM real_metrics WHERE strategy IN (?, ?)', (default, challenger))
    by_month = {}
    for m, s, p in rows:
        by_month.setdefault(int(m), {})[s] = p
    both = sorted(m for m, d in by_month.items() if default in d and challenger in d)[-n:]
    out['months'] = both
    out['diffs'] = [by_month[m][challenger] - by_month[m][default] for m in both]
    if len(both) < n:
        return out
    out['enough'] = True
    out['mean_diff'] = sum(out['diffs']) / n
    out['principal'] = challenger if out['mean_diff'] > margin else default
    return out
