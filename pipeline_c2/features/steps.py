"""Pasos de variables del orquestador."""
import time

from config import Outcome

from .build import build_month


def _recipes(ctx):
    from strategies import get_strategy
    return sorted({get_strategy(n, ctx).feature_recipe for n in ctx.settings.strategies})


def history_features(ctx) -> Outcome:
    """Variables de todos los meses cargados (2019 y, si ya se procesaron, meses de producción), en orden: el arreglo
    de rotas encadena meses. Una receta nueva (por ejemplo la de S4) necesita sus variables también para los meses ya
    procesados, porque en producción entrena con los últimos 10. Son solo variables: no usan clases."""
    months = ctx.store.months()
    built, t0 = 0, time.perf_counter()
    for recipe in _recipes(ctx):
        for m in months:
            built += build_month(ctx, recipe, m)
    if not built:
        return Outcome(f'Variables de {months[0]}–{months[-1]} ya calculadas; se reutilizan.', reused=True)
    return Outcome(f'Variables de {built} meses calculadas en {time.perf_counter() - t0:,.0f} s.')


def month_features(ctx) -> Outcome:
    msgs = []
    for recipe in _recipes(ctx):
        built = build_month(ctx, recipe, ctx.month)
        msgs.append(f'{recipe}: {"calculadas" if built else "ya estaban"}')
    reused = all('ya estaban' in x for x in msgs)
    return Outcome(f'Variables de {ctx.month} — ' + ', '.join(msgs) + '.', reused=reused)
