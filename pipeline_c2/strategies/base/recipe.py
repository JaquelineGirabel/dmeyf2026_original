"""Base: undersampling del 10 % por árbol, con ranking de las variables en pesos, reentrenada cada mes.

Paso a paso (el detalle, con ejemplos, está en el README, "Estrategia Base, paso a paso"):
  1-3. Variables: receta fe_v1 (variables rotas -> valor del mes anterior; pesos -> percentil del mes;
       lags y deltas 1 y 2).
  4.   Positivo = BAJA+1 o BAJA+2. La ganancia cuenta solo BAJA+2.
  5.   LightGBM con undersampling por árbol r = 0,1.
  6.   Offline, una sola vez, solo 2019 (opción A):
         búsqueda Optuna: entrena 201901–201908, valida 201909 (AUC; da el número de árboles)
         modelo: el intento más rápido entre los que quedan a menos de 0,003 de AUC del mejor (así en producción
                 entran más semillas en los 15 minutos)
         corte: 20 semillas entrenadas con 201901–201908; se promedian sus curvas de ganancia en 201909 y el
                porcentaje donde el promedio es máximo es el porcentaje a contactar
         test: esas mismas 20 semillas sobre 201910, un mes que la búsqueda nunca vio
  7.   Producción, cada mes M: semillas entrenadas con los últimos 10 meses con clase completa (M-11 … M-2),
       se promedian, y enviar = 1 para el porcentaje fijado en el paso 6. Si es la elegida, todas las semillas
       que entren en el tiempo; si no, 3 (ver strategies/core.py).
"""
import json
import time

import numpy as np

from config import Outcome, StopRun, log, month_range
from evaluation.metrics import SHARE_GRID, auc, profit_at_shares
from modeling import lgbm, load_months, search
from strategies.core import Strategy

SEARCH_TRAIN = month_range(201901, 201908)
SEARCH_VALID = 201909
TEST_MONTH = 201910
WINDOW = 10                 # meses de entrenamiento en producción
N_TRIALS = 100
N_SEEDS_CUT = 20
MAX_ROUNDS = 3000
EARLY_STOPPING = 100
AUC_TOLERANCE = 0.003       # modelo: el más rápido a menos de esto del mejor AUC de la búsqueda


class Base(Strategy):
    name = 'base'
    title = 'Base'
    label = 'Base'
    bullets = ('Variables: las originales; las rotas del mes toman el valor del mes anterior; las variables en pesos '
               'se pasan a percentil del mes; lags y deltas de 1 y 2 meses.',
               'Modelo: LightGBM con undersampling del 10 % en cada árbol.',
               'Hiperparámetros: búsqueda con Optuna (entrena 2019-01 a 2019-08, valida 2019-09); se elige el modelo '
               'más rápido a menos de 0,003 de AUC del mejor.',
               'Porcentaje a contactar: el de mayor ganancia en 2019-09.',
               'Semillas offline: cada intento de la búsqueda entrena 1 modelo; el porcentaje a contactar y el test de '
               '2019-10 usan 20 semillas.',
               'Producción: se reentrena cada mes con los últimos 10 meses con clase.')
    description = ('Variables rotas → valor del mes anterior; pesos → percentil del mes; lags y deltas 1 y 2; '
                   'LightGBM con undersampling del 10 % por árbol; el modelo más rápido a menos de 0,003 de AUC del '
                   'mejor de la búsqueda; reentrenada cada mes con los últimos 10 meses con clase.')
    model_family = 'us10_v1'
    r = 0.1

    def train_months(self, month):
        last = _add(month, -2)
        first = max(_add(last, -(WINDOW - 1)), self.ctx.settings.history_first_month)
        return month_range(first, last)

    def backtest_months(self):
        return [201911, 201912]

    def offline_steps(self):
        return [
            ('base_buscar_hiperparametros', 'modeling',
             f'Optuna ({N_TRIALS} intentos): entrena 201901–201908, valida 201909 con AUC', step_search),
            ('base_elegir_corte_y_testear', 'evaluation',
             f'{N_SEEDS_CUT} semillas: porcentaje a contactar en 201909 y test en 201910', step_cut_and_test),
        ]


def _add(m, k):
    from config import add_months
    return add_months(m, k)


def _quick(ctx, normal, quick):
    return quick if ctx.settings.quick_test else normal


def step_search(ctx) -> Outcome:
    st, s, store = Base(ctx), ctx.settings, ctx.store
    n_trials = _quick(ctx, N_TRIALS, 3)
    max_rounds = _quick(ctx, MAX_ROUNDS, 60)
    spec = {'train': SEARCH_TRAIN, 'valid': SEARCH_VALID, 'n_trials': n_trials, 'r': st.r,
            'space': search.SPACE, 'max_rounds': max_rounds, 'early_stopping': EARLY_STOPPING}
    spec = json.loads(json.dumps(spec))     # como queda en params.json (listas en vez de tuplas), para comparar
    cat = st.catalog() if st.catalog_path.exists() else {}
    table = ctx.db.get_offline(st.name, 'trials')
    if cat.get('search', {}).get('spec') == spec and table:
        changed = _choose_model(st, table)
        return Outcome(('Búsqueda ya hecha; se reutiliza. ' if not changed else
                        'Búsqueda ya hecha; se reutiliza con la nueva regla de elección. ') + _describe(st),
                       reused=not changed)

    train = load_months(store, st.feature_recipe, SEARCH_TRAIN)
    valid = load_months(store, st.feature_recipe, [SEARCH_VALID])
    dtrain = lgbm.dataset(train.X, train.target(st.positive_classes), train.names, s.n_threads)
    del train
    dvalid = lgbm.dataset(valid.X, valid.target(st.positive_classes), valid.names, s.n_threads, reference=dtrain)
    sampler_seed, train_seed = lgbm.seeds(s.master_seed, 'busqueda', 2)
    folder = st.offline_folder()
    tag = 'prueba' if s.quick_test else 'v1'
    study = search.run(folder / 'optuna.db', f'{st.name}_{tag}', dtrain, dvalid, valid, st.r, n_trials,
                       sampler_seed, train_seed, s.n_threads, max_rounds, EARLY_STOPPING,
                       s.profit_hit, s.profit_cost)
    table = search.trials_table(study)
    best = table[0]
    top = table[:10]
    robustness = {
        'top10_auc_min': top[-1]['valid_auc'], 'top10_auc_max': top[0]['valid_auc'],
        'top10_params': {k: [round(t[k], 4) for t in top] for k in search.SPACE},
    }
    st.write_catalog({
        'strategy': st.name, 'r': st.r,
        'search': {'spec': spec, 'best_trial': best['trial'], 'best_valid_auc': best['valid_auc'],
                   'trials_done': len(table), 'robustness': robustness},
    })
    ctx.db.set_offline(st.name, 'trials', table)
    _choose_model(st, table)
    return Outcome(f'{len(table)} intentos; el mejor, {best["trial"]}: AUC {best["valid_auc"]:.5f}. ' + _describe(st))


def pick_fastest(table: list[dict]) -> dict:
    """El intento más rápido entre los que quedan a menos de AUC_TOLERANCE del mejor AUC de la búsqueda."""
    best = max(table, key=lambda r: r['valid_auc'])
    near = [r for r in table if r['valid_auc'] >= best['valid_auc'] - AUC_TOLERANCE]
    return min(near, key=lambda r: r['seconds'])


def _choose_model(st, table) -> bool:
    """Escribe en el catálogo el modelo elegido. Devuelve True si cambió."""
    chosen = pick_fastest(table)
    best = max(table, key=lambda r: r['valid_auc'])
    hp = {k: chosen[k] for k in search.SPACE}
    cat = st.catalog()
    changed = cat.get('hyperparameters') != hp or cat.get('num_rounds') != int(chosen['best_iter'])
    st.write_catalog({
        'hyperparameters': hp, 'num_rounds': int(chosen['best_iter']),
        'model_choice': {'rule': f'el más rápido a menos de {AUC_TOLERANCE} de AUC del mejor',
                         'tolerance_auc': AUC_TOLERANCE, 'chosen_trial': int(chosen['trial']),
                         'chosen_valid_auc': chosen['valid_auc'], 'chosen_seconds': chosen['seconds'],
                         'best_trial': int(best['trial']), 'best_valid_auc': best['valid_auc'],
                         'best_seconds': best['seconds']},
    })
    return changed


def _describe(st) -> str:
    c = st.catalog()['model_choice']
    return (f'Modelo: intento {c["chosen_trial"]} (AUC {c["chosen_valid_auc"]:.5f}, {c["chosen_seconds"]:,.0f} s), '
            f'el más rápido a menos de {c["tolerance_auc"]} del mejor ({c["best_trial"]}: AUC '
            f'{c["best_valid_auc"]:.5f}, {c["best_seconds"]:,.0f} s).')


def step_cut_and_test(ctx) -> Outcome:
    st, s, store = Base(ctx), ctx.settings, ctx.store
    cat = st.catalog()
    if 'hyperparameters' not in cat:
        raise StopRun('Falta la búsqueda de hiperparámetros de la Base')
    n_seeds = _quick(ctx, N_SEEDS_CUT, 2)
    spec = {'hp': cat['hyperparameters'], 'rounds': cat['num_rounds'], 'n_seeds': n_seeds,
            'train': SEARCH_TRAIN, 'valid': SEARCH_VALID, 'test': TEST_MONTH}
    if cat.get('cut', {}).get('spec') == json.loads(json.dumps(spec)) and 'share' in cat:
        return Outcome('Corte y test ya calculados; se reutilizan.', reused=True)

    hp, rounds = cat['hyperparameters'], cat['num_rounds']
    train = load_months(store, st.feature_recipe, SEARCH_TRAIN)
    dtrain = lgbm.dataset(train.X, train.target(st.positive_classes), train.names, s.n_threads)
    del train
    valid = load_months(store, st.feature_recipe, [SEARCH_VALID])
    test = load_months(store, st.feature_recipe, [TEST_MONTH])
    seeds = lgbm.seeds(s.master_seed, 'corte', n_seeds)
    cv, ct, auc_v, auc_t, sec, test_scores = [], [], [], [], [], []
    for i, seed in enumerate(seeds):
        booster, seconds = lgbm.train_seed(dtrain, hp, seed, s.n_threads, st.r, rounds)
        pv, pt = booster.predict(valid.X), booster.predict(test.X)
        cv.append(profit_at_shares(valid.baja2(), pv, valid.ids, s.profit_hit, s.profit_cost))
        ct.append(profit_at_shares(test.baja2(), pt, test.ids, s.profit_hit, s.profit_cost))
        auc_v.append(auc(valid.baja2(), pv))
        auc_t.append(auc(test.baja2(), pt))
        sec.append(seconds)
        test_scores.append(pt)
        log.info(f'Corte: semilla {i + 1}/{n_seeds} en {seconds:,.0f} s; AUC 201910 {auc_t[-1]:.5f}')
    cv, ct = np.array(cv), np.array(ct)
    mean_v = cv.mean(axis=0)
    k = int(np.argmax(mean_v))
    share = float(SHARE_GRID[k])
    test_profit = ct[:, k]
    ens = np.mean(test_scores, axis=0)
    ens_curve = profit_at_shares(test.baja2(), ens, test.ids, s.profit_hit, s.profit_cost)
    result = {
        'spec': spec,
        'share': share,
        'valid_profit_mean_at_share': float(mean_v[k]),
        'valid_auc_mean': float(np.mean(auc_v)),
        'test_month': TEST_MONTH,
        'test_profit_per_seed': test_profit.tolist(),
        'test_profit_mean': float(test_profit.mean()),
        'test_profit_sd': float(test_profit.std(ddof=1)) if n_seeds > 1 else 0.0,
        'test_auc_per_seed': auc_t,
        'test_auc_mean': float(np.mean(auc_t)),
        'test_profit_ensemble': float(ens_curve[k]),
        'test_auc_ensemble': auc(test.baja2(), ens),
        'seconds_per_seed_8_months': float(np.mean(sec)),
    }
    # Para el control de tiempo antes de tener modelos de producción: 10 meses ≈ 10/8 de lo que tarda con 8.
    st.write_catalog({'share': share, 'cut': result, 'seconds_per_seed_10_months': float(np.mean(sec)) * 10 / 8})
    ctx.db.set_offline(st.name, 'curves', {'grid': SHARE_GRID.tolist(), 'valid_mean': mean_v.tolist(),
                                           'test_mean': ct.mean(axis=0).tolist(), 'ensemble_test': ens_curve.tolist()})
    return Outcome(f'Porcentaje a contactar: {share:.1%} (máximo de la curva promedio de {n_seeds} semillas en '
                   f'201909). Test 201910: ganancia promedio {test_profit.mean() / 1e6:,.1f} M, AUC promedio '
                   f'{np.mean(auc_t):.5f}; promedio de semillas: {ens_curve[k] / 1e6:,.1f} M.')
