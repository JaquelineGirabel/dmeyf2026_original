"""S3: la receta de S1 con un modelo elegido en 4 meses de 2019 (y más rápido si es igual de bueno).

Una sola idea: S1 elige su modelo y su corte mirando un solo mes (201909), con un margen amplio (el más rápido a
menos de 0,003 de AUC del mejor). S3 elige entre los mejores intentos de la búsqueda de S1 mirando 4 meses, con
20 semillas, y acepta uno más rápido solo si queda a menos de la variación entre semillas; el corte también sale
de los 4 meses. Si gana el mismo modelo que S1, comparten los modelos y solo difieren en el corte.

Paso a paso (offline, solo datos 2019; el detalle está en el README, "Estrategia S3, paso a paso"):
  1. Candidatos: de los 100 intentos de Optuna de S1, los que tienen AUC a menos de 0,003 del mejor y que ningún
     otro intento supera en AUC y en velocidad a la vez; si dos tardan casi lo mismo (menos de 10 % de diferencia)
     queda el de mejor AUC.
  2. Rolling 201906–201909: para cada mes M y cada candidato, 20 semillas entrenadas con los meses que había en
     ese momento (201901 … M-2) y el promedio de sus scores sobre M.
  3. Modelo: el de mayor AUC promedio en los 4 meses. Si uno más rápido queda a menos de la variación entre
     semillas (desvío del AUC de una semilla), gana el más rápido.
  4. Corte: con el ganador, el porcentaje que maximiza la ganancia promedio de los 4 meses.
  5. Test 201910, una vez: el ganador con 20 semillas entrenadas con 201901–201908, las mismas condiciones del
     test de S1, para compararlas.
Producción, cada mes M: igual que S1 (últimos 10 meses con clase, M-11 … M-2; semillas según strategies/base.py).
"""
import json
import time

import numpy as np

from config import Outcome, StopRun, add_months, log, month_range
from evaluation.metrics import SHARE_GRID, auc, profit_at_shares
from modeling import lgbm, load_months, search
from storage import commit, tmp_path, write_text_atomic
from strategies.base import Strategy

ROLL_MONTHS = [201906, 201907, 201908, 201909]
TEST_TRAIN = month_range(201901, 201908)
TEST_MONTH = 201910
WINDOW = 10
N_SEEDS = 20
AUC_TOLERANCE = 0.003      # candidatos: a menos de esto del mejor AUC de la búsqueda
TIME_NOISE = 0.10          # diferencias de tiempo menores a 10 % se consideran iguales


class S3(Strategy):
    name = 's3_robusta'
    title = 'S3 · Modelo elegido en 4 meses de 2019'
    description = ('La receta de S1 con el modelo elegido entre los mejores de la búsqueda mirando 4 meses de 2019 '
                   '(201906–201909) con 20 semillas; si uno más rápido es igual de bueno, gana el más rápido.')
    model_family = 'us10_v1'     # la misma familia que S1: si gana la configuración de S1, comparten modelos
    r = 0.1

    def train_months(self, month):
        last = add_months(month, -2)
        first = max(add_months(last, -(WINDOW - 1)), self.ctx.settings.history_first_month)
        return month_range(first, last)

    def backtest_months(self):
        return [201911, 201912]

    def offline_steps(self):
        return [
            ('s3_elegir_candidatos', 'modeling',
             'De la búsqueda de S1: los mejores y más rápidos (AUC a menos de 0,003 del mejor)', step_candidates),
            ('s3_rolling_2019', 'modeling',
             f'Cada candidato, {N_SEEDS} semillas, en 201906–201909 (entrenando con los meses de ese momento)',
             step_rolling),
            ('s3_elegir_modelo_y_corte', 'evaluation',
             'Mayor AUC promedio en los 4 meses (empate → el más rápido); corte = máximo de la ganancia promedio',
             step_choose),
            ('s3_test_201910', 'evaluation',
             f'El ganador, {N_SEEDS} semillas con 201901–201908, en 201910 (como el test de S1)', step_test),
        ]


def _n_seeds(ctx):
    return 2 if ctx.settings.quick_test else N_SEEDS


def _folder(ctx):
    return ctx.store.root / 'offline' / S3.name


def _save_array(path, arr):
    tmp = tmp_path(path)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    commit(tmp, path)


# ---------- 1. candidatos ----------
def pick_candidates(trials: list[dict]) -> list[dict]:
    """Frontera rápido/bueno: recorriendo de más rápido a más lento, un intento entra si supera en AUC a todos los
    más rápidos. Si dos de la frontera tardan casi lo mismo, queda el de mejor AUC."""
    best = max(trials, key=lambda r: r['valid_auc'])
    near = sorted([r for r in trials if r['valid_auc'] >= best['valid_auc'] - AUC_TOLERANCE],
                  key=lambda r: r['seconds'])
    front, top = [], -1.0
    for r in near:
        if r['valid_auc'] > top:
            front.append(r)
            top = r['valid_auc']
    kept = []
    for r in front:
        if kept and r['seconds'] < kept[-1]['seconds'] * (1 + TIME_NOISE):
            kept[-1] = r
        else:
            kept.append(r)
    return kept


def step_candidates(ctx) -> Outcome:
    st = S3(ctx)
    trials = ctx.db.get_offline('s1_us10', 'trials')
    if not trials:
        raise StopRun('S3 elige entre los intentos de la búsqueda de S1: falta terminar la búsqueda de S1')
    kept = pick_candidates(trials)
    cands = [{'trial': int(r['trial']), 'hyperparameters': {k: r[k] for k in search.SPACE},
              'num_rounds': int(r['best_iter']), 'search_auc': r['valid_auc'], 'search_seconds': r['seconds']}
             for r in kept]
    current = st.catalog() if st.catalog_path.exists() else {}
    if current.get('candidates') == cands:
        return Outcome(f'Candidatos ya elegidos ({len(cands)}); se reutilizan.', reused=True)
    st.write_catalog({'strategy': st.name, 'r': st.r, 'candidates': cands})
    desc = ', '.join(f'{c["trial"]} (AUC {c["search_auc"]:.5f}, {c["search_seconds"]:.0f} s)' for c in cands)
    return Outcome(f'{len(cands)} candidatos, de más rápido a más lento: {desc}.')


# ---------- 2. rolling ----------
def _roll_train_months(ctx, m):
    last = add_months(m, -2)
    first = max(add_months(last, -(WINDOW - 1)), ctx.settings.history_first_month)
    return month_range(first, last)


def step_rolling(ctx) -> Outcome:
    st, s, store = S3(ctx), ctx.settings, ctx.store
    cands = st.catalog().get('candidates')
    if not cands:
        raise StopRun('Faltan los candidatos de S3')
    n = _n_seeds(ctx)
    seeds = lgbm.seeds(s.master_seed, 'rolling', n)
    total = len(ROLL_MONTHS) * len(cands) * n
    done = trained = 0
    for m in ROLL_MONTHS:
        folder = _folder(ctx) / 'rolling' / str(m)
        todo = [(c, i) for c in cands for i in range(n)
                if not (folder / f't{c["trial"]}_s{i + 1}.npy').exists()]
        done += len(cands) * n - len(todo)
        if not todo:
            continue
        months = _roll_train_months(ctx, m)
        train = load_months(store, st.feature_recipe, months)
        dtrain = lgbm.dataset(train.X, train.target(st.positive_classes), train.names, s.n_threads)
        rows = len(train.ids)
        del train
        target = load_months(store, st.feature_recipe, [m])
        _save_array(folder / 'ids.npy', target.ids)
        _save_array(folder / 'baja2.npy', target.baja2().astype(np.int8))
        for c, i in todo:
            booster, seconds = lgbm.train_seed(dtrain, c['hyperparameters'], seeds[i], s.n_threads, st.r,
                                               c['num_rounds'])
            pred = booster.predict(target.X).astype(np.float32)
            _save_array(folder / f't{c["trial"]}_s{i + 1}.npy', pred)
            write_text_atomic(folder / f't{c["trial"]}_s{i + 1}.json',
                              json.dumps({'seconds': seconds, 'months': months, 'rows': rows, 'seed': seeds[i]}))
            done += 1
            trained += 1
            log.info(f'S3 rolling {m}: intento {c["trial"]}, semilla {i + 1}/{n} en {seconds:,.0f} s '
                     f'(AUC {auc(target.baja2(), pred):.5f}) — {done}/{total}')
            ctx.progress(f'Rolling: {done} de {total} modelos (mes {m}, intento {c["trial"]})')
        del dtrain, target
    if not trained:
        return Outcome(f'Rolling ya calculado ({total} modelos); se reutiliza.', reused=True)
    return Outcome(f'Rolling: {trained} modelos entrenados ({total} en total: {len(ROLL_MONTHS)} meses × '
                   f'{len(cands)} candidatos × {n} semillas).')


def rolling_results(ctx) -> dict:
    """Lee el rolling: por candidato y mes, AUC del promedio de semillas, AUC de cada semilla, segundos y curvas."""
    st, s = S3(ctx), ctx.settings
    cands = st.catalog()['candidates']
    n = _n_seeds(ctx)
    out = {}
    for c in cands:
        per_month = {}
        for m in ROLL_MONTHS:
            folder = _folder(ctx) / 'rolling' / str(m)
            ids, y = np.load(folder / 'ids.npy'), np.load(folder / 'baja2.npy')
            preds = [np.load(folder / f't{c["trial"]}_s{i + 1}.npy') for i in range(n)]
            secs = [json.loads((folder / f't{c["trial"]}_s{i + 1}.json').read_text())['seconds'] for i in range(n)]
            ens = np.mean(preds, axis=0)
            per_month[m] = {
                'auc_ensemble': auc(y, ens),
                'auc_seeds': [auc(y, p) for p in preds],
                'seconds_seeds': secs,
                'curve_seeds_mean': np.mean([profit_at_shares(y, p, ids, s.profit_hit, s.profit_cost)
                                             for p in preds], axis=0),
                'curve_ensemble': profit_at_shares(y, ens, ids, s.profit_hit, s.profit_cost),
            }
        out[c['trial']] = per_month
    return out


# ---------- 3–4. modelo y corte ----------
def step_choose(ctx) -> Outcome:
    st = S3(ctx)
    cat = st.catalog()
    cands = {c['trial']: c for c in cat['candidates']}
    res = rolling_results(ctx)
    table = []
    for t, per_month in res.items():
        table.append({
            'trial': t,
            'auc_mean': float(np.mean([v['auc_ensemble'] for v in per_month.values()])),
            'auc_by_month': {str(m): v['auc_ensemble'] for m, v in per_month.items()},
            'auc_seed_sd': float(np.mean([np.std(v['auc_seeds'], ddof=1) for v in per_month.values()])),
            'seconds_per_seed': float(np.mean([np.mean(v['seconds_seeds']) for v in per_month.values()])),
            'search_auc': cands[t]['search_auc'],
        })
    best = max(table, key=lambda r: r['auc_mean'])
    tolerance = best['auc_seed_sd']
    tied = [r for r in table if r['auc_mean'] >= best['auc_mean'] - tolerance]
    winner = min(tied, key=lambda r: r['seconds_per_seed'])

    curve = np.mean([v['curve_seeds_mean'] for v in res[winner['trial']].values()], axis=0)
    k = int(np.argmax(curve))
    share = float(SHARE_GRID[k])
    by_month = {str(m): {'profit_at_share': float(v['curve_seeds_mean'][k]),
                         'best_share': float(SHARE_GRID[int(np.argmax(v['curve_seeds_mean']))])}
                for m, v in res[winner['trial']].items()}
    c = cands[winner['trial']]
    st.write_catalog({
        'hyperparameters': c['hyperparameters'], 'num_rounds': c['num_rounds'], 'share': share,
        'choice': {'table': sorted(table, key=lambda r: r['seconds_per_seed']), 'best_trial': best['trial'],
                   'tolerance_auc': tolerance, 'winner_trial': winner['trial'],
                   'profit_curve_mean': curve.tolist(), 'by_month': by_month,
                   'profit_mean_at_share': float(curve[k])},
    })
    ctx.db.set_offline(st.name, 'rolling_curves', {
        'grid': SHARE_GRID.tolist(),
        'by_trial': {str(t): {str(m): v['curve_seeds_mean'].tolist() for m, v in pm.items()} for t, pm in res.items()}})
    same = ' (el mismo que el mejor)' if winner['trial'] == best['trial'] else \
        f' (más rápido que el mejor, el {best["trial"]}, y a menos de la variación entre semillas)'
    return Outcome(f'Ganador: intento {winner["trial"]}{same}: AUC promedio {winner["auc_mean"]:.5f} en 201906–201909, '
                   f'{winner["seconds_per_seed"]:,.0f} s por semilla. Tolerancia (desvío entre semillas) '
                   f'{tolerance:.5f}. Porcentaje a contactar: {share:.1%} (ganancia promedio '
                   f'{curve[k] / 1e6:,.1f} M por mes).')


# ---------- 5. test ----------
def step_test(ctx) -> Outcome:
    st, s, store = S3(ctx), ctx.settings, ctx.store
    cat = st.catalog()
    if 'choice' not in cat:
        raise StopRun('Falta elegir el modelo de S3')
    n = _n_seeds(ctx)
    spec = {'hp': cat['hyperparameters'], 'rounds': cat['num_rounds'], 'share': cat['share'], 'n_seeds': n,
            'train': TEST_TRAIN, 'test': TEST_MONTH}
    if cat.get('test', {}).get('spec') == spec:
        return Outcome('Test 201910 ya calculado; se reutiliza.', reused=True)
    hp, rounds, share = cat['hyperparameters'], cat['num_rounds'], cat['share']
    train = load_months(store, st.feature_recipe, TEST_TRAIN)
    dtrain = lgbm.dataset(train.X, train.target(st.positive_classes), train.names, s.n_threads)
    del train
    test = load_months(store, st.feature_recipe, [TEST_MONTH])
    y = test.baja2()
    k = int(np.argmin(np.abs(SHARE_GRID - share)))
    # Mismas semillas que el corte de S1 ('corte'): si gana la configuración de S1, el test es idéntico al suyo.
    seeds = lgbm.seeds(s.master_seed, 'corte', n)
    preds, profits, aucs, secs = [], [], [], []
    for i, seed in enumerate(seeds):
        booster, seconds = lgbm.train_seed(dtrain, hp, seed, s.n_threads, st.r, rounds)
        p = booster.predict(test.X)
        preds.append(p)
        profits.append(float(profit_at_shares(y, p, test.ids, s.profit_hit, s.profit_cost)[k]))
        aucs.append(auc(y, p))
        secs.append(seconds)
        log.info(f'S3 test: semilla {i + 1}/{n} en {seconds:,.0f} s; AUC 201910 {aucs[-1]:.5f}')
    ens = np.mean(preds, axis=0)
    result = {
        'spec': spec, 'test_month': TEST_MONTH,
        'test_profit_per_seed': profits, 'test_profit_mean': float(np.mean(profits)),
        'test_auc_per_seed': aucs, 'test_auc_mean': float(np.mean(aucs)),
        'test_profit_ensemble': float(profit_at_shares(y, ens, test.ids, s.profit_hit, s.profit_cost)[k]),
        'test_auc_ensemble': auc(y, ens),
        'seconds_per_seed_8_months': float(np.mean(secs)),
    }
    # Para el control de tiempo antes de tener modelos de producción: 10 meses ≈ 10/8 de lo que tarda con 8.
    st.write_catalog({'test': result, 'seconds_per_seed_10_months': float(np.mean(secs)) * 10 / 8})
    from strategies.s1_us10.recipe import S1
    s1 = S1(ctx).catalog().get('cut', {})
    vs = (f' S1 en las mismas condiciones: {s1["test_profit_mean"] / 1e6:,.1f} M por semilla, '
          f'{s1["test_profit_ensemble"] / 1e6:,.1f} M el promedio.') if s1 else ''
    return Outcome(f'Test 201910 ({share:.1%}): ganancia {np.mean(profits) / 1e6:,.1f} M por semilla, '
                   f'{result["test_profit_ensemble"] / 1e6:,.1f} M el promedio de {n}; AUC {np.mean(aucs):.5f}.' + vs)
