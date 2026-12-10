"""Mecánica de las estrategias que eligen su modelo y su corte en 4 meses de 2019 (rolling 201906–201909).

La usa la Completa (strategies/completa/recipe.py) y la heredan las estrategias descartadas
(strategies/descartadas/). Paso a paso (offline, solo datos 2019):
  0. Búsqueda de hiperparámetros propia (Optuna), si la estrategia la tiene: entrena con los meses de su ventana que
     terminan en 201908 y valida 201909 con AUC.
  1. Candidatos: de los intentos de la búsqueda, los que tienen AUC a menos de 0,003 del mejor y que ningún otro
     intento supera en AUC y en velocidad a la vez; si dos tardan casi lo mismo (menos de 10 % de diferencia), queda
     el de mejor AUC.
  2. Rolling 201906–201909: para cada mes M y cada candidato, `rolling_seeds` semillas entrenadas con los meses que
     había en ese momento (los últimos `window` hasta M-2) y el promedio de sus scores sobre M.
  3. Modelo: por ganancia (choice_rule = 'ganancia': mayor ganancia promedio, con el AUC como control) o por AUC
     (choice_rule = 'auc': mayor AUC; si uno más rápido queda a menos de la variación entre semillas, el más rápido).
  4. Corte: con el ganador, el porcentaje que maximiza la ganancia promedio de los 4 meses.
  5. Test 201910, una vez: el ganador con 20 semillas, las mismas condiciones del test de la Base.
Producción, cada mes M: los últimos `window` meses con clase (M-11 … M-2 con 10).
"""
import hashlib
import json
import time
from functools import partial

import numpy as np

from config import Outcome, StopRun, add_months, log, month_range
from evaluation.metrics import SHARE_GRID, auc, profit_at_shares
from modeling import lgbm, load_months, search
from storage import commit, tmp_path, write_text_atomic
from strategies.core import Strategy

ROLL_MONTHS = [201906, 201907, 201908, 201909]
LAST_2019_TRAIN = 201908      # último mes de entrenamiento de la búsqueda y del test (valida 201909, prueba 201910)
TEST_MONTH = 201910
WINDOW = 10                   # meses de entrenamiento (los que haya, hasta este número)
N_SEEDS = 20                  # semillas del test 201910 (iguales para todas, así se comparan) y del rolling por defecto
AUC_TOLERANCE = 0.003      # candidatos: a menos de esto del mejor AUC de la búsqueda
TIME_NOISE = 0.10          # diferencias de tiempo menores a 10 % se consideran iguales


class RollingStrategy(Strategy):
    """Base de las estrategias con rolling. Cada una define sus atributos (variables, familia de modelos, de qué
    búsqueda salen los candidatos, regla de elección, semillas del rolling y ventana)."""
    r = 0.1
    trials_source = ''           # de qué búsqueda de Optuna salen los candidatos (su propio nombre: búsqueda propia)
    choice_rule = 'auc'          # 'auc': mayor AUC (empate → el más rápido); 'ganancia': mayor ganancia con control de AUC
    window = WINDOW
    rolling_seeds = N_SEEDS      # semillas por candidato y mes en el rolling
    rolling_shared_with = None   # otra estrategia con modelos idénticos en los meses sin columnas afuera (se copian)

    def train_months(self, month):
        """Los últimos `window` meses con clase completa (M-2 hacia atrás), los que haya desde 201901."""
        last = add_months(month, -2)
        first = max(add_months(last, -(self.window - 1)), self.ctx.settings.history_first_month)
        return month_range(first, last)

    def backtest_months(self):
        return [201911, 201912]

    def offline_steps(self):
        """Pasos de la definición offline. Con búsqueda propia (trials_source = su nombre), primero la búsqueda.
        Si la estrategia deja columnas afuera según el mes (Completa), cada paso entrena y predice sin las del mes
        que predice."""
        p, cls = self.step_prefix, type(self)
        own = self.trials_source == self.name
        source = 'su propia búsqueda' if own else f'la búsqueda de {self.trials_source}'
        tm = self.test_train_months()
        span = f'{tm[0]}–{tm[-1]}'
        rule = ('Mayor ganancia promedio en los 4 meses, entre los que no quedan peor en AUC que la variación entre '
                'semillas' if self.choice_rule == 'ganancia' else
                'Mayor AUC promedio en los 4 meses (empate → el más rápido)')
        steps = []
        if own:
            steps.append((f'{p}_buscar_hiperparametros', 'modeling',
                          f'Optuna (100 intentos) con los datos de esta estrategia: entrena {span}, valida 201909 '
                          f'con AUC',
                          partial(step_search_own, cls=cls)))
        steps += [
            (f'{p}_elegir_candidatos', 'modeling',
             f'De {source}: los mejores y más rápidos (AUC a menos de 0,003 del mejor)', partial(step_candidates, cls=cls)),
            (f'{p}_rolling_2019', 'modeling',
             f'Cada candidato, {self.rolling_seeds} semillas, en 201906–201909 (entrenando con los últimos {self.window} meses '
             f'que había en ese momento)',
             partial(step_rolling, cls=cls)),
            (f'{p}_elegir_modelo_y_corte', 'evaluation', f'{rule}; corte = máximo de la ganancia promedio',
             partial(step_choose, cls=cls)),
            (f'{p}_test_201910', 'evaluation',
             f'El ganador, {N_SEEDS} semillas con {span}, en 201910', partial(step_test, cls=cls)),
        ]
        return steps

    def search_train_months(self) -> list[int]:
        """Meses de entrenamiento de la búsqueda propia y del test: los de la ventana que terminan en 201908 (con 10,
        201901–201908, como la de la Base; con 4, 201905–201908). La búsqueda valida 201909 y el test prueba 201910."""
        return self.train_months(add_months(LAST_2019_TRAIN, 2))

    def test_train_months(self) -> list[int]:
        return self.search_train_months()


def _n_seeds(ctx):
    """Semillas del test 201910."""
    return 2 if ctx.settings.quick_test else N_SEEDS


def _rolling_seeds(ctx, st):
    return 2 if ctx.settings.quick_test else st.rolling_seeds


def _folder(ctx, st):
    return st.offline_folder()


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


def step_candidates(ctx, cls=None) -> Outcome:
    st = cls(ctx)
    trials = ctx.db.get_offline(st.trials_source, 'trials')
    if not trials:
        raise StopRun(f'{st.short} elige entre los intentos de la búsqueda de {st.trials_source}: falta terminarla')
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


# ---------- 0. búsqueda propia ----------
SEARCH_VALID = 201909


def step_search_own(ctx, cls) -> Outcome:
    """Optuna con los datos de la estrategia (sus variables y su forma de armar el entrenamiento), igual que la de la Base:
    puntaje = AUC en 201909, que también da el número de árboles (early stopping)."""
    from strategies.base.recipe import EARLY_STOPPING, MAX_ROUNDS, N_TRIALS
    st, s, store = cls(ctx), ctx.settings, ctx.store
    months = st.search_train_months()
    n_trials = 3 if s.quick_test else N_TRIALS
    max_rounds = 60 if s.quick_test else MAX_ROUNDS
    spec = {'train': months, 'valid': SEARCH_VALID, 'n_trials': n_trials, 'r': st.r, 'space': search.SPACE,
            'max_rounds': max_rounds, 'early_stopping': EARLY_STOPPING, 'recipe': st.feature_recipe}
    exclude = sorted(st.excluded_columns(SEARCH_VALID))
    if exclude:
        spec['excluded'] = exclude
    spec = json.loads(json.dumps(spec))     # como queda en params.json (listas en vez de tuplas), para comparar
    cat = st.catalog() if st.catalog_path.exists() else {}
    table = ctx.db.get_offline(st.name, 'trials')
    if cat.get('search', {}).get('spec') == spec and table:
        best = table[0]
        return Outcome(f'Búsqueda ya hecha ({len(table)} intentos; el mejor, {best["trial"]}: AUC '
                       f'{best["valid_auc"]:.5f}); se reutiliza.', reused=True)
    train = st.load_train(months, exclude)
    dtrain = lgbm.dataset(train.X, train.target(st.positive_classes), train.names, s.n_threads)
    rows = len(train.ids)
    del train
    valid = load_months(store, st.feature_recipe, [SEARCH_VALID], exclude=exclude)
    dvalid = lgbm.dataset(valid.X, valid.target(st.positive_classes), valid.names, s.n_threads, reference=dtrain)
    sampler_seed, train_seed = lgbm.seeds(s.master_seed, 'busqueda', 2)
    # el nombre del estudio depende de la especificación: si cambia, no se mezclan intentos viejos con nuevos
    tag = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]
    study = search.run(_folder(ctx, st) / 'optuna.db', f'{st.name}_{tag}', dtrain, dvalid, valid, st.r, n_trials,
                       sampler_seed, train_seed, s.n_threads, max_rounds, EARLY_STOPPING, s.profit_hit, s.profit_cost,
                       on_trial=lambda done, total: ctx.progress(f'Optuna {st.short}: {done} de {total} intentos'))
    table = search.trials_table(study)
    best = table[0]
    st.write_catalog({'strategy': st.name, 'r': st.r,
                      'search': {'spec': spec, 'best_trial': best['trial'], 'best_valid_auc': best['valid_auc'],
                                 'trials_done': len(table), 'train_rows': rows, 'study': f'{st.name}_{tag}'}})
    ctx.db.set_offline(st.name, 'trials', table)
    return Outcome(f'{len(table)} intentos con {months[0]}–{months[-1]} ({rows:,} filas); '
                   f'el mejor, {best["trial"]}: AUC {best["valid_auc"]:.5f} en 201909.')


# ---------- 2. rolling ----------
def step_rolling(ctx, cls=None) -> Outcome:
    st, s, store = cls(ctx), ctx.settings, ctx.store
    cands = st.catalog().get('candidates')
    if not cands:
        raise StopRun(f'Faltan los candidatos de {st.short}')
    n = _rolling_seeds(ctx, st)
    seeds = lgbm.seeds(s.master_seed, 'rolling', n)
    total = len(ROLL_MONTHS) * len(cands) * n
    done = trained = copied_total = 0
    for m in ROLL_MONTHS:
        folder = _folder(ctx, st) / 'rolling' / str(m)
        todo = [(c, i) for c in cands for i in range(n)
                if not (folder / f't{c["trial"]}_s{i + 1}.npy').exists()]
        done += len(cands) * n - len(todo)
        if not todo:
            continue
        months = st.train_months(m)
        exclude = st.excluded_columns(m)
        if exclude:
            log.info(f'{st.short} rolling {m}: modelos sin {len(exclude)} columnas (variables rotas del mes)')
        elif st.rolling_shared_with:
            # Mes sin columnas afuera: el modelo es exactamente el de la otra estrategia (mismos datos, candidato,
            # semilla y meses); se copian sus predicciones en vez de entrenar lo mismo otra vez.
            copied = _copy_rolling(ctx, st, m, months, todo, seeds)
            done += copied
            copied_total += copied
            todo = [(c, i) for c, i in todo if not (folder / f't{c["trial"]}_s{i + 1}.npy').exists()]
            if not todo:
                continue
        train = st.load_train(months, exclude)
        dtrain = lgbm.dataset(train.X, train.target(st.positive_classes), train.names, s.n_threads)
        rows = len(train.ids)
        del train
        target = load_months(store, st.feature_recipe, [m], exclude=exclude)
        _save_array(folder / 'ids.npy', target.ids)
        _save_array(folder / 'baja2.npy', target.baja2().astype(np.int8))
        for c, i in todo:
            booster, seconds = lgbm.train_seed(dtrain, c['hyperparameters'], seeds[i], s.n_threads, st.r,
                                               c['num_rounds'])
            pred = booster.predict(target.X).astype(np.float32)
            _save_array(folder / f't{c["trial"]}_s{i + 1}.npy', pred)
            write_text_atomic(folder / f't{c["trial"]}_s{i + 1}.json',
                              json.dumps({'seconds': seconds, 'months': months, 'rows': rows, 'seed': seeds[i],
                                          'excluded': exclude}))
            done += 1
            trained += 1
            log.info(f'{st.short} rolling {m}: intento {c["trial"]}, semilla {i + 1}/{n} en {seconds:,.0f} s '
                     f'(AUC {auc(target.baja2(), pred):.5f}) — {done}/{total}')
            ctx.progress(f'Rolling: {done} de {total} modelos (mes {m}, intento {c["trial"]})')
        del dtrain, target
    copied = f'; {copied_total} copiados de {st.rolling_shared_with} (meses sin rotas)' if copied_total else ''
    if not trained and not copied_total:
        return Outcome(f'Rolling ya calculado ({total} modelos); se reutiliza.', reused=True)
    return Outcome(f'Rolling: {trained} modelos entrenados{copied} ({total} en total: {len(ROLL_MONTHS)} meses × '
                   f'{len(cands)} candidatos × {n} semillas).')


def _copy_rolling(ctx, st, m, months, todo, seeds) -> int:
    """Copia del rolling de st.rolling_shared_with las predicciones de (candidato, semilla) que coinciden en todo:
    mismos hiperparámetros y árboles, misma semilla, mismos meses y sin columnas afuera. Devuelve cuántas copió."""
    from strategies import get_strategy
    other = get_strategy(st.rolling_shared_with, ctx)
    if other.feature_recipe != st.feature_recipe or other.r != st.r:
        return 0
    theirs = {c['trial']: c for c in (other.catalog().get('candidates') or [])} if other.catalog_path.exists() else {}
    src, dst = _folder(ctx, other) / 'rolling' / str(m), _folder(ctx, st) / 'rolling' / str(m)
    n = 0
    for c, i in todo:
        o = theirs.get(c['trial'])
        f, meta = src / f't{c["trial"]}_s{i + 1}.npy', src / f't{c["trial"]}_s{i + 1}.json'
        if not o or o['hyperparameters'] != c['hyperparameters'] or o['num_rounds'] != c['num_rounds'] \
                or not f.exists() or not meta.exists():
            continue
        info = json.loads(meta.read_text())
        if info.get('months') != months or info.get('seed') != seeds[i] or info.get('excluded'):
            continue
        if not (dst / 'ids.npy').exists():
            for name in ('ids.npy', 'baja2.npy'):
                _save_array(dst / name, np.load(src / name))
        _save_array(dst / f.name, np.load(f))
        write_text_atomic(dst / meta.name, json.dumps({**info, 'copied_from': other.name}))
        n += 1
    if n:
        log.info(f'{st.short} rolling {m}: {n} modelos copiados de {other.short} (sin columnas afuera, idénticos)')
    return n


def rolling_results(ctx, cls=None) -> dict:
    """Lee el rolling: por candidato y mes, AUC del promedio de semillas, AUC de cada semilla, segundos y curvas."""
    st, s = cls(ctx), ctx.settings
    cands = st.catalog()['candidates']
    n = _rolling_seeds(ctx, st)
    out = {}
    for c in cands:
        per_month = {}
        for m in ROLL_MONTHS:
            folder = _folder(ctx, st) / 'rolling' / str(m)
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
def step_choose(ctx, cls=None) -> Outcome:
    st = cls(ctx)
    cat = st.catalog()
    cands = {c['trial']: c for c in cat['candidates']}
    res = rolling_results(ctx, cls)
    table = []
    for t, per_month in res.items():
        mean_curve = np.mean([v['curve_seeds_mean'] for v in per_month.values()], axis=0)
        kt = int(np.argmax(mean_curve))
        table.append({
            'trial': t,
            'auc_mean': float(np.mean([v['auc_ensemble'] for v in per_month.values()])),
            'auc_by_month': {str(m): v['auc_ensemble'] for m, v in per_month.items()},
            'auc_seed_sd': float(np.mean([np.std(v['auc_seeds'], ddof=1) for v in per_month.values()])),
            'seconds_per_seed': float(np.mean([np.mean(v['seconds_seeds']) for v in per_month.values()])),
            'search_auc': cands[t]['search_auc'],
            # ganancia promedio por mes (promedio de las semillas) en el % donde su curva promedio es máxima
            'profit_mean': float(mean_curve[kt]), 'profit_share': float(SHARE_GRID[kt]),
            'profit_by_month': {str(m): float(v['curve_seeds_mean'][kt]) for m, v in per_month.items()},
        })
    best = max(table, key=lambda r: r['auc_mean'])
    tolerance = best['auc_seed_sd']
    tied = [r for r in table if r['auc_mean'] >= best['auc_mean'] - tolerance]
    if st.choice_rule == 'ganancia':
        # Mayor ganancia; el AUC controla: solo compiten los que no quedan peor que el mejor AUC por más que la
        # variación entre semillas.
        winner = max(tied, key=lambda r: r['profit_mean'])
    else:
        # Mayor AUC; si uno más rápido queda a menos de la variación entre semillas, gana el más rápido.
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
        'choice': {'rule': st.choice_rule, 'rolling_seeds': _rolling_seeds(ctx, st), 'table': sorted(table, key=lambda r: r['seconds_per_seed']),
                   'best_trial': best['trial'], 'tolerance_auc': tolerance, 'winner_trial': winner['trial'],
                   'profit_curve_mean': curve.tolist(), 'by_month': by_month,
                   'profit_mean_at_share': float(curve[k])},
    })
    ctx.db.set_offline(st.name, 'rolling_curves', {
        'grid': SHARE_GRID.tolist(),
        'by_trial': {str(t): {str(m): v['curve_seeds_mean'].tolist() for m, v in pm.items()} for t, pm in res.items()}})
    if st.choice_rule == 'ganancia':
        top_auc = ' (también el de mayor AUC)' if winner['trial'] == best['trial'] else \
            f' (el de mayor AUC es el {best["trial"]}; el ganador queda a menos de la variación entre semillas)'
        return Outcome(f'Ganador por ganancia: intento {winner["trial"]}{top_auc}: {winner["profit_mean"] / 1e6:,.1f} M '
                       f'por mes en 201906–201909, AUC promedio {winner["auc_mean"]:.5f}, '
                       f'{winner["seconds_per_seed"]:,.0f} s por semilla. Porcentaje a contactar: {share:.1%}.')
    same = ' (el mismo que el mejor)' if winner['trial'] == best['trial'] else \
        f' (más rápido que el mejor, el {best["trial"]}, y a menos de la variación entre semillas)'
    return Outcome(f'Ganador: intento {winner["trial"]}{same}: AUC promedio {winner["auc_mean"]:.5f} en 201906–201909, '
                   f'{winner["seconds_per_seed"]:,.0f} s por semilla. Tolerancia (desvío entre semillas) '
                   f'{tolerance:.5f}. Porcentaje a contactar: {share:.1%} (ganancia promedio '
                   f'{curve[k] / 1e6:,.1f} M por mes).')


# ---------- 5. test ----------
def step_test(ctx, cls=None) -> Outcome:
    st, s, store = cls(ctx), ctx.settings, ctx.store
    cat = st.catalog()
    if 'choice' not in cat:
        raise StopRun(f'Falta elegir el modelo de {st.short}')
    n = _n_seeds(ctx)
    spec = {'hp': cat['hyperparameters'], 'rounds': cat['num_rounds'], 'share': cat['share'], 'n_seeds': n,
            'train': st.test_train_months(), 'test': TEST_MONTH}
    exclude = sorted(st.excluded_columns(TEST_MONTH))
    if exclude:
        spec['excluded'] = exclude
    if cat.get('test', {}).get('spec') == json.loads(json.dumps(spec)):
        return Outcome('Test 201910 ya calculado; se reutiliza.', reused=True)
    hp, rounds, share = cat['hyperparameters'], cat['num_rounds'], cat['share']
    train = st.load_train(st.test_train_months(), exclude)
    dtrain = lgbm.dataset(train.X, train.target(st.positive_classes), train.names, s.n_threads)
    del train
    test = load_months(store, st.feature_recipe, [TEST_MONTH], exclude=exclude)
    y = test.baja2()
    k = int(np.argmin(np.abs(SHARE_GRID - share)))
    # Mismas semillas que el corte de la Base ('corte'): si gana su configuración, el test es idéntico al suyo.
    seeds = lgbm.seeds(s.master_seed, 'corte', n)
    preds, profits, aucs, secs = [], [], [], []
    for i, seed in enumerate(seeds):
        booster, seconds = lgbm.train_seed(dtrain, hp, seed, s.n_threads, st.r, rounds)
        p = booster.predict(test.X)
        preds.append(p)
        profits.append(float(profit_at_shares(y, p, test.ids, s.profit_hit, s.profit_cost)[k]))
        aucs.append(auc(y, p))
        secs.append(seconds)
        log.info(f'{st.short} test: semilla {i + 1}/{n} en {seconds:,.0f} s; AUC 201910 {aucs[-1]:.5f}')
    ens = np.mean(preds, axis=0)
    result = {
        'spec': spec, 'test_month': TEST_MONTH,
        'test_profit_per_seed': profits, 'test_profit_mean': float(np.mean(profits)),
        'test_auc_per_seed': aucs, 'test_auc_mean': float(np.mean(aucs)),
        'test_profit_ensemble': float(profit_at_shares(y, ens, test.ids, s.profit_hit, s.profit_cost)[k]),
        'test_auc_ensemble': auc(y, ens),
        'seconds_per_seed_8_months': float(np.mean(secs)),
        'excluded_columns': len(exclude),
    }
    # Para el control de tiempo antes de tener modelos de producción: con la ventana de producción (10 meses, o 4 en
    # la descartada S7) tarda ≈ ventana / meses del test lo que tardó acá (10/8 con 10 meses; 4/4 con 4).
    factor = st.window / len(st.test_train_months())
    st.write_catalog({'test': result, 'seconds_per_seed_10_months': float(np.mean(secs)) * factor})
    from strategies.base.recipe import Base
    s1 = Base(ctx).catalog().get('cut', {})
    vs = (f' La Base en las mismas condiciones: {s1["test_profit_mean"] / 1e6:,.1f} M por semilla, '
          f'{s1["test_profit_ensemble"] / 1e6:,.1f} M el promedio.') if s1 else ''
    return Outcome(f'Test 201910 ({share:.1%}): ganancia {np.mean(profits) / 1e6:,.1f} M por semilla, '
                   f'{result["test_profit_ensemble"] / 1e6:,.1f} M el promedio de {n}; AUC {np.mean(aucs):.5f}.' + vs)
