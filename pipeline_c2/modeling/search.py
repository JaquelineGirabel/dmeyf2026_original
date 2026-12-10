"""Búsqueda de hiperparámetros con Optuna (solo offline, nunca en producción).

- Puntaje de cada intento: AUC en el mes de validación. El mismo mes corta el entrenamiento (early stopping)
  cuando el AUC deja de mejorar, y así da el número de árboles.
- Cada intento es un solo entrenamiento con una semilla fija (la de la búsqueda): es una medición con ruido.
  Por eso después se mira la estabilidad de los mejores intentos, y el corte se elige con muchas semillas.
- La búsqueda se guarda en un archivo SQLite: si se corta, al relanzarla sigue con los intentos que faltan.
"""
import time

import lightgbm as lgb
import optuna

from config import log
from evaluation.metrics import auc, profit_at_shares

from . import lgbm

SPACE = {
    # nombre: (mínimo, máximo, tipo, escala logarítmica)
    'num_leaves': (8, 256, 'int', True),
    'learning_rate': (0.01, 0.3, 'float', True),
    'min_data_in_leaf': (20, 5000, 'int', True),
    'feature_fraction': (0.1, 1.0, 'float', False),
    'bagging_fraction': (0.2, 1.0, 'float', False),
}


def _suggest(trial):
    hp = {}
    for name, (low, high, kind, log_scale) in SPACE.items():
        fn = trial.suggest_int if kind == 'int' else trial.suggest_float
        hp[name] = fn(name, low, high, log=log_scale)
    return hp


def run(storage_path, study_name, dtrain, dvalid, valid, r, n_trials, sampler_seed, train_seed, threads,
        max_rounds, early_stopping_rounds, hit, cost, on_trial=None):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction='maximize', study_name=study_name,
                                storage=f'sqlite:///{storage_path.as_posix()}', load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=sampler_seed))
    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    baja2 = valid.baja2()

    def objective(trial):
        hp = _suggest(trial)
        start = time.perf_counter()
        booster = lgb.train(lgbm.params(hp, train_seed, threads, r), dtrain, num_boost_round=max_rounds,
                            valid_sets=[dvalid], valid_names=['valid'],
                            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
        seconds = time.perf_counter() - start
        scores = booster.predict(valid.X, num_iteration=booster.best_iteration)
        curve = profit_at_shares(baja2, scores, valid.ids, hit, cost)
        trial.set_user_attr('best_iter', int(booster.best_iteration))
        trial.set_user_attr('seconds', seconds)
        trial.set_user_attr('valid_auc_baja2', auc(baja2, scores))
        trial.set_user_attr('valid_profit_peak', float(curve.max()))
        value = float(booster.best_score['valid']['auc'])
        log.info(f'Intento {trial.number}: AUC {value:.5f}, {booster.best_iteration} árboles, {seconds:,.0f} s, '
                 f'ganancia máxima {curve.max() / 1e6:,.1f} M')
        if on_trial:
            on_trial(trial.number + 1, n_trials)
        return value

    if done < n_trials:
        log.info(f'Optuna: {done} intentos hechos, faltan {n_trials - done}')
        study.optimize(objective, n_trials=n_trials - done)
    return study


def trials_table(study) -> list[dict]:
    rows = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        rows.append({'trial': t.number, 'valid_auc': t.value, **t.params, **t.user_attrs})
    return sorted(rows, key=lambda r: -r['valid_auc'])
