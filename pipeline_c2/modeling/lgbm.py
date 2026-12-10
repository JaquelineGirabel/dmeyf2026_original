"""LightGBM con undersampling por árbol, entrenamiento por semillas y caché de modelos.

Undersampling por árbol (r): cada árbol usa bagging_fraction de los positivos y bagging_fraction x r de los
CONTINUA, sorteados de nuevo en cada árbol (pos_bagging_fraction / neg_bagging_fraction de LightGBM).

Caché: un modelo queda definido por (receta, meses de entrenamiento, hiperparámetros, semilla). Si ya está
guardado en store/modelos/, se lee en vez de entrenarlo de nuevo.
"""
import hashlib
import json
import time

import lightgbm as lgb
import numpy as np

from storage import commit, tmp_path, write_text_atomic


def params(hp: dict, seed: int, threads: int, r: float) -> dict:
    bagging = hp['bagging_fraction']
    return {
        'objective': 'binary', 'metric': 'auc', 'verbosity': -1, 'num_threads': threads,
        'seed': seed, 'deterministic': True, 'force_col_wise': True, 'max_bin': 255,
        'num_leaves': int(hp['num_leaves']), 'learning_rate': hp['learning_rate'],
        'min_data_in_leaf': int(hp['min_data_in_leaf']), 'feature_fraction': hp['feature_fraction'],
        'pos_bagging_fraction': bagging, 'neg_bagging_fraction': bagging * r, 'bagging_freq': 1,
    }


def dataset_params(threads) -> dict:
    return {'max_bin': 255, 'feature_pre_filter': False, 'verbosity': -1, 'num_threads': threads}


def dataset(X, y, names, threads, reference=None) -> lgb.Dataset:
    return lgb.Dataset(X, label=y, feature_name=names, params=dataset_params(threads), reference=reference,
                       free_raw_data=reference is not None).construct()


def seeds(master_seed: int, stream: str, n: int) -> list[int]:
    """n semillas derivadas del número maestro y del nombre de uso ('busqueda', 'produccion', ...)."""
    key = int(hashlib.sha256(stream.encode()).hexdigest()[:8], 16)
    ss = np.random.SeedSequence([master_seed, key])
    return [int(x % (2**31 - 1)) for x in ss.generate_state(n)]


def model_key(recipe: str, months: list[int], hp: dict, num_rounds: int, r: float) -> str:
    spec = json.dumps({'recipe': recipe, 'months': months, 'hp': hp, 'rounds': num_rounds, 'r': r}, sort_keys=True)
    return f'{months[0]}_{months[-1]}_{hashlib.sha256(spec.encode()).hexdigest()[:10]}'


class SeedTimeout(Exception):
    """La semilla en curso llegó a la hora límite: se descarta y se sigue con las ya entrenadas."""


def train_seed(dtrain, hp, seed, threads, r, num_rounds, deadline: float | None = None):
    """deadline (epoch): si se pasa durante el entrenamiento, corta la semilla con SeedTimeout (se mira en cada
    árbol). Sin deadline, el entrenamiento es el de siempre."""
    start = time.perf_counter()
    callbacks = []
    if deadline is not None:
        def stop_at_deadline(env):
            if time.time() > deadline:
                raise SeedTimeout()
        callbacks.append(stop_at_deadline)
    booster = lgb.train(params(hp, seed, threads, r), dtrain, num_boost_round=num_rounds, callbacks=callbacks)
    return booster, time.perf_counter() - start


def save_model(booster, path, meta: dict):
    tmp = tmp_path(path)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(tmp))
    commit(tmp, path)
    write_text_atomic(path.with_suffix('.json'), json.dumps(meta, indent=2))


def load_model(path):
    return lgb.Booster(model_file=str(path))


def importance(boosters, names) -> dict:
    gain = np.mean([b.feature_importance(importance_type='gain') for b in boosters], axis=0)
    return dict(zip(names, gain.tolist()))
