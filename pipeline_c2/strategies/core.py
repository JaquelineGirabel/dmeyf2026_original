"""Lo que toda estrategia tiene que definir, y la maquinaria que comparten.

Una estrategia es la receta completa: qué variables usa (receta de features), con qué meses entrena cada mes,
qué hiperparámetros y undersampling, cuántas semillas promedia y a qué porcentaje de clientes contacta.

Cada estrategia define:
  name, title, description        identificación (el dashboard muestra title y description)
  feature_recipe                  receta de variables (features/build.py)
  model_family                    familia de modelos (dos estrategias con la misma familia y los mismos meses
                                  comparten los modelos guardados: no se entrenan dos veces)
  train_months(month)             meses con los que se entrena el modelo que predice `month`
  backtest_months()               meses 2019 que se predicen durante `train` para tener ganancia real desde el
                                  primer mes de 2020
  offline_steps()                 pasos del flujo train que la definen con datos 2019

Y hereda:
  excluded_columns(month)         columnas que el modelo que predice `month` deja afuera (por defecto ninguna;
                                  S6: las variables rotas del mes)
  models_for(months, deadline)    entrena (o lee de store/modelos/) las N semillas
  score(boosters, month)          promedio de las semillas sobre el mes
  catalog()                       el params.json de la estrategia (lo escribe la búsqueda offline)
"""
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from config import StopRun, log
from modeling import lgbm, load_months
from modeling.data import feature_names, train_dataset

HERE = Path(__file__).resolve().parent


@dataclass
class ModelSet:
    boosters: list
    months: list
    names: list
    train_rows: int = 0
    train_seconds: float = 0.0
    trained_now: int = 0
    stopped_by_time: bool = False
    seed_seconds: list = field(default_factory=list)


class Strategy:
    name = ''
    title = ''
    description = ''
    label = ''           # nombre para el usuario (dashboard y mensajes); vacío: el nombre interno
    bullets = ()         # descripción en viñetas para el dashboard
    short = ''           # nombre corto en los registros; vacío: label o nombre interno
    offline_dir = 'offline'   # dónde guarda su búsqueda y su rolling, dentro de store/ (descartadas: descartadas/offline)
    feature_recipe = 'fe_v1'
    model_family = ''
    r = 1.0
    positive_classes = ('BAJA+1', 'BAJA+2')
    # Semillas en producción (cada mes):
    #   - la elegida (settings.champion) entrena dentro de los 15 min todas las semillas que le entren, hasta
    #     max_seeds; con el modelo rápido de S1/S3 (≈ 2 min por semilla) entran más de 3 en una máquina de 8 núcleos.
    #   - las demás que reentrenan corren después de escribir la salida (fuera del reloj) con n_seeds semillas.
    #   - una que no reentrena (S2) predice con las n_seeds que entrenó offline.
    n_seeds = 3          # mínimo: ninguna estrategia que reentrena promedia menos (salvo que el tiempo no alcance)
    retrains = True      # False: entrena una sola vez offline (S2) y en producción solo predice
    max_seeds = 20       # tope de la elegida, que entrena semillas hasta llenar el tiempo

    def __init__(self, ctx):
        self.ctx = ctx
        if ctx.settings.quick_test:
            self.n_seeds = 2
            self.max_seeds = 3

    def seeds_for_run(self, elegida: bool) -> int:
        """Cuántas semillas pedir este mes: la elegida llena el tiempo (hasta max_seeds); las demás, n_seeds."""
        if self.retrains and elegida:
            return self.max_seeds
        return self.n_seeds

    # ---- a definir por cada estrategia ----
    def train_months(self, month: int) -> list[int]:
        raise NotImplementedError

    def load_train(self, months: list[int], exclude=()):
        """Datos de entrenamiento del modelo que usa `months` (meses con clase completa), sin las columnas
        `exclude`. Todas las estrategias entrenan con estos datos en la definición offline y en producción."""
        return load_months(self.ctx.store, self.feature_recipe, months, exclude=exclude)

    def excluded_columns(self, month: int) -> list[str]:
        """Columnas que deja afuera el modelo que predice `month` (en el entrenamiento y en la predicción)."""
        return []

    def backtest_months(self) -> list[int]:
        return []

    def offline_steps(self) -> list:
        return []

    @property
    def step_prefix(self) -> str:
        """Prefijo de sus pasos offline (base_..., completa_..., s4_...)."""
        return (self.short or self.name).split('_')[0].lower()

    def offline_folder(self) -> Path:
        return self.ctx.store.root / self.offline_dir / self.name

    # ---- catálogo (params.json, versionado en el repositorio, junto a su recipe.py) ----
    @property
    def catalog_path(self) -> Path:
        if self.ctx.settings.quick_test:
            return self.ctx.store.root / 'catalogo_prueba' / f'{self.name}.json'
        return Path(sys.modules[type(self).__module__].__file__).parent / 'params.json'

    def catalog(self) -> dict:
        path = self.catalog_path
        if not path.exists():
            raise StopRun(f'La estrategia {self.name} no está definida todavía: correr `main.py train`.')
        return json.loads(path.read_text())

    def write_catalog(self, data: dict):
        current = json.loads(self.catalog_path.read_text()) if self.catalog_path.exists() else {}
        current.update(data)
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        self.catalog_path.write_text(json.dumps(current, indent=2, ensure_ascii=False))

    def hyperparameters(self) -> tuple[dict, int, float]:
        """(hiperparámetros, número de árboles, porcentaje de clientes a contactar)."""
        c = self.catalog()
        return c['hyperparameters'], c['num_rounds'], c['share']

    # ---- modelos ----
    def models_for(self, months: list[int], deadline: float | None = None, n_seeds: int | None = None,
                   allow_train: bool = True, predict_month: int | None = None) -> ModelSet:
        """Las n_seeds semillas de esta configuración y meses: las guardadas se leen, las que faltan se entrenan
        (mientras entren antes de deadline). Con allow_train=False solo se usan las guardadas.
        predict_month: el mes que van a predecir; define las columnas que quedan afuera (excluded_columns)."""
        s, store = self.ctx.settings, self.ctx.store
        hp, rounds, _ = self.hyperparameters()
        n_seeds = n_seeds or self.n_seeds
        exclude = sorted(self.excluded_columns(predict_month)) if predict_month is not None else []
        key = lgbm.model_key(self.model_family, months, hp, rounds, self.r)
        if exclude:
            # otro modelo: sin esas columnas (el nombre lo distingue de los entrenados con todas)
            key += '_sin_' + hashlib.sha256(json.dumps(exclude).encode()).hexdigest()[:8]
        folder = store.models_dir(self.model_family) / key
        seeds = lgbm.seeds(s.master_seed, 'produccion', n_seeds)
        paths = [folder / f'semilla_{i + 1}_{seed}.txt' for i, seed in enumerate(seeds)]
        boosters = [lgbm.load_model(p) if p.exists() else None for p in paths]
        missing = [i for i, b in enumerate(boosters) if b is None]
        ms = ModelSet(boosters=[], months=months, names=[])
        if missing and not allow_train:
            log.warning(f'{self.name}: faltan {len(missing)} de {n_seeds} semillas guardadas; se usan las que hay')
        elif missing:
            t0 = time.perf_counter()
            # de a un mes: la matriz completa nunca está en memoria (modeling/data.py, train_dataset)
            dtrain, ms.names, ms.train_rows = train_dataset(store, self.feature_recipe, months, exclude,
                                                            self.positive_classes, lgbm.dataset_params(s.n_threads))
            load_seconds = time.perf_counter() - t0
            log.info(f'{self.name}: datos de entrenamiento {months[0]}–{months[-1]} ({ms.train_rows:,} filas) '
                     f'en {load_seconds:,.0f} s')
            of = '' if deadline is not None else f' de {n_seeds}'
            self.ctx.progress(f'Entrenando la semilla {missing[0] + 1}{of}')
            estimate = self.seed_seconds_estimate()
            for i in missing:
                if deadline is not None and estimate and time.time() + 1.15 * estimate > deadline:
                    ms.stopped_by_time = True
                    log.warning(f'{self.name}: sin tiempo para la semilla {i + 1}; se sigue con las ya entrenadas')
                    self.ctx.progress(f'{sum(b is not None for b in boosters)} semillas entrenadas; prediciendo')
                    break
                try:
                    booster, seconds = lgbm.train_seed(dtrain, hp, seeds[i], s.n_threads, self.r, rounds,
                                                       deadline=deadline)
                except lgbm.SeedTimeout:
                    # la semilla no terminó antes de la hora límite: se descarta y se predice con las ya entrenadas
                    ms.stopped_by_time = True
                    log.warning(f'{self.name}: la semilla {i + 1} no terminó a tiempo; se descarta y se sigue con '
                                'las ya entrenadas')
                    self.ctx.progress(f'{sum(b is not None for b in boosters)} semillas entrenadas; prediciendo')
                    break
                lgbm.save_model(booster, paths[i], {'months': months, 'seed': seeds[i], 'seconds': seconds,
                                                    'rows': ms.train_rows, 'threads': s.n_threads,
                                                    'hp_key': self.hp_key(), 'excluded': exclude})
                boosters[i] = booster
                ms.seed_seconds.append(seconds)
                ms.trained_now += 1
                estimate = float(np.mean(ms.seed_seconds))
                log.info(f'{self.name}: semilla {i + 1}/{n_seeds} en {seconds:,.0f} s')
                ready = sum(b is not None for b in boosters)
                more = '' if ready >= n_seeds else f'; entrenando la semilla {ready + 1}{of}'
                self.ctx.progress(f'{ready} semillas entrenadas{more}')
            ms.train_seconds = time.perf_counter() - t0
            del dtrain
        ms.boosters = [b for b in boosters if b is not None]
        if ms.boosters and not ms.names:
            ms.names = ms.boosters[0].feature_name()
        return ms

    def hp_key(self) -> str:
        """Identifica la configuración (hiperparámetros, árboles, r): dos estrategias con la misma la comparten."""
        hp, rounds, _ = self.hyperparameters()
        spec = json.dumps({'hp': hp, 'rounds': rounds, 'r': self.r}, sort_keys=True)
        return hashlib.sha256(spec.encode()).hexdigest()[:10]

    def seed_seconds_estimate(self) -> float | None:
        """Segundos por semilla de esta configuración, medidos antes en esta máquina (modelos guardados).
        Si todavía no hay ninguno, el que midió la definición offline (seconds_per_seed_10_months)."""
        folder = self.ctx.store.models_dir(self.model_family)
        key = self.hp_key()
        values = []
        for p in folder.glob('*/*.json'):
            meta = json.loads(p.read_text())
            if meta.get('hp_key') == key and meta.get('seconds'):
                values.append(meta['seconds'])
        if values:
            return float(np.median(values))
        return self.catalog().get('seconds_per_seed_10_months')

    def score(self, ms: ModelSet, month: int):
        """(ids, score promedio de las semillas, segundos). Carga del mes exactamente las columnas de los modelos
        (LightGBM lee por posición, no por nombre)."""
        names = feature_names(self.ctx.store, self.feature_recipe, month)
        missing = set(ms.names) - set(names)
        if missing:
            raise StopRun(f'{self.name}: al mes {month} le faltan {len(missing)} columnas de los modelos')
        data = load_months(self.ctx.store, self.feature_recipe, [month], need_labels=False,
                           exclude=set(names) - set(ms.names))
        if data.names != list(ms.names):
            raise StopRun(f'{self.name}: las columnas del mes {month} no están en el orden de los modelos')
        start = time.perf_counter()
        scores = np.mean([b.predict(data.X) for b in ms.boosters], axis=0)
        return data.ids, scores, time.perf_counter() - start
