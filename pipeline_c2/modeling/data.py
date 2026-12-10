"""Carga de meses de variables a una matriz para LightGBM, de a un mes por vez.

La matriz se reserva una sola vez (float32, por columnas, lo que LightGBM lee sin copiar) y se llena mes a
mes: nunca hay en memoria más que la matriz + un mes. 10 meses (~1,4 M filas x 760 variables) son ~4,3 GB.
"""
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

import lightgbm as lgb

from config import StopRun
from features import final_path

KEYS = ('numero_de_cliente', 'foto_mes')


@dataclass
class MonthsData:
    X: np.ndarray
    ids: np.ndarray
    months: np.ndarray
    clase: np.ndarray           # clase_ternaria (None si todavía no se sabe)
    names: list

    def target(self, positive_classes) -> np.ndarray:
        return np.isin(self.clase, list(positive_classes)).astype(np.int8)

    def baja2(self) -> np.ndarray:
        return (self.clase == 'BAJA+2').astype(np.int8)


def feature_names(store, recipe: str, month: int) -> list[str]:
    return [n for n in pq.read_schema(final_path(store, recipe, month)).names if n not in KEYS]


def load_months(store, recipe: str, months: list[int], need_labels: bool = True, exclude=()) -> MonthsData:
    """exclude: columnas que no se cargan (S6 deja afuera las variables rotas del mes a predecir)."""
    paths = [final_path(store, recipe, m) for m in months]
    for m, p in zip(months, paths):
        if not p.exists():
            raise StopRun(f'Faltan las variables del mes {m} ({p.name})')
    all_names = feature_names(store, recipe, months[0])
    exclude = set(exclude)
    names = [n for n in all_names if n not in exclude]
    sizes = [pq.ParquetFile(p).metadata.num_rows for p in paths]
    n = sum(sizes)
    X = np.empty((n, len(names)), dtype=np.float32, order='F')
    ids = np.empty(n, dtype=np.int64)
    month_col = np.empty(n, dtype=np.int32)
    clase = np.empty(n, dtype=object)
    labels = pq.read_table(store.labels_path, filters=[('foto_mes', 'in', months)])
    lab_month = labels.column('foto_mes').to_numpy()
    lab_ids = labels.column('numero_de_cliente').to_numpy()
    lab_clase = labels.column('clase_ternaria').to_numpy(zero_copy_only=False)

    start = 0
    for m, p, size in zip(months, paths, sizes):
        table = pq.read_table(p)
        if table.schema.names[2:] != all_names:
            raise StopRun(f'Las variables del mes {m} no coinciden con las de {months[0]}')
        end = start + size
        for j, name in enumerate(names):
            X[start:end, j] = table.column(name).to_numpy(zero_copy_only=False)
        ids[start:end] = table.column('numero_de_cliente').to_numpy()
        month_col[start:end] = m
        sel = lab_month == m
        if not np.array_equal(lab_ids[sel], ids[start:end]):
            raise StopRun(f'Las clases del mes {m} no están alineadas con sus variables')
        clase[start:end] = lab_clase[sel]
        del table
        start = end
    if need_labels:
        unknown = [m for m in months if any(c is None for c in clase[month_col == m])]
        if unknown:
            raise StopRun(f'Los meses {unknown} todavía no tienen clase completa: no sirven para entrenar')
    return MonthsData(X=X, ids=ids, months=month_col, clase=clase, names=names)


class _MonthRows(lgb.Sequence):
    """Las filas de un mes para LightGBM, leídas del parquet recién cuando LightGBM las pide. Solo un mes queda en
    memoria a la vez (_current): armar el Dataset nunca junta la matriz de todos los meses."""
    batch_size = 8192
    _current: dict = {}

    def __init__(self, path, names: list, n_rows: int):
        self.path, self.names, self.n_rows = path, names, n_rows

    def _matrix(self) -> np.ndarray:
        c = _MonthRows._current
        if c.get('path') != self.path:
            c.clear()
            table = pq.read_table(self.path, columns=self.names)
            X = np.empty((self.n_rows, len(self.names)), dtype=np.float32, order='F')
            for j, name in enumerate(self.names):
                X[:, j] = table.column(name).to_numpy(zero_copy_only=False)   # el mismo float32 que load_months
            del table
            c['path'], c['X'] = self.path, X
        return c['X']

    def __getitem__(self, idx):
        return np.ascontiguousarray(self._matrix()[idx], dtype=np.float64)

    def rows(self, idx) -> np.ndarray:
        """Filas idx en float32, por columnas (para la muestra de _MonthsDataset)."""
        return np.asfortranarray(self._matrix()[idx])

    def __len__(self):
        return self.n_rows


class _MonthsDataset(lgb.Dataset):
    """lgb.Dataset que toma la muestra para los cortes de las variables de a un mes y en bloque.

    LightGBM, con datos por partes (Sequence), arma la muestra fila por fila en Python y la copia dos veces: con
    1,4 M filas x 924 variables el proceso llega a ~9 GB. Acá se toman las MISMAS filas (los índices los elige
    LightGBM), en el mismo orden y con los mismos valores, guardadas en float32 (el tipo de origen: pasar a float64
    es exacto). Reemplaza el método privado Dataset.__sample de LightGBM 4.x; si una versión futura lo renombra,
    este reemplazo no se usa y LightGBM toma la muestra a su manera (mismo resultado, más memoria)."""

    def _Dataset__sample(self, *args, seqs=None, total_nrow=None):
        if args:
            seqs, total_nrow = args
        indices = self._create_sample_indices(total_nrow=total_nrow)
        blocks, offset = [], 0
        for seq in seqs:
            n = len(seq)
            sel = indices[(indices >= offset) & (indices < offset + n)] - offset
            if len(sel):
                blocks.append(seq.rows(sel))
            offset += n
        n_rows = sum(len(b) for b in blocks)
        rows = np.arange(n_rows, dtype=np.int32)
        filtered, filtered_idx = [], []
        col = np.empty(n_rows, dtype=np.float64)
        for j in range(blocks[0].shape[1]):
            start = 0
            for b in blocks:
                col[start:start + len(b)] = b[:, j]
                start += len(b)
            keep = (np.abs(col) > lgb.basic.ZERO_THRESHOLD) | np.isnan(col)
            filtered.append(col[keep])
            filtered_idx.append(rows[keep])
        return filtered, filtered_idx


def train_dataset(store, recipe: str, months: list[int], exclude, positive_classes, ds_params: dict):
    """Dataset de LightGBM para entrenar con `months`, armado de a un mes (pico de memoria: el Dataset + un mes, en
    vez de la matriz completa + el Dataset). El modelo que sale es idéntico al de load_months + lgb.Dataset
    (verificado el 2026-12-10 con la Completa, 201907–202004: el mismo texto de modelo).
    Devuelve (Dataset, nombres de las columnas, filas)."""
    paths = [final_path(store, recipe, m) for m in months]
    for m, p in zip(months, paths):
        if not p.exists():
            raise StopRun(f'Faltan las variables del mes {m} ({p.name})')
    all_names = feature_names(store, recipe, months[0])
    exclude = set(exclude)
    names = [n for n in all_names if n not in exclude]
    labels = pq.read_table(store.labels_path, filters=[('foto_mes', 'in', months)])
    lab_month = labels.column('foto_mes').to_numpy()
    lab_ids = labels.column('numero_de_cliente').to_numpy()
    lab_clase = labels.column('clase_ternaria').to_numpy(zero_copy_only=False)
    parts, ys = [], []
    for m, p in zip(months, paths):
        f = pq.ParquetFile(p)
        if f.schema_arrow.names[2:] != all_names:
            raise StopRun(f'Las variables del mes {m} no coinciden con las de {months[0]}')
        ids = f.read(columns=['numero_de_cliente']).column(0).to_numpy()
        sel = lab_month == m
        if not np.array_equal(lab_ids[sel], ids):
            raise StopRun(f'Las clases del mes {m} no están alineadas con sus variables')
        clase = lab_clase[sel]
        if any(c is None for c in clase):
            raise StopRun(f'El mes {m} todavía no tiene clase completa: no sirve para entrenar')
        ys.append(np.isin(clase, list(positive_classes)).astype(np.int8))
        parts.append(_MonthRows(p, names, len(ids)))
    y = np.concatenate(ys)
    try:
        dtrain = _MonthsDataset(parts, label=y, feature_name=names, params=ds_params).construct()
    finally:
        _MonthRows._current.clear()
    return dtrain, names, len(y)
