"""Carga de meses de variables a una matriz para LightGBM, de a un mes por vez.

La matriz se reserva una sola vez (float32, por columnas, lo que LightGBM lee sin copiar) y se llena mes a
mes: nunca hay en memoria más que la matriz + un mes. 10 meses (~1,4 M filas x 760 variables) son ~4,3 GB.
"""
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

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
