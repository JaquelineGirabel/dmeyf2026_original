"""Ganancia y AUC. Ambas usan solo el orden de los clientes, así que el score inflado por el undersampling
no las afecta. Los empates se rompen por número de cliente, así el resultado no depende del azar."""
import numpy as np
from scipy.stats import rankdata

# Porcentajes de clientes donde se guarda cada curva de ganancia: 0,1 %, 0,2 %, ..., 20 %.
SHARE_GRID = np.round(np.arange(1, 201) / 1000, 4)


def auc(y, scores) -> float:
    y = np.asarray(y)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = rankdata(scores)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def order(scores, ids) -> np.ndarray:
    """De mayor a menor score; a igual score, menor número de cliente primero."""
    return np.lexsort((np.asarray(ids), -np.asarray(scores)))


def profit_curve(baja2, scores, ids, hit, cost) -> np.ndarray:
    o = order(scores, ids)
    return np.cumsum(np.where(np.asarray(baja2)[o] == 1, hit, -cost))


def n_for_share(share: float, n: int) -> int:
    return max(int(round(share * n)), 1)


def profit_at_shares(baja2, scores, ids, hit, cost, grid=SHARE_GRID) -> np.ndarray:
    curve = profit_curve(baja2, scores, ids, hit, cost)
    return curve[[n_for_share(s, len(curve)) - 1 for s in grid]]


def send_flags(scores, ids, share: float) -> np.ndarray:
    """enviar = 1 para el porcentaje `share` de clientes con score más alto."""
    o = order(scores, ids)
    flags = np.zeros(len(o), dtype=np.int8)
    flags[o[:n_for_share(share, len(o))]] = 1
    return flags
