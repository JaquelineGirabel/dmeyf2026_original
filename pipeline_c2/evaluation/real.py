"""Pasos de evaluación del flujo mensual.

  medir_meses_con_clase   ganancia y AUC reales de cada predicción guardada cuyo mes ya tiene clase completa
                          (normalmente M-2; en la primera corrida de 2020, el backtest de 201911)
  cerrar_mes              registra el archivo como procesado y controla el límite de 15 minutos
                          (medido hasta que se escribió la salida)

AUC: con BAJA+2 como positivo (lo que cuenta la ganancia).
Ganancia real: la de los clientes con enviar = 1. También se guarda la curva entera (0,1 % a 20 % de clientes)
y su máximo, para ver si el porcentaje fijado se quedó corto o largo.
"""
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from config import Outcome, log
from storage import now

from .metrics import SHARE_GRID, auc, profit_at_shares, profit_curve


def complete_months(store) -> list[int]:
    t = pq.read_table(store.labels_path, columns=['foto_mes', 'clase_ternaria']).to_pandas()
    unknown = t.groupby('foto_mes')['clase_ternaria'].apply(lambda c: c.isna().any())
    return sorted(int(m) for m, u in unknown.items() if not u)


def measure(ctx) -> Outcome:
    store, db, s = ctx.store, ctx.db, ctx.settings
    complete = set(complete_months(store))
    # solo las estrategias que corren: las predicciones de las descartadas quedaron archivadas en store/descartadas/
    pending = [(st, m, bt) for st, m, bt in db.query('SELECT strategy, month, backtest FROM predictions ORDER BY month')
               if st in s.strategies and m in complete
               and not db.query('SELECT 1 FROM real_metrics WHERE strategy=? AND month=?', (st, m))]
    if not pending:
        return Outcome('No hay predicciones nuevas con clase completa para medir.')
    labels = pq.read_table(store.labels_path, filters=[('foto_mes', 'in', sorted({m for _, m, _ in pending}))])
    lab = labels.to_pandas()
    msgs = []
    for strategy, m, backtest in pending:
        sc = pq.read_table(store.scores_path(strategy, m)).to_pandas()
        lm = lab[lab.foto_mes == m]
        if not np.array_equal(lm.numero_de_cliente.to_numpy(), sc.numero_de_cliente.to_numpy()):
            lm = lm.set_index('numero_de_cliente').loc[sc.numero_de_cliente].reset_index()
        baja2 = (lm.clase_ternaria.to_numpy() == 'BAJA+2').astype(np.int8)
        ids, scores, sent = sc.numero_de_cliente.to_numpy(), sc.score.to_numpy(), sc.enviar.to_numpy()
        curve = profit_curve(baja2, scores, ids, s.profit_hit, s.profit_cost)
        n_sent = int(sent.sum())
        grid = profit_at_shares(baja2, scores, ids, s.profit_hit, s.profit_cost)
        k = int(np.argmax(grid))
        row = {'strategy': strategy, 'month': m, 'backtest': backtest, 'auc': auc(baja2, scores),
               'profit': float(curve[n_sent - 1]), 'n_sent': n_sent, 'baja2_sent': int(baja2[sent == 1].sum()),
               'baja2_total': int(baja2.sum()), 'profit_peak': float(grid[k]), 'share_peak': float(SHARE_GRID[k]),
               'measured_in_run': ctx.run_id, 'created_at': now()}
        db.replace_rows('real_metrics', {'strategy': strategy, 'month': m}, [row])
        db.replace_rows('profit_curves', {'strategy': strategy, 'month': m},
                        [{'strategy': strategy, 'month': m, 'share': float(x), 'profit': float(p)}
                         for x, p in zip(SHARE_GRID, grid)])
        msgs.append(f'{strategy} {m}: {row["profit"] / 1e6:,.1f} M, AUC {row["auc"]:.4f}')
        log.info(f'Ganancia real {strategy} {m}: {row["profit"] / 1e6:,.1f} M ({row["baja2_sent"]} BAJA+2 de '
                 f'{n_sent:,} contactos); máximo posible {row["profit_peak"] / 1e6:,.1f} M al {row["share_peak"]:.1%}')
    return Outcome('Medido: ' + '; '.join(msgs) + '.')


def close_month(ctx) -> Outcome:
    """El límite de 15 min se mide hasta que se escribió la salida (las demás estrategias corren después)."""
    s, m = ctx.settings, ctx.month
    total = time.time() - ctx.state['started']
    delivered = ctx.state.get('delivered_seconds', total)
    limit = s.time_limit_minutes * 60
    ctx.db.register_file(ctx.state['sha256'], Path(ctx.args['input_file']).name, m, ctx.run_id)
    if delivered > limit:
        ctx.alert('grave', 'tiempo', f'La salida se entregó a los {delivered / 60:,.1f} min: supera el límite de '
                  f'{s.time_limit_minutes:g} min')
    return Outcome(f'Mes {m}: salida entregada a los {delivered / 60:,.1f} min (límite {s.time_limit_minutes:g} min); '
                   f'corrida completa, con las demás estrategias, {total / 60:,.1f} min.')
