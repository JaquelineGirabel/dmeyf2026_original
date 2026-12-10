"""Punto de entrada único del pipeline.

    python main.py setup [--historia <archivo>]                       carga 201901–201912 (una sola vez; por defecto
                                                                      data/competencia_02_crudo.csv.gz)
    python main.py train                                              define las estrategias con 2019 (una vez)
    python main.py run [input/<yyyymm>.csv] [--force]                 procesa los meses nuevos de input/
    python main.py deshacer <yyyymm> [--confirmar] [--borrar-input]   saca de la historia ese mes y los posteriores
    python main.py dashboard                                          abre el reporte
    python main.py dag [flujo]                                        muestra los pasos de un flujo

main.py solo traduce el comando a un flujo del orquestador: arma la configuración, el almacenamiento y la base,
abre el dashboard y le pasa el control a orchestrator.run_flow. `run` sin archivo procesa, en orden de mes,
todos los archivos de input/ que todavía no se procesaron (cada uno en su propia corrida); los que no se llaman
<yyyymm>.csv se ignoran con un aviso.
"""
import argparse
import sys
from pathlib import Path

import orchestrator
from config import Context, add_months, load_settings, log, setup_logging
from dashboard.launcher import ensure_running
from ingestion import month_from_name, new_files
from storage import Database, Store


def build_parser():
    p = argparse.ArgumentParser(description='Pipeline de churn (competencia 2). Ver README.md.')
    p.add_argument('--config', help='archivo JSON que pisa campos de config/settings.py')
    sub = p.add_subparsers(dest='command', required=True)

    s = sub.add_parser('setup', help='carga la historia 201901–201912, calcula clases y perfila variables')
    s.add_argument('--historia', help='archivo crudo de la competencia (.csv o .csv.gz); por defecto '
                                      'data/competencia_02_crudo.csv.gz')

    t = sub.add_parser('train', help='define las estrategias con la historia 2019 (horas; se puede cortar y seguir)')
    t.add_argument('--sin-dashboard', action='store_true')

    r = sub.add_parser('run', help='procesa los meses nuevos de input/')
    r.add_argument('archivo', nargs='?', help='input/<yyyymm>.csv; si falta, todos los archivos nuevos de input/')
    r.add_argument('--force', action='store_true', help='reprocesar un archivo o mes ya procesado')
    r.add_argument('--sin-dashboard', action='store_true', help='no abrir el navegador')

    u = sub.add_parser('deshacer', help='saca de la historia un mes y los posteriores, para volver a procesarlos')
    u.add_argument('mes', type=int, help='primer mes a sacar (yyyymm); también se sacan los posteriores')
    u.add_argument('--confirmar', action='store_true', help='sin esto solo muestra qué se borraría')
    u.add_argument('--borrar-input', action='store_true', help='borra también input/<mes>.csv de esos meses')

    sub.add_parser('dashboard', help='abre el reporte en el navegador')

    d = sub.add_parser('dag', help='muestra los pasos de un flujo')
    d.add_argument('flujo', nargs='?', choices=orchestrator.FLOW_NAMES, default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    store = Store(settings.store_path)
    setup_logging(store.log_dir)
    db = Database(store.db_path)
    ctx = lambda **kw: Context(settings=settings, store=store, db=db, **kw)

    if args.command == 'dag':
        for flow in [args.flujo] if args.flujo else orchestrator.FLOW_NAMES:
            print(orchestrator.describe(flow, ctx()))
        return 0
    if args.command == 'dashboard':
        print(ensure_running(settings, store))
        return 0

    log.info(f'Máquina: {settings.n_threads} hilos, memoria de DuckDB limitada a {settings.duckdb_memory_limit}'
             + (' — PRUEBA RÁPIDA' if settings.quick_test else ''))
    if args.command == 'setup':
        history = Path(args.historia).expanduser() if args.historia else settings.path(settings.history_file)
        if not history.exists():
            print(f'No está el archivo crudo de la competencia: {history}. Copiarlo a data/ (ver README).')
            return 1
        return 0 if orchestrator.run_flow('setup', ctx(args={'history_file': str(history)})) == 'ok' else 1
    if args.command == 'train':
        if not args.sin_dashboard:
            ensure_running(settings, store)
        return 0 if orchestrator.run_flow('train', ctx()) == 'ok' else 1

    if args.command == 'deshacer':
        return undo(args, settings, store, db, ctx)

    # run
    if args.archivo:
        files = [Path(args.archivo).resolve()]
    else:
        files = new_files(settings.input_path, db)
        for p in [p for p in files if month_from_name(p) is None]:
            log.warning(f'{p.name}: el nombre no tiene un mes reconocible; se ignora')
            print(f'Se ignora {p.name}: el nombre no tiene un mes reconocible (ver README)')
        files = [p for p in files if month_from_name(p) is not None]
        if not files:
            print(f'No hay archivos nuevos en {settings.input_path}')
            return 0
    if not args.sin_dashboard:
        ensure_running(settings, store)
    for path in files:
        month = month_from_name(path)
        status = orchestrator.run_flow('run', ctx(month=month, args={'input_file': str(path), 'force': args.force}))
        if status != 'ok':
            log.error(f'{path.name}: corrida {status}; no se procesan los archivos siguientes')
            return 1
    return 0


def undo(args, settings, store, db, ctx) -> int:
    m = args.mes
    months = [x for x in store.months() if x >= m]
    if m <= settings.history_last_month:
        print(f'{m} es de la historia 2019 (setup): no se deshace.')
        return 1
    if m not in months:
        print(f'El mes {m} no está en la historia: no hay nada que deshacer.')
        return 1
    busy = db.query("SELECT run_id, flow FROM runs WHERE status = 'en_curso'")
    if busy:
        print('Hay corridas en curso (' + ', '.join(f'#{r} {f}' for r, f in busy) + '): esperar a que terminen.')
        return 1
    print(f'Se sacan de la historia los meses {", ".join(map(str, months))}: su parquet, variables, predicciones, '
          f'mediciones reales desde {add_months(m, -2)}, modelos entrenados con esos meses, output/churn_<mes>.csv y '
          f'el registro de sus corridas (pasos y alertas). '
          + ('También se borran sus archivos de input/.' if args.borrar_input else
             'Los archivos de input/ no se tocan y vuelven a quedar sin procesar (--borrar-input los borra).'))
    if not args.confirmar:
        print(f'Para hacerlo: python main.py deshacer {m} --confirmar' + (' --borrar-input' if args.borrar_input else ''))
        return 0
    return 0 if orchestrator.run_flow('deshacer', ctx(month=m, args={'delete_input': args.borrar_input})) == 'ok' else 1


if __name__ == '__main__':
    sys.exit(main())
