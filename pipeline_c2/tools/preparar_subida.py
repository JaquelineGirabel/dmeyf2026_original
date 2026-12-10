"""Antes de subir el repositorio a GitHub: deja la base completa y controla que se suba lo necesario para no reentrenar.

    python tools/preparar_subida.py              (antes de subir)
    python tools/preparar_subida.py --revisar    (solo mira: no toca la base; sirve con un train corriendo)

1. Si hay una corrida en curso, avisa y termina: no conviene subir un train a medio hacer.
2. Vuelca el diario de pipeline.sqlite (PRAGMA wal_checkpoint(TRUNCATE)). La base escribe primero en
   pipeline.sqlite-wal, que no se sube: sin este paso, lo último que se guardó (por ejemplo la tabla offline de una
   búsqueda recién terminada) no llegaría al repositorio.
3. Calcula, desde el params.json de la Fallback, la carpeta de su modelo y controla que exista y que el .gitignore la
   incluya (si cambian los hiperparámetros de la Base, cambia la carpeta).
4. Controla que cada estrategia de config/settings.py tenga su params.json con el train terminado y, si usa rolling,
   sus predicciones en store/offline/.
5. Lista lo que subiría git (con un índice temporal si la carpeta no es un repositorio): total, por carpeta,
   archivos de más de 50 MB (GitHub avisa) y de más de 100 MB (GitHub los rechaza).
Termina con código 1 si encuentra un problema.
"""
import json
import sqlite3
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import load_settings  # noqa: E402
from modeling import lgbm  # noqa: E402
from strategies import get_strategy  # noqa: E402

MB = 1e6


def main() -> int:
    s = load_settings(None)
    store = s.store_path
    problems = []
    check_only = '--revisar' in sys.argv

    # 1-2. base
    db = store / 'pipeline.sqlite'
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True, timeout=30) if check_only else sqlite3.connect(db, timeout=30)
    busy = con.execute("SELECT run_id, flow FROM runs WHERE status = 'en_curso'").fetchall()
    if busy:
        print('Hay ejecuciones en curso: ' + ', '.join(f'#{r} {f}' for r, f in busy) + '. Esperar a que terminen.')
        if not check_only:
            return 1
        problems.append('Hay ejecuciones en curso: subir cuando terminen.')
    if not check_only:
        con.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    con.close()
    wal = db.with_name(db.name + '-wal')
    print(f'Base: {"no se tocó (--revisar)" if check_only else "diario volcado"} '
          f'(pipeline.sqlite-wal: {wal.stat().st_size if wal.exists() else 0:,} bytes).')

    # 3. modelo de la Fallback
    c2 = json.loads((ROOT / 'strategies' / 'fallback' / 'params.json').read_text())
    from strategies.fallback.recipe import Fallback
    family = Fallback.model_family
    key = lgbm.model_key(family, c2['train_months'], c2['hyperparameters'], c2['num_rounds'], c2['r'])
    folder = store / 'modelos' / family / key
    rule = f'!store/modelos/*/{key}/'
    if not folder.exists() or not list(folder.glob('semilla_*.txt')):
        problems.append(f'No está el modelo de la Fallback en {folder.relative_to(ROOT)}: correr `main.py train`.')
    if rule not in (ROOT / '.gitignore').read_text().splitlines():
        problems.append(f'El .gitignore no incluye el modelo de la Fallback: agregar la línea  {rule}')
    print(f'Fallback: modelo en store/modelos/{family}/{key} ({len(list(folder.glob("semilla_*.txt")))} semillas).')

    # 4. estrategias
    from config import Context
    from storage import Database, Store
    ctx = Context(settings=s, store=Store(store), db=None)
    for name in s.strategies:
        st = get_strategy(name, ctx)
        cat = st.catalog() if st.catalog_path.exists() else {}
        done = 'test' in cat or 'cut' in cat or name == 'fallback'
        rolling = st.offline_folder() / 'rolling'
        n_roll = len(list(rolling.glob('*/t*_s*.npy'))) if rolling.exists() else 0
        needs_roll = 'rolling' in cat or 'choice' in cat
        line = f'  {name}: params.json {"completo" if done else "INCOMPLETO"}'
        if needs_roll or n_roll:
            line += f', rolling {n_roll} predicciones'
        print(line)
        if not done:
            problems.append(f'{name}: el train no terminó (falta el test en params.json).')
        if needs_roll and not n_roll:
            problems.append(f'{name}: faltan las predicciones del rolling en {rolling.relative_to(ROOT)}.')

    # 5. lo que subiría git
    inside = subprocess.run(['git', 'rev-parse', '--is-inside-work-tree'], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip() == 'true'
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ['git', 'ls-files', '-co', '--exclude-standard', '-z']
        if not inside:
            subprocess.run(['git', 'init', '-q', tmp], check=True)
            cmd = ['git', f'--git-dir={tmp}/.git', f'--work-tree={ROOT}', 'ls-files', '-o', '--exclude-standard', '-z']
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True).stdout.decode()
    files = [ROOT / f for f in out.split('\0') if f]
    sizes = {f: f.stat().st_size for f in files if f.exists()}
    by_dir = defaultdict(int)
    for f, n in sizes.items():
        parts = f.relative_to(ROOT).parts
        by_dir['/'.join(parts[:2]) if parts[0] == 'store' and len(parts) > 2 else parts[0]] += n
    total = sum(sizes.values())
    print(f'\nSe subirían {len(sizes):,} archivos, {total / MB:,.0f} MB:')
    for d, n in sorted(by_dir.items(), key=lambda x: -x[1])[:8]:
        print(f'  {n / MB:8.1f} MB  {d}')
    big = sorted(((n, f) for f, n in sizes.items() if n > 50 * MB), reverse=True)
    for n, f in big:
        msg = f'{f.relative_to(ROOT)} pesa {n / MB:,.0f} MB'
        if n > 100 * MB:
            problems.append(msg + ': GitHub rechaza archivos de más de 100 MB.')
        else:
            print(f'  Aviso: {msg} (GitHub avisa desde 50 MB).')
    if total > 2000 * MB:
        problems.append(f'Son {total / MB:,.0f} MB: GitHub no acepta un push de más de 2 GB; subir en partes.')

    if problems:
        print('\nProblemas:\n' + '\n'.join(f'  - {p}' for p in problems))
        return 1
    print('\nListo para subir.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
