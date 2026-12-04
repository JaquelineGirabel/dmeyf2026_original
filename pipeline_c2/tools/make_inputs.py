"""Arma los archivos mensuales de prueba, como los que va a entregar la cátedra.

    python tools/make_inputs.py [--fuente <archivo>]      (por defecto data/competencia_02_crudo.csv.gz)
        -> tools/entradas_simuladas/202001.csv … 202006.csv

Cada archivo: <yyyymm>.csv, separador coma, con encabezado, sin clase, mismas columnas y valores que el
archivo crudo. Quedan en tools/entradas_simuladas/ y NO en input/: copiar a input/ es lo que dispara el
procesamiento, y eso se hace a mano, de a un mes, como en la clase.

Simulacros (para probar que los chequeos los detectan):
    --romper mcomisiones --mes 202003    la variable queda en 0 para todos los clientes de ese mes
    --agregar-mes 202002 --mes 202003    el archivo de 202003 trae también las filas de 202002
Los simulacros se escriben en tools/entradas_simuladas/simulacros/ con un nombre que dice qué tienen.

Los meses 202007 en adelante no se generan salvo con --permitir-meses-de-clase: son los meses que se
procesan en la clase, y no los usamos para nada antes.
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
OUT = HERE / 'entradas_simuladas'
LAST_FREE_MONTH = 202006


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fuente', default=str(Path(__file__).resolve().parents[1] / 'data' / 'competencia_02_crudo.csv.gz'),
                   help='archivo crudo de la competencia (por defecto data/competencia_02_crudo.csv.gz)')
    p.add_argument('--meses', nargs='+', type=int,
                   default=[202001, 202002, 202003, 202004, 202005, 202006])
    p.add_argument('--romper', help='simulacro: variable que queda en 0 en --mes')
    p.add_argument('--agregar-mes', type=int, help='simulacro: mes extra que se agrega dentro del archivo de --mes')
    p.add_argument('--mes', type=int, help='mes del simulacro')
    p.add_argument('--permitir-meses-de-clase', action='store_true')
    a = p.parse_args(argv)

    months = [a.mes] if (a.romper or a.agregar_mes) else a.meses
    if None in months:
        p.error('los simulacros necesitan --mes')
    if any(m > LAST_FREE_MONTH for m in months + ([a.agregar_mes] if a.agregar_mes else [])) \
            and not a.permitir_meses_de_clase:
        p.error(f'meses posteriores a {LAST_FREE_MONTH} son los de la clase: usar --permitir-meses-de-clase')

    src = Path(a.fuente).expanduser().resolve().as_posix()
    con = duckdb.connect()
    con.execute('SET enable_progress_bar=false')
    wanted = sorted(set(months) | ({a.agregar_mes} if a.agregar_mes else set()))
    t0 = time.perf_counter()
    # all_varchar: los valores se copian tal cual vienen en el crudo, sin que DuckDB les cambie el formato.
    con.execute(f"CREATE TABLE crudo AS SELECT * FROM read_csv('{src}', header=true, all_varchar=true) "
                f"WHERE CAST(foto_mes AS INTEGER) IN ({', '.join(map(str, wanted))})")
    cols = [c[0] for c in con.execute('DESCRIBE crudo').fetchall()]
    if 'clase_ternaria' in cols:
        cols.remove('clase_ternaria')
    print(f'Lectura del crudo: {time.perf_counter() - t0:,.1f} s')

    for m in months:
        select = ', '.join(f'"{c}"' for c in cols)
        where = f"CAST(foto_mes AS INTEGER) = {m}"
        name = f'{m}.csv'
        folder = OUT
        if a.romper:
            if a.romper not in cols:
                sys.exit(f'La variable {a.romper} no existe en el archivo')
            select = ', '.join(f"'0' AS \"{c}\"" if c == a.romper else f'"{c}"' for c in cols)
            folder, name = OUT / 'simulacros', f'{m}__rota_{a.romper}.csv'
        if a.agregar_mes:
            where = f"CAST(foto_mes AS INTEGER) IN ({m}, {a.agregar_mes})"
            folder, name = OUT / 'simulacros', f'{m}__con_filas_de_{a.agregar_mes}.csv'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        con.execute(f"COPY (SELECT {select} FROM crudo WHERE {where} ORDER BY CAST(numero_de_cliente AS BIGINT)) "
                    f"TO '{path.as_posix()}' (HEADER, DELIMITER ',')")
        if a.agregar_mes or a.romper:
            # el simulacro se copia a input/ con el nombre <yyyymm>.csv
            print(f'Simulacro: {path}  (copiar a input/{m}.csv)')
        else:
            n = con.execute(f'SELECT count(*) FROM crudo WHERE {where}').fetchone()[0]
            print(f'{path}  {n:,} filas, {len(cols)} columnas')
    con.close()


if __name__ == '__main__':
    main()
