"""Pasos de ingesta del flujo mensual (run) y del flujo deshacer.

  leer_archivo        chequeos del archivo: nombre, ya procesado, meses anteriores, formato, un solo mes, repetidos
  agregar_a_historia  escribe el mes (ya chequeado) en store/historia/crudo/<m>.parquet
  borrar_meses        (deshacer) saca de la historia el mes M y los posteriores, con todo lo calculado a partir de ellos
                      y el registro de sus corridas; opcionalmente, también sus archivos de input/

Decisiones (también en el README):
  - El nombre no es <mes>.csv con el mes en uno de los formatos de foto_mes -> se detiene. Si no es 202007.csv
    (2020-07.csv, 07-2020.csv, 2020_07.csv...), se toma el mes y se avisa.
  - Hay más de un archivo en input/ para el mismo mes (202007.csv y 2020-07.csv) -> se detiene.
  - El archivo ya se procesó                          -> se detiene (salvo --force).
  - Ya hay meses posteriores en la historia           -> se detiene (no se reescribe el pasado; ver `deshacer`).
  - El mes ya está en la historia desde otro archivo  -> se detiene (salvo --force: se reemplaza).
  - Faltan M-1 o M-2 en la historia                   -> se detiene: sin ellos no hay lags ni clases.
  - El encabezado tiene una sola columna              -> se detiene: el separador no es coma (se dice cuál parece).
  - La primera fila son datos y no nombres            -> se detiene: el archivo no tiene encabezado.
  - Nombres de columna con otras mayúsculas o espacios -> se toman como la columna de 2019 y se avisa.
  - Una columna aparece dos veces en el encabezado    -> se usa la primera y se avisa.
  - Filas con más o menos campos que el encabezado (comas decimales sin comillas, filas cortadas)
      hasta el 1 % de las filas  -> van a store/cuarentena/<m>_lineas.csv, alerta grave, y el mes sigue.
      más del 1 %                -> se detiene: el archivo está mal formado.
  - foto_mes en otro formato estándar (2020-07, 07/2020, 072020, 2020-07-01, 20200701) -> se convierte y se avisa.
    Lo que no tiene ninguno de esos formatos se trata como fila de otro mes.
  - foto_mes trae otros meses además de M             -> se quedan las filas de M y se avisa.
  - foto_mes no trae M                                -> se detiene (con los valores que trae y los formatos aceptados).
  - Número de cliente inválido (vacío, texto, con decimales, no positivo) -> la fila va a
    store/cuarentena/<m>.csv con su motivo, alerta grave, y el mes sigue. Si no queda ninguna fila, se detiene.
  - Número de cliente en notación científica (4.8e+07) -> se convierte a entero y se avisa cuántos no estaban
    en M-1 (pueden haber perdido dígitos en el origen).
  - Clientes repetidos                                -> se queda la primera fila de cada cliente y se avisa.
"""
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

from config import Outcome, StopRun, add_months, log
from storage import commit, tmp_path, write_text_atomic

NULL_STRINGS = ['', 'NA', 'NaN', 'nan', 'NULL', 'null']
MAX_BAD_LINES = 0.01          # filas mal formadas toleradas (se apartan); más que esto, el archivo no se procesa
NUMBER_RE = re.compile(r'^\s*-?\d+(\.\d+)?([eE][-+]?\d+)?\s*$')
# Formatos aceptados para foto_mes: (nombre, expresión regular, grupo del año, grupo del mes). Solo formatos estándar
# y sin ambigüedad; año 2000–2099 y mes 1–12. Se prueban en orden y vale el primero que da un mes válido. Como el año
# empieza con 20, AAAAMM y MMAAAA nunca se confunden (202007 como MMAAAA sería el mes 20). Día/mes/año (01/07/2020)
# no se acepta: no se sabe si es día/mes o mes/día.
MONTH_FORMATS = [
    ('AAAAMM', r'^(\d{4})(\d{2})(\.0+)?$', 1, 2),          # 202007, 202007.0
    ('MMAAAA', r'^(\d{2})(\d{4})$', 2, 1),                  # 072020
    ('AAAA-MM', r'^(\d{4})[-/](\d{1,2})$', 1, 2),           # 2020-07, 2020/07, 2020-7
    ('MM-AAAA', r'^(\d{1,2})[-/](\d{4})$', 2, 1),           # 07-2020, 07/2020, 7/2020
    ('AAAA-MM-DD', r'^(\d{4})-(\d{2})-(\d{2})$', 1, 2),    # 2020-07-01, 2020-07-31
    ('AAAAMMDD', r'^(\d{4})(\d{2})(\d{2})$', 1, 2),        # 20200701
]
# Tablas de la base con una fila por (estrategia, mes); se borran al reemplazar o deshacer un mes
MONTH_TABLES = ('predictions', 'real_metrics', 'profit_curves', 'importance')


def parse_month(text: str, file_name: bool = False) -> tuple[int, str] | None:
    """(AAAAMM, formato) de un texto con uno de los MONTH_FORMATS, o None. Es la misma regla que se aplica a foto_mes
    en SQL (_parse_month). En un nombre de archivo no va la parte decimal (202007.0) y '_' vale como '-'."""
    text = text.strip()
    if file_name:
        text = text.replace('_', '-')
    for name, rx, gy, gm in MONTH_FORMATS:
        if file_name and name == 'AAAAMM':
            rx = rx.replace(r'(\.0+)?', '')
        hit = re.match(rx, text)
        if not hit:
            continue
        y, mo = int(hit.group(gy)), int(hit.group(gm))
        if 2000 <= y <= 2099 and 1 <= mo <= 12 and (not name.endswith('DD') or 1 <= int(hit.group(3)) <= 31):
            return y * 100 + mo, name
    return None


def month_from_name(path: Path) -> int | None:
    """Mes de un archivo de input/: <mes>.csv con el mes en uno de los formatos de foto_mes (202007.csv, 2020-07.csv,
    07-2020.csv, 072020.csv, 2020_07.csv, 2020-07-01.csv, 20200701.csv). La extensión puede estar en mayúsculas."""
    if path.suffix.lower() != '.csv':
        return None
    hit = parse_month(path.stem, file_name=True)
    return hit[0] if hit else None


def input_csvs(input_dir: Path) -> list[Path]:
    """Los .csv de input/ (extensión en mayúsculas o minúsculas), en orden de mes; los de nombre inválido al final."""
    files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == '.csv'] if input_dir.exists() else []
    return sorted(files, key=lambda p: (month_from_name(p) or 999999, p.name))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def new_files(input_dir: Path, db) -> list[Path]:
    """Archivos de input/ que todavía no se procesaron, en orden de mes."""
    return [p for p in input_csvs(input_dir) if not db.file_processed(sha256(p))]


def _mes(m: int) -> str:
    return f'{m // 100}-{m % 100:02d}'


def _list(months) -> str:
    names = [_mes(x) for x in months]
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' y ' + names[-1]


def read_file(ctx) -> Outcome:
    store, db, m = ctx.store, ctx.db, ctx.month
    path = Path(ctx.args['input_file'])
    force = ctx.args.get('force', False)
    if month_from_name(path) is None:
        raise StopRun(f'El nombre del archivo "{path.name}" no corresponde a un mes válido. '
                      f'Formato esperado: AAAAMM.csv.')
    if path.parent.resolve() == ctx.settings.input_path.resolve():
        twins = [p.name for p in input_csvs(path.parent) if p != path and month_from_name(p) == m]
        if twins:
            raise StopRun(f'Hay más de un archivo para {_mes(m)}: {", ".join([path.name] + twins)}. '
                          f'Debe haber uno solo por mes.')
    if path.name != f'{m}.csv':
        ctx.alert('aviso', 'nombre_archivo', f'El nombre del archivo ({path.name}) no tiene el formato AAAAMM.csv; '
                  f'se interpretó como {_mes(m)}.')
    sha = ctx.state['sha256'] = sha256(path)
    done = db.file_processed(sha)
    if done and not force:
        raise StopRun(f'El archivo ya fue procesado el {str(done[2])[:16].replace("T", " ")}.')
    later = [x for x in store.months() if x > m]
    if later:
        raise StopRun(f'Ya hay meses posteriores procesados ({_list(later)}). Para reprocesar {_mes(m)}, '
                      f'primero deben deshacerse.')
    if store.has_month(m):
        meta = _raw_meta(store, m)
        if meta.get('sha256') != sha and not force:
            raise StopRun(f'{_mes(m)} ya fue procesado con otro archivo. Para reemplazarlo, usar la opción '
                          f'Reemplazar.')
    missing = [add_months(m, -k) for k in (2, 1) if not store.has_month(add_months(m, -k))]
    if missing:
        raise StopRun(f'Primero {"debe" if len(missing) == 1 else "deben"} procesarse {_list(missing)}.')

    names = _header(ctx, path)
    con = ctx.duckdb()
    _read_csv(ctx, con, path, names)
    cols = [r[0] for r in con.execute('DESCRIBE entrada0').fetchall()]
    for key in ('numero_de_cliente', 'foto_mes'):
        if key not in cols:
            raise StopRun(f'Falta la columna obligatoria {key}.')
    _parse_month(con)
    found = dict(con.execute('SELECT _mes, count(*) FROM entrada0 GROUP BY 1').fetchall())
    unreadable = con.execute('SELECT foto_mes, count(*) FROM entrada0 WHERE _mes IS NULL GROUP BY 1 '
                             'ORDER BY 2 DESC LIMIT 3').fetchall()
    if m not in found:
        found_months = sorted(k for k in found if k)
        raise StopRun(f'Ninguna fila corresponde a {_mes(m)} (columna foto_mes).'
                      + (f' El archivo contiene {_list(found_months)}.' if found_months else '')
                      + (' Hay valores de foto_mes no reconocidos.' if unreadable else ''))
    others = {k: v for k, v in found.items() if k not in (m, None)}
    if others or None in found:
        ctx.alert('aviso', 'varios_meses', 'Se descartaron filas de otros meses: '
                  + ', '.join([f'{_mes(k)} ({v:,} filas)' for k, v in sorted(others.items())]
                              + ([f'foto_mes no reconocido ({found[None]:,} filas)'] if None in found else []))
                  + '.')
    styles = con.execute(f"SELECT _formato, count(*), min(foto_mes) FROM entrada0 WHERE _mes = {m} "
                         "AND _formato <> 'AAAAMM' GROUP BY 1 ORDER BY 2 DESC").fetchall()
    if styles:
        ctx.alert('aviso', 'formato_foto_mes', 'foto_mes no tiene el formato AAAAMM en '
                  + ', '.join(f'{n:,} filas ({fmt})' for fmt, n, ex in styles)
                  + f'; se interpretó como {_mes(m)}.')
    n_month = found[m]
    quarantined, n_sci, n_sci_new = _check_ids(ctx, con, m)
    con.execute(f"""CREATE TABLE entrada AS SELECT * EXCLUDE (_fila, _id, _motivo, _cientifica, _mes, _formato)
                    REPLACE (CAST(_id AS VARCHAR) AS numero_de_cliente, '{m}' AS foto_mes) FROM ids
                    WHERE _motivo IS NULL
                    QUALIFY row_number() OVER (PARTITION BY _id ORDER BY _fila) = 1""")
    n = con.execute('SELECT count(*) FROM entrada').fetchone()[0]
    if n == 0:
        raise StopRun('Ninguna fila tiene un número de cliente válido.')
    repeated = n_month - quarantined - n
    if repeated:
        ctx.alert('aviso', 'clientes_repetidos', f'{repeated:,} filas con número de cliente repetido; '
                  f'se conservó la primera de cada cliente.')
    if n_sci:
        one = n_sci == 1
        msg = (f'{n_sci:,} {"número" if one else "números"} de cliente en notación científica; '
               f'{"se convirtió" if one else "se convirtieron"} a entero.')
        if n_sci_new:
            msg += (f' {n_sci_new:,} no {"figura" if n_sci_new == 1 else "figuran"} en {add_months(m, -1)}: '
                    f'posible pérdida de dígitos.')
        ctx.alert('aviso', 'ids_notacion_cientifica', msg)
    con.execute('DROP TABLE entrada0')
    con.execute('DROP TABLE ids')
    ctx.state['con'] = con
    ctx.state['rows'] = n
    return Outcome(f'{path.name}: {n:,} clientes del mes {m}, {len(cols) - 1} columnas.')


def _header(ctx, path: Path) -> list[str]:
    """Controla la primera línea y devuelve los nombres con los que se lee cada columna (los de 2019 cuando el
    nombre coincide salvo mayúsculas o espacios). Se detiene si el separador no es coma o si no hay encabezado."""
    with open(path, 'rb') as f:
        first = f.readline(1 << 20)
    line = first.decode('utf-8-sig', errors='replace').rstrip('\r\n')
    if not line.strip():
        raise StopRun('El archivo está vacío o no tiene encabezado.')
    raw = next(csv.reader([line]))
    if len(raw) == 1:
        seps = [('";"', ';'), ('tabulación', '\t'), ('"|"', '|')]
        guess = [name for name, s in seps if s in line]
        raise StopRun('El separador de columnas no es coma'
                      + (f' (se detectó {guess[0]}).' if guess else '.'))
    expected = [c['name'] for c in ctx.store.read_schema()['columns']]
    by_key = {e.lower(): e for e in expected}
    if 'numero_de_cliente' not in {r.strip().lower() for r in raw} \
            and sum(bool(NUMBER_RE.match(r)) for r in raw) >= len(raw) / 2:
        raise StopRun('El archivo no tiene encabezado.')
    names, renamed, repeated = [], [], []
    for i, r in enumerate(raw):
        n = r.strip() or f'columna_sin_nombre_{i + 1}'
        canon = n if n in expected else by_key.get(n.lower(), n)
        if canon in expected and canon != r:
            renamed.append(f'"{r}" → {canon}')
        if canon in names:
            repeated.append(canon)
            k = 2
            while f'{canon}__repetida{k}' in names:
                k += 1
            canon = f'{canon}__repetida{k}'
        names.append(canon)
    if renamed:
        ctx.alert('aviso', 'nombres_de_columnas', f'{len(renamed)} nombres de columna difieren en mayúsculas o '
                  'espacios; se asociaron a la columna correspondiente: ' + ', '.join(renamed) + '.')
    if repeated:
        ctx.alert('aviso', 'columnas_repetidas', 'Columnas duplicadas en el encabezado; se usó la primera: '
                  + ', '.join(dict.fromkeys(repeated)) + '.')
    return names


def _read_csv(ctx, con, path: Path, names: list[str]):
    """Lee el archivo en la tabla entrada0 (todo como texto). Las filas con más o menos campos que el encabezado no
    se pueden leer: hasta el 1 % se apartan en la cuarentena y el mes sigue; si son más, se detiene."""
    m = ctx.month
    nulls = ', '.join(f"'{x}'" for x in NULL_STRINGS)
    cols = '{' + ', '.join("'" + n.replace("'", "''") + "': 'VARCHAR'" for n in names) + '}'
    con.execute(f"""CREATE TABLE entrada0 AS SELECT *, row_number() OVER () AS _fila
                    FROM read_csv('{path.as_posix()}', header=true, delim=',', quote='"', escape='"',
                                  auto_detect=false, columns={cols}, nullstr=[{nulls}],
                                  store_rejects=true, rejects_table='rechazos', rejects_scan='rechazos_lectura')""")
    read = con.execute('SELECT count(*) FROM entrada0').fetchone()[0]
    lines = _data_lines(path)
    lost = lines - read
    quarantine = ctx.store.root / 'cuarentena' / f'{m}_lineas.csv'
    if lost <= 0:
        if quarantine.exists():
            quarantine.unlink()     # quedó de una versión anterior del mismo mes
        return
    why = {'TOO MANY COLUMNS': 'más campos que el encabezado', 'MISSING COLUMNS': 'menos campos que el encabezado',
           'UNQUOTED VALUE': 'comilla sin cerrar'}
    rejected = {}
    for line, kind, text in con.execute('SELECT line, error_type, csv_line FROM rechazos ORDER BY line').fetchall():
        rejected.setdefault(int(line), (why.get(kind, kind.lower()), text or ''))
    share = lost / max(lines, 1)
    if share > MAX_BAD_LINES:
        raise StopRun(f'{lost:,} de {lines:,} filas ({share:.1%}) no tienen la cantidad de campos del encabezado. '
                      f'El máximo tolerado es {MAX_BAD_LINES:.0%}.')
    quarantine.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(quarantine)
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['linea_del_archivo', 'motivo', 'contenido'])
        for line, (kind, text) in rejected.items():
            w.writerow([line, kind, text.rstrip('\r\n')])
    commit(tmp, quarantine)
    ctx.alert('grave', 'filas_mal_formadas',
              f'{lost:,} filas ({share:.2%}) no tienen la cantidad de campos del encabezado. Se apartaron en '
              f'{_show(quarantine)} y esos clientes no se predicen este mes.')


def _parse_month(con):
    """Agrega a entrada0 el mes de cada fila (_mes, AAAAMM entero) y el formato en que vino (_formato), según
    MONTH_FORMATS. Si foto_mes no tiene ninguno de esos formatos, _mes queda vacío."""
    f = 'trim(foto_mes)'
    months, labels = [], []
    for name, rx, gy, gm in MONTH_FORMATS:
        y, mo = f"TRY_CAST(regexp_extract({f}, '{rx}', {gy}) AS INTEGER)", \
            f"TRY_CAST(regexp_extract({f}, '{rx}', {gm}) AS INTEGER)"
        ok = f"(regexp_matches({f}, '{rx}') AND {y} BETWEEN 2000 AND 2099 AND {mo} BETWEEN 1 AND 12"
        if name.endswith('DD'):
            ok += f" AND TRY_CAST(regexp_extract({f}, '{rx}', 3) AS INTEGER) BETWEEN 1 AND 31"
        ok += ')'
        months.append(f'CASE WHEN {ok} THEN {y} * 100 + {mo} END')
        labels.append(f"CASE WHEN {ok} THEN '{name}' END")
    con.execute(f'ALTER TABLE entrada0 ADD COLUMN _mes INTEGER')
    con.execute(f'ALTER TABLE entrada0 ADD COLUMN _formato VARCHAR')
    con.execute(f'UPDATE entrada0 SET _mes = coalesce({", ".join(months)}), _formato = coalesce({", ".join(labels)})')


def _data_lines(path: Path) -> int:
    """Filas de datos del archivo: líneas no vacías, sin el encabezado."""
    n = 0
    with open(path, 'rb') as f:
        for line in f:
            if line.strip():
                n += 1
    return max(n - 1, 0)


def _check_ids(ctx, con, m) -> tuple[int, int, int]:
    """Controla numero_de_cliente en las filas del mes. Arma la tabla `ids` (las filas del mes con el id limpio en
    `_id` y, si no sirve, el motivo en `_motivo`). Las filas sin id válido van a store/cuarentena/<m>.csv con alerta
    grave y el mes sigue. Devuelve (filas en cuarentena, ids en notación científica, de esos cuántos no estaban en m-1).

    Id válido: un número entero positivo. Se lee como decimal para aceptar la notación científica (4.8012345e+07);
    un id con parte decimal (48012345.5) NO se redondea, porque daría el número de otro cliente."""
    con.execute(f"""CREATE TABLE ids AS
        WITH t AS (SELECT *, TRY_CAST(trim(numero_de_cliente) AS DOUBLE) AS _d FROM entrada0
                   WHERE _mes = {m})
        SELECT * EXCLUDE (_d),
               CASE WHEN _motivo IS NULL THEN CAST(_d AS BIGINT) END AS _id,
               coalesce(regexp_matches(numero_de_cliente, '[eE]'), false) AS _cientifica
        FROM (SELECT *, CASE WHEN numero_de_cliente IS NULL THEN 'vacío'
                             WHEN _d IS NULL OR isnan(_d) OR isinf(_d) THEN 'no es un número'
                             WHEN _d <> floor(_d) THEN 'tiene decimales'
                             WHEN _d <= 0 THEN 'no es positivo'
                             WHEN _d >= 9007199254740992 THEN 'demasiado grande'
                        END AS _motivo FROM t)""")
    path = ctx.store.root / 'cuarentena' / f'{m}.csv'
    bad = con.execute('SELECT _motivo, count(*) FROM ids WHERE _motivo IS NOT NULL GROUP BY 1 ORDER BY 2 DESC').fetchall()
    quarantined = sum(n for _, n in bad)
    if quarantined:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tmp_path(path)
        con.execute(f"""COPY (SELECT _motivo AS motivo, _fila AS fila_del_archivo,
                                     * EXCLUDE (_fila, _id, _motivo, _cientifica, _mes, _formato)
                              FROM ids WHERE _motivo IS NOT NULL ORDER BY _fila)
                        TO '{tmp.as_posix()}' (HEADER, DELIMITER ',')""")
        commit(tmp, path)
        ctx.alert('grave', 'ids_ilegibles',
                  f'{quarantined:,} filas sin número de cliente válido ('
                  + ', '.join(f'{motivo}: {n:,}' for motivo, n in bad)
                  + f'). Se apartaron en {_show(path)} y no se predicen.')
    elif path.exists():
        path.unlink()       # quedó de un procesamiento anterior del mismo mes (--force)
    prev = _q_raw(ctx.store, add_months(m, -1))
    n_sci, n_sci_new = con.execute(f"""SELECT count(*), count(*) FILTER (WHERE _id NOT IN (SELECT numero_de_cliente FROM {prev}))
                                       FROM ids WHERE _motivo IS NULL AND _cientifica""").fetchone()
    return quarantined, n_sci, n_sci_new


def _show(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


def _q_raw(store, m) -> str:
    return f"read_parquet('{store.raw_path(m).as_posix()}')"


def _raw_meta(store, m) -> dict:
    p = store.raw_path(m).with_suffix('.json')
    return json.loads(p.read_text()) if p.exists() else {}


def append_month(ctx) -> Outcome:
    store, m, con = ctx.store, ctx.month, ctx.state['con']
    sha = ctx.state['sha256']
    path = store.raw_path(m)
    force = ctx.args.get('force', False)
    if path.exists() and _raw_meta(store, m).get('sha256') == sha and not force:
        return Outcome(f'El mes {m} ya estaba en la historia (ejecución anterior cortada); se reutiliza.', reused=True)
    if path.exists():
        _invalidate(ctx, m)
    tmp = tmp_path(path)
    con.execute(f"COPY (SELECT * FROM nuevo ORDER BY numero_de_cliente) TO '{tmp.as_posix()}' "
                f"(FORMAT PARQUET, COMPRESSION ZSTD)")
    commit(tmp, path)
    write_text_atomic(path.with_suffix('.json'), json.dumps({'sha256': sha, 'file': Path(ctx.args['input_file']).name,
                                                             'rows': ctx.state['rows']}))
    con.close()
    ctx.state.pop('con')
    return Outcome(f'Mes {m} agregado a la historia ({ctx.state["rows"]:,} filas).')


def _invalidate(ctx, m):
    """--force sobre un mes ya cargado (sin meses posteriores): se borra todo lo que se calculó a partir de él."""
    _forget_months(ctx, [m], replacing=True)
    log.warning(f'Mes {m} reemplazado: se borraron sus variables, predicciones y los modelos y mediciones que '
                f'dependían de sus clases')


def _forget_months(ctx, months: list[int], replacing: bool = False) -> list[str]:
    """Borra lo que se calculó a partir de los meses `months` (todos de input, ninguno de 2019):
      - de cada mes: variables, scores, filas de la base (predicciones, métricas, importancias, perfil), el registro
        del archivo procesado y la cuarentena;
      - la clase de M-2 y M-1 depende de la presencia de los clientes en M: se borran las mediciones reales desde
        M-2 (se vuelven a medir) y los modelos entrenados con meses desde M-2 (se vuelven a entrenar).
    replacing=True (reemplazo con --force, dentro de la corrida del archivo nuevo): la cuarentena y el perfil del mes
    ya son los del archivo nuevo (los escribieron los chequeos de esta corrida) y no se tocan.
    Devuelve la lista de lo borrado, para el mensaje."""
    store, db = ctx.store, ctx.db
    first = min(months)
    if first <= ctx.settings.history_last_month:
        raise StopRun(f'{_mes(first)} pertenece a la historia inicial y no puede deshacerse.')
    done = []
    for m in months:
        files = list(store.root.glob(f'features/*/*/{m}.parquet')) + list(store.root.glob(f'scores/*/{m}.parquet'))
        if not replacing:
            files += list(store.root.glob(f'cuarentena/{m}.csv')) + list(store.root.glob(f'cuarentena/{m}_lineas.csv'))
        for p in files:
            p.unlink()
        for table in MONTH_TABLES + (() if replacing else ('column_profile',)):
            db.replace_rows(table, {'month': m}, [])
        db.replace_rows('files', {'month': m}, [])
        done.append(f'{m}: {len(files)} archivos de variables, scores y cuarentena')
    since = add_months(first, -2)
    for table in ('real_metrics', 'profit_curves'):
        db.con.execute(f'DELETE FROM {table} WHERE month >= ?', (since,))
    models = [d for d in store.root.glob('modelos/*/*') if d.is_dir() and _last_train_month(d) >= since]
    for d in models:
        shutil.rmtree(d)
    done.append(f'mediciones reales desde {since} y {len(models)} modelos entrenados con meses desde {since}')
    return done


def _last_train_month(folder: Path) -> int:
    """Último mes de entrenamiento de una carpeta de modelos (<primer mes>_<último mes>_<huella>)."""
    parts = folder.name.split('_')
    return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0


def remove_months(ctx) -> Outcome:
    """Flujo deshacer: saca de la historia el mes M y todos los posteriores, como si nunca se hubieran procesado:
    sus datos, variables, predicciones, mediciones, salidas de output/ y el registro de sus corridas (pasos y
    alertas), así el dashboard no muestra nada de ellos. Queda solo la corrida de deshacer, que dice qué se sacó.
    Con args['delete_input'] (el dashboard, o --borrar-input) borra también sus archivos de input/; si no, quedan
    ahí y vuelven a figurar sin procesar."""
    store, db, m = ctx.store, ctx.db, ctx.month
    months = [x for x in store.months() if x >= m]
    if m not in months:
        raise StopRun(f'{_mes(m)} no está procesado.')
    done = _forget_months(ctx, months)
    for x in months:
        p = store.raw_path(x)
        p.unlink()
        p.with_suffix('.json').unlink(missing_ok=True)
    # también cuentan los meses >= M que se intentaron procesar y se detuvieron antes de entrar a la historia
    runs = db.query("SELECT run_id, month FROM runs WHERE flow = 'run' AND month >= ?", (m,))
    touched = sorted(set(months) | {int(x) for _, x in runs})
    gone = [p for x in touched for p in (ctx.settings.output_path / f'churn_{x}.csv',) if p.exists()]
    if ctx.args.get('delete_input'):
        gone += [p for p in input_csvs(ctx.settings.input_path) if month_from_name(p) in touched]
    for p in gone:
        p.unlink()
    runs = [r for r, _ in runs]
    if runs:
        ids = ', '.join(map(str, runs))
        db.con.execute('BEGIN')
        for table in ('steps', 'alerts', 'runs'):
            db.con.execute(f'DELETE FROM {table} WHERE run_id IN ({ids})')
        db.con.execute('COMMIT')
    log.warning(f'Deshechos los meses {months}; archivos borrados: {[p.name for p in gone]}')
    return Outcome(f'Meses sacados de la historia: {", ".join(map(str, months))}. Archivos borrados: '
                   f'{", ".join(p.parent.name + "/" + p.name for p in gone) or "ninguno"}. '
                   f'Registro borrado: {len(runs)} ejecuciones con sus pasos y alertas. ' + '; '.join(done) + '.')
