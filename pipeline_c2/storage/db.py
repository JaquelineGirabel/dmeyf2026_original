"""Base de datos del pipeline (SQLite, viene con Python: no hay que instalar nada).

Guarda lo que el dashboard muestra y lo que el orquestador necesita recordar entre corridas:
  runs     una fila por corrida (flujo, mes, estado, tiempos)
  steps    una fila por paso de cada corrida: el dashboard la lee en vivo para mostrar el avance
  alerts   lo que encontraron los chequeos (nivel, chequeo, variable, mensaje)
  files    archivos de input/ ya procesados (cada archivo se procesa una sola vez)

Modo WAL: el dashboard puede leer mientras el pipeline escribe, sin bloquearse.
"""
import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    flow       TEXT NOT NULL,
    month      INTEGER,
    started_at TEXT NOT NULL,
    ended_at   TEXT,
    seconds    REAL,
    status     TEXT NOT NULL,          -- en_curso | ok | detenida | error
    message    TEXT,
    pid        INTEGER                 -- proceso que la corre (para detenerla o saber si murió)
);
CREATE TABLE IF NOT EXISTS steps (
    run_id      INTEGER NOT NULL,
    position    INTEGER NOT NULL,
    step        TEXT NOT NULL,
    component   TEXT NOT NULL,
    description TEXT,
    status      TEXT NOT NULL,         -- pendiente | en_curso | ok | reutilizado | detenido | error
    started_at  TEXT,
    ended_at    TEXT,
    seconds     REAL,
    message     TEXT,
    PRIMARY KEY (run_id, step)
);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER,
    month      INTEGER,
    level      TEXT NOT NULL,          -- info | aviso | grave
    check_name TEXT NOT NULL,
    variable   TEXT,
    message    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    sha256       TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    month        INTEGER,
    processed_at TEXT NOT NULL,
    run_id       INTEGER
);
-- perfil de cada variable en cada mes (chequeos): cuántos valores distintos, qué parte vacía, si está rota
CREATE TABLE IF NOT EXISTS column_profile (
    month INTEGER, variable TEXT, n_distinct INTEGER, missing_share REAL, broken INTEGER, psi REAL,
    PRIMARY KEY (month, variable)
);
-- lo que cada estrategia predijo para cada mes (se sabe en el día)
CREATE TABLE IF NOT EXISTS predictions (
    strategy TEXT, month INTEGER, champion INTEGER, backtest INTEGER, n_clients INTEGER, n_sent INTEGER,
    share REAL, score_mean REAL, n_seeds INTEGER, train_first INTEGER, train_last INTEGER, train_rows INTEGER,
    train_seconds REAL, predict_seconds REAL, fallback TEXT, created_at TEXT,
    PRIMARY KEY (strategy, month)
);
-- ganancia y AUC reales de cada predicción (se saben dos meses después)
CREATE TABLE IF NOT EXISTS real_metrics (
    strategy TEXT, month INTEGER, backtest INTEGER, auc REAL, profit REAL, n_sent INTEGER, baja2_sent INTEGER,
    baja2_total INTEGER, profit_peak REAL, share_peak REAL, measured_in_run INTEGER, created_at TEXT,
    PRIMARY KEY (strategy, month)
);
CREATE TABLE IF NOT EXISTS profit_curves (
    strategy TEXT, month INTEGER, share REAL, profit REAL, PRIMARY KEY (strategy, month, share)
);
-- importancia de variables (ganancia promedio de las semillas) del modelo que predijo cada mes
CREATE TABLE IF NOT EXISTS importance (
    strategy TEXT, month INTEGER, variable TEXT, gain REAL, position INTEGER, PRIMARY KEY (strategy, month, variable)
);
-- resultados del entrenamiento offline (búsqueda, corte, test), como JSON por clave
CREATE TABLE IF NOT EXISTS offline (
    strategy TEXT, key TEXT, value TEXT, created_at TEXT, PRIMARY KEY (strategy, key)
);
"""


DEAD_RUN = ('La ejecución terminó de forma inesperada, sin registrar el motivo. La causa más probable es falta de '
            'memoria del sistema.')


def process_alive(pid) -> bool:
    """El proceso `pid` existe, no es un zombi y es del pipeline (main.py)."""
    import psutil
    try:
        p = psutil.Process(int(pid))
        return p.status() != psutil.STATUS_ZOMBIE and any('main.py' in a for a in p.cmdline())
    except (psutil.Error, ValueError, TypeError, OSError):
        return False


def now() -> str:
    return datetime.now().isoformat(timespec='seconds')


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path, timeout=30, isolation_level=None)   # autocommit
        self.con.execute('PRAGMA journal_mode=WAL')
        self.con.executescript(SCHEMA)
        if 'pid' not in {r[1] for r in self.con.execute('PRAGMA table_info(runs)')}:
            self.con.execute('ALTER TABLE runs ADD COLUMN pid INTEGER')      # bases creadas antes de 2026-12-10

    def close(self):
        self.con.close()

    # ---- corridas ----
    def start_run(self, flow: str, month: int | None, pid: int | None = None) -> int:
        cur = self.con.execute('INSERT INTO runs (flow, month, started_at, status, pid) VALUES (?, ?, ?, ?, ?)',
                               (flow, month, now(), 'en_curso', pid))
        return cur.lastrowid

    def close_run(self, run_id: int, status: str, message: str) -> bool:
        """Cierra desde afuera una corrida que sigue 'en_curso' (detenida a mano, o su proceso ya no existe): el paso
        en curso queda con ese estado y el mensaje; la corrida, igual. Devuelve False si ya estaba cerrada."""
        row = self.con.execute("SELECT started_at FROM runs WHERE run_id=? AND status='en_curso'", (run_id,)).fetchone()
        if not row:
            return False
        seconds = (datetime.now() - datetime.fromisoformat(row[0])).total_seconds()
        step_status = 'detenido' if status == 'detenida' else 'error'
        self.con.execute("UPDATE steps SET status=?, ended_at=?, message=? WHERE run_id=? AND status='en_curso'",
                         (step_status, now(), message, run_id))
        self.con.execute("UPDATE runs SET ended_at=?, seconds=?, status=?, message=? WHERE run_id=? AND status='en_curso'",
                         (now(), seconds, status, message, run_id))
        return True

    def close_dead_runs(self) -> list[int]:
        """Cierra como 'error' las corridas 'en_curso' cuyo proceso ya no existe (lo mató el sistema, se apagó la
        máquina). Las corridas anteriores a 2026-12-10 no tienen pid: esas se cierran con `main.py detener`."""
        closed = []
        for run_id, month, pid in self.query("SELECT run_id, month, pid FROM runs WHERE status='en_curso' "
                                             "AND pid IS NOT NULL"):
            if not process_alive(pid) and self.close_run(run_id, 'error', DEAD_RUN):
                self.add_alert(run_id, month, 'grave', 'proceso', DEAD_RUN)
                closed.append(run_id)
        return closed

    def end_run(self, run_id: int, status: str, seconds: float, message: str | None = None):
        self.con.execute('UPDATE runs SET ended_at=?, seconds=?, status=?, message=? WHERE run_id=?',
                         (now(), seconds, status, message, run_id))

    # ---- pasos ----
    def plan_steps(self, run_id: int, steps: list):
        """Registra todos los pasos como 'pendiente' al empezar: el dashboard ve el plan completo."""
        self.con.executemany(
            'INSERT INTO steps (run_id, position, step, component, description, status) VALUES (?, ?, ?, ?, ?, ?)',
            [(run_id, i, s.name, s.component, s.description, 'pendiente') for i, s in enumerate(steps, 1)])

    def replan_steps(self, run_id: int, first_position: int, steps: list):
        """Reemplaza los pasos pendientes desde first_position (la principal del mes cambia el orden)."""
        self.con.execute("DELETE FROM steps WHERE run_id=? AND position>=? AND status='pendiente'",
                         (run_id, first_position))
        self.con.executemany(
            'INSERT INTO steps (run_id, position, step, component, description, status) VALUES (?, ?, ?, ?, ?, ?)',
            [(run_id, first_position + k, s.name, s.component, s.description, 'pendiente')
             for k, s in enumerate(steps)])

    def step_started(self, run_id: int, step: str):
        self.con.execute("UPDATE steps SET status='en_curso', started_at=? WHERE run_id=? AND step=?",
                         (now(), run_id, step))

    def step_progress(self, run_id: int, step: str, message: str):
        self.con.execute("UPDATE steps SET message=? WHERE run_id=? AND step=? AND status='en_curso'",
                         (message, run_id, step))

    def step_ended(self, run_id: int, step: str, status: str, seconds: float, message: str | None = None):
        self.con.execute('UPDATE steps SET status=?, ended_at=?, seconds=?, message=? WHERE run_id=? AND step=?',
                         (status, now(), seconds, message, run_id, step))

    # ---- alertas ----
    def add_alert(self, run_id: int | None, month: int | None, level: str, check_name: str, message: str,
                  variable: str | None = None):
        self.con.execute('INSERT INTO alerts (run_id, month, level, check_name, variable, message, created_at) '
                         'VALUES (?, ?, ?, ?, ?, ?, ?)', (run_id, month, level, check_name, variable, message, now()))

    # ---- archivos procesados ----
    def file_processed(self, sha256: str):
        row = self.con.execute('SELECT name, month, processed_at FROM files WHERE sha256=?', (sha256,)).fetchone()
        return row

    # ---- tablas de resultados ----
    def replace_rows(self, table: str, where: dict, rows: list[dict]):
        """Borra las filas que cumplen `where` y escribe `rows` (así un paso repetido no duplica nada)."""
        cond = ' AND '.join(f'{k}=?' for k in where) or '1=1'
        self.con.execute('BEGIN')
        try:
            self.con.execute(f'DELETE FROM {table} WHERE {cond}', tuple(where.values()))
            if rows:
                cols = list(rows[0])
                self.con.executemany(
                    f'INSERT INTO {table} ({", ".join(cols)}) VALUES ({", ".join("?" * len(cols))})',
                    [tuple(r[c] for c in cols) for r in rows])
            self.con.execute('COMMIT')
        except Exception:
            self.con.execute('ROLLBACK')
            raise

    def query(self, sql: str, params: tuple = ()):
        return self.con.execute(sql, params).fetchall()

    def set_offline(self, strategy: str, key: str, value):
        import json
        self.con.execute('INSERT OR REPLACE INTO offline (strategy, key, value, created_at) VALUES (?, ?, ?, ?)',
                         (strategy, key, json.dumps(value, ensure_ascii=False), now()))

    def get_offline(self, strategy: str, key: str):
        import json
        row = self.con.execute('SELECT value FROM offline WHERE strategy=? AND key=?', (strategy, key)).fetchone()
        return json.loads(row[0]) if row else None

    def register_file(self, sha256: str, name: str, month: int, run_id: int):
        self.con.execute('INSERT OR REPLACE INTO files (sha256, name, month, processed_at, run_id) VALUES (?, ?, ?, ?, ?)',
                         (sha256, name, month, now(), run_id))
