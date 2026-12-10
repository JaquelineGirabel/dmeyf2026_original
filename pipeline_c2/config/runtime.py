"""Lo que comparten el orquestador y los pasos: el contexto de la corrida y cómo termina un paso.

- Context: lo que cada paso recibe (configuración, almacenamiento, base de datos, mes, argumentos)
  y un diccionario `state` para pasar resultados de un paso a los siguientes.
- Outcome: lo que devuelve un paso (mensaje para el dashboard, y si reutilizó algo ya calculado).
- StopRun: un chequeo decidió detener la corrida ("pinchar"). No es un error del código: es una
  decisión, y el mensaje explica por qué.
- StrategyAborted: una estrategia no terminó (falta de memoria, límite de tiempo, error). La corrida sigue: la
  salida queda con la Fallback.
- RunCancelled: alguien pidió detener la corrida (botón Detener del dashboard o `main.py detener`).
"""
from dataclasses import dataclass, field

import duckdb


@dataclass
class Outcome:
    message: str = ''
    reused: bool = False


class StopRun(Exception):
    """Detiene la corrida a propósito (por ejemplo: faltan los dos meses anteriores)."""


class StrategyAborted(Exception):
    """La estrategia no terminó; status es el estado del paso ('error' o 'detenido')."""

    def __init__(self, message: str, status: str = 'error'):
        super().__init__(message)
        self.status = status


class RunCancelled(BaseException):
    """Pedido de detener la corrida (SIGTERM). BaseException: ningún `except Exception` lo absorbe."""


@dataclass
class Context:
    settings: object
    store: object
    db: object
    month: int | None = None
    args: dict = field(default_factory=dict)
    run_id: int | None = None
    state: dict = field(default_factory=dict)

    def alert(self, level: str, check_name: str, message: str, variable: str | None = None):
        self.db.add_alert(self.run_id, self.month, level, check_name, message, variable)

    def progress(self, message: str):
        """Avance dentro de un paso largo (p. ej. qué semilla se está entrenando): el dashboard lo muestra en vivo."""
        step = self.state.get('current_step')
        if self.run_id is not None and step:
            self.db.step_progress(self.run_id, step, message)

    def duckdb(self):
        """Conexión DuckDB con los límites de la máquina (hilos y memoria) ya puestos."""
        con = duckdb.connect()
        tmp = self.store.root / 'duckdb_tmp'
        con.execute(f"SET memory_limit='{self.settings.duckdb_memory_limit}'")
        con.execute(f'SET threads={self.settings.n_threads}')
        con.execute(f"SET temp_directory='{tmp.as_posix()}'")
        con.execute('SET preserve_insertion_order=true')
        con.execute('SET enable_progress_bar=false')
        return con
