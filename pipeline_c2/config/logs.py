"""Registro de mensajes (consola + archivo) y medición de tiempo y memoria."""
import logging
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger('pipeline_c2')


def setup_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s', '%Y-%m-%d %H:%M:%S')
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_dir / 'pipeline.log')):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def peak_memory_gb() -> float:
    """Memoria máxima usada por este proceso hasta ahora (DuckDB corre dentro del proceso)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**3 if sys.platform == 'darwin' else peak / 1024**2   # macOS: bytes; Linux: KB


@contextmanager
def timed(label: str):
    start = time.perf_counter()
    yield
    log.info(f'{label}: {time.perf_counter() - start:,.1f} s (memoria máxima {peak_memory_gb():.2f} GB)')
