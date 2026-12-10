"""Almacenamiento: archivos parquet por mes (store.py) y base SQLite del pipeline (db.py)."""
from .db import DEAD_RUN, Database, now, process_alive
from .store import Store, commit, tmp_path, write_text_atomic
