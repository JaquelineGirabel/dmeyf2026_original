"""Almacenamiento: archivos parquet por mes (store.py) y base SQLite del pipeline (db.py)."""
from .db import Database, now
from .store import Store, commit, tmp_path, write_text_atomic
