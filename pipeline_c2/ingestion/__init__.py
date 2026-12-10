"""Ingesta: carga de la historia, lectura y chequeos del archivo mensual, alta del mes en la historia, clases."""
from .history import load_history
from .labels import update_labels
from .monthly import append_month, input_csvs, month_from_name, new_files, read_file, remove_months, sha256
