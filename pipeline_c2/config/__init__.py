"""Configuración del pipeline: rutas, máquina, estrategias, registro de mensajes."""
from .logs import log, peak_memory_gb, setup_logging, timed
from .months import add_months, month_range, to_index
from .runtime import Context, Outcome, RunCancelled, StopRun, StrategyAborted
from .settings import ROOT, Settings, load_settings
