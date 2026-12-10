#!/usr/bin/env bash
# Instala lo necesario. Intenta crear un entorno .venv dentro de la carpeta del pipeline; si la máquina
# no permite crear entornos, instala para el usuario (pip install --user). Uso: bash tools/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Hace falta Python >= 3.10"'

if "$PY" -m venv .venv 2>/dev/null && [ -x .venv/bin/python ]; then
  RUN=.venv/bin/python
  "$RUN" -m pip install --upgrade pip -q
  "$RUN" -m pip install -r requirements.txt
else
  echo "No se pudo crear .venv: se instala con pip --user"
  rm -rf .venv   # venv fallido deja una carpeta a medias
  RUN="$PY"
  # Debian/Ubuntu recientes (PEP 668) no dejan usar pip fuera de un entorno. Con --user los paquetes van a
  # ~/.local (no se tocan los del sistema), así que se habilita solo para esta instalación.
  PIP_BREAK_SYSTEM_PACKAGES=1 "$RUN" -m pip install --user -r requirements.txt
fi

if [ "$(uname)" = "Darwin" ] && [ "$RUN" = ".venv/bin/python" ]; then
  # macOS no trae OpenMP: se apunta LightGBM (solo dentro de .venv) a la copia que trae scikit-learn.
  LIB=$("$RUN" -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('lightgbm').origin).parent / 'lib' / 'lib_lightgbm.dylib')")
  if ! otool -l "$LIB" | grep -q "sklearn/.dylibs"; then
    install_name_tool -add_rpath "@loader_path/../../sklearn/.dylibs" "$LIB"
    codesign --force --sign - "$LIB"
  fi
fi

"$RUN" -c "import duckdb, lightgbm, optuna, pandas, pyarrow, streamlit; print('Todo instalado. Python:', __import__('sys').executable)"
echo "Para correr: $RUN main.py --help"
