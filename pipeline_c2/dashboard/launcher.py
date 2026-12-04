"""Levanta el dashboard (si no está corriendo) y lo abre en el navegador.

Corre en un proceso aparte: sigue abierto entre un mes y otro, y lee store/ en vivo mientras el pipeline
trabaja. En una máquina sin pantalla (una VM Linux) no abre nada: muestra la dirección para abrirla desde
otra computadora (por ejemplo con un túnel ssh: ssh -L 8501:localhost:8501 usuario@vm).
"""
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from config import log

APP = Path(__file__).resolve().parent / 'app.py'
# Colores del tablero (los mismos del reporte de undersampling)
THEME = ['--theme.base', 'light', '--theme.primaryColor', '#1f3a5f', '--theme.backgroundColor', '#eef3f9',
         '--theme.secondaryBackgroundColor', '#ffffff', '--theme.textColor', '#1b2430', '--client.toolbarMode', 'minimal']


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(('127.0.0.1', port)) == 0


def _has_display() -> bool:
    if sys.platform.startswith('linux'):
        return bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    return True


def ensure_running(settings, store, open_browser: bool = True) -> str:
    port = settings.dashboard_port
    url = f'http://localhost:{port}'
    if not _port_open(port):
        log_file = open(store.log_dir / 'dashboard.log', 'a')
        env = {**os.environ, 'PIPELINE_STORE_DIR': str(store.root)}
        subprocess.Popen(
            [sys.executable, '-m', 'streamlit', 'run', str(APP), '--server.port', str(port),
             '--server.headless', 'true', '--browser.gatherUsageStats', 'false', *THEME],
            stdout=log_file, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=str(APP.parent.parent))
        for _ in range(60):
            if _port_open(port):
                break
            time.sleep(0.5)
        else:
            log.warning(f'El dashboard no respondió en el puerto {port}; ver {store.log_dir / "dashboard.log"}')
            return url
        log.info(f'Dashboard levantado en {url}')
    if open_browser and _has_display():
        webbrowser.open(url)
    else:
        log.info(f'Dashboard: {url}')
    return url
