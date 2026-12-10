"""Estrategias. Cada una es una carpeta con recipe.py (una clase Strategy, strategies/core.py) y su params.json.

Registradas (las únicas que el pipeline carga): base/ (Base), completa/ (Completa) y fallback/ (Fallback).
Cuáles corren, cuál es la principal por defecto y la regla de cambio se fijan en config/settings.py
(strategies, champion, challenger).

Las descartadas (S3, S4, S5, S7) quedan como código archivado en descartadas/, sin registrar: ninguna estrategia
activa las usa. Para volver a correr una, agregar su import y su clase acá y su nombre en config/settings.py."""


def _registry():
    from .base.recipe import Base
    from .completa.recipe import Completa
    from .fallback.recipe import Fallback
    return {c.name: c for c in (Base, Completa, Fallback)}


def get_strategy(name: str, ctx):
    registry = _registry()
    if name not in registry:
        raise ValueError(f'Estrategia desconocida: {name}. Disponibles: {list(registry)}')
    return registry[name](ctx)


def all_strategies():
    return _registry()
