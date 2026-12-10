"""Aritmética de meses yyyymm (201912 + 1 = 202001)."""


def to_index(m: int) -> int:
    return (m // 100) * 12 + (m % 100 - 1)


def from_index(i: int) -> int:
    return (i // 12) * 100 + i % 12 + 1


def add_months(m: int, k: int) -> int:
    return from_index(to_index(m) + k)


def month_range(first: int, last: int) -> list[int]:
    """Todos los meses calendario entre first y last, inclusive."""
    return [from_index(i) for i in range(to_index(first), to_index(last) + 1)]
