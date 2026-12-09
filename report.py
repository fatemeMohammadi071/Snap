"""The benchmark as a CSV report, and the provider that the product manager's rule picks."""

from __future__ import annotations

import csv
from pathlib import Path

MAX_LATENCY_MS = 800.0
CSV_COLUMNS = ["provider", "model", "requests", "failures", "avg_latency_ms", "avg_cost", "total_cost"]


class NoProviderError(Exception):
    """No provider answered even one benchmark question."""


def write_csv(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def choose_provider(rows: list[dict], max_latency_ms: float = MAX_LATENCY_MS) -> str:
    # TODO: step 7
    raise NotImplementedError
