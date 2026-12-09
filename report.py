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
    candidates = [r for r in rows if r["avg_latency_ms"] is not None]
    if not candidates:
        raise NoProviderError("no provider has an average latency")

    within_limit = [r for r in candidates if r["avg_latency_ms"] <= max_latency_ms]
    if within_limit:
        best = min(within_limit, key=lambda r: (r["avg_cost"], r["avg_latency_ms"]))
        return best["provider"]

    best = min(candidates, key=lambda r: r["avg_latency_ms"])
    return best["provider"]
