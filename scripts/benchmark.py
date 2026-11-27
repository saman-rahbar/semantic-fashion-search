"""End-to-end latency through the HTTP API, against the 1.5 s p95 budget in the brief.

Start the server first (`make serve`), then:

    uv run python scripts/benchmark.py --requests 600 --concurrency 8

Queries are the 32 evaluation queries, cycled. Reports p50, p95 and p99 per setting.
"""

from __future__ import annotations

import argparse
import statistics
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

_local = threading.local()


def timed_get(base_url: str, query: str, engine: str = "hybrid") -> float:
    """One request on this thread's own keep-alive connection, like one browser tab."""
    if not hasattr(_local, "client"):
        _local.client = httpx.Client(base_url=base_url, timeout=10)
    started = time.perf_counter()
    response = _local.client.get("/api/search", params={"q": query, "limit": 10, "engine": engine})
    response.raise_for_status()
    return (time.perf_counter() - started) * 1000


def run(base_url: str, queries: list[str], total: int, concurrency: int, engine: str) -> list[float]:
    for query in queries:
        timed_get(base_url, query, engine)  # warm up
    work = [queries[i % len(queries)] for i in range(total)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(lambda q: timed_get(base_url, q, engine), work))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=600)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--engine", choices=["hybrid", "keyword"], default="hybrid")
    args = parser.parse_args()

    entries = tomllib.loads(Path("eval/queries.toml").read_text(encoding="utf-8"))["query"]
    queries = [entry["text"] for entry in entries]
    print(f"{args.engine} engine, {args.requests} requests per setting, {len(queries)} distinct queries, {args.url}")
    print("| Concurrent clients | p50 ms | p95 ms | p99 ms | mean ms |")
    print("|---:|---:|---:|---:|---:|")
    for concurrency in args.concurrency:
        latencies = run(args.url, queries, args.requests, concurrency, args.engine)
        p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
        print(f"| {concurrency} | {p50:.1f} | {p95:.1f} | {p99:.1f} | {statistics.mean(latencies):.1f} |")


if __name__ == "__main__":
    main()
