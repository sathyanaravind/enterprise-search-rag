"""Send N questions at the running API and report P50 / P95 / P99 latency.

    python scripts/latency_test.py --n 20 --concurrency 2

Concurrency defaults to 2 because the whole stack is local: one Ollama process
on one machine. Hammering it with 20 parallel requests measures queueing, not
the pipeline, so the default keeps the numbers meaningful.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import settings  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile — correct for small samples, unlike interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(1, int(round(pct / 100.0 * len(ordered))))
    return ordered[min(k, len(ordered)) - 1]


async def one(client: httpx.AsyncClient, url: str, question: str, sem: asyncio.Semaphore) -> dict:
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.post(f"{url}/v1/search", json={"question": question})
            elapsed = time.perf_counter() - t0
            if r.status_code != 200:
                return {"ok": False, "s": elapsed, "err": f"HTTP {r.status_code}"}
            body = r.json()
            return {
                "ok": True, "s": elapsed,
                "refused": body.get("refused"),
                "server_ms": (body.get("timings_ms") or {}).get("request_total"),
                "stages": body.get("timings_ms") or {},
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "s": time.perf_counter() - t0, "err": type(exc).__name__}


async def main_async(args) -> int:
    questions = [json.loads(l) for l in settings.dev_questions_path.open(encoding="utf-8")]
    # Spread across question types so the mix includes refusals, not just easy hits.
    questions = sorted(questions, key=lambda q: (q["question_type"], q["question_id"]))
    step = max(1, len(questions) // args.n)
    picked = [q["question"] for q in questions[::step][: args.n]]

    print(f"POST {args.url}/v1/search  x{len(picked)}  (concurrency {args.concurrency})")
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        try:
            h = await client.get(f"{args.url}/health")
            print(f"health: {h.status_code} points={h.json().get('qdrant', {}).get('points')}")
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: API not reachable at {args.url} ({type(exc).__name__}). Start it with:")
            print("  uvicorn src.api.main:app --port 8000")
            return 1

        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(client, args.url, q, sem) for q in picked))
        wall = time.perf_counter() - t0

    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    lat = [r["s"] for r in ok]

    print(f"\n--- {len(ok)}/{len(results)} succeeded in {wall:.1f}s wall ---")
    if bad:
        from collections import Counter
        print("failures:", dict(Counter(r.get("err") for r in bad)))
    if not lat:
        return 1

    print(f"  min   {min(lat):7.2f}s")
    print(f"  P50   {percentile(lat, 50):7.2f}s")
    print(f"  P95   {percentile(lat, 95):7.2f}s")
    print(f"  P99   {percentile(lat, 99):7.2f}s")
    print(f"  max   {max(lat):7.2f}s")
    print(f"  mean  {statistics.fmean(lat):7.2f}s")
    print(f"  throughput {len(ok) / wall:.2f} req/s")

    stage_names = ("retrieve", "rerank", "generate")
    stages = {s: [r["stages"][s] for r in ok if s in (r.get("stages") or {})] for s in stage_names}
    print("\n  mean stage latency (server-side):")
    for s, vals in stages.items():
        if vals:
            print(f"    {s:<9} {statistics.fmean(vals):8.1f} ms  (n={len(vals)})")
    print(f"  refusals: {sum(1 for r in ok if r.get('refused'))}/{len(ok)}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--timeout", type=float, default=300.0)
    return asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
