"""Live progress view for scripts/run_10k_pipeline.sh.

    python scripts/pipeline_status.py --log <pipeline log>            # refresh every 5 s
    python scripts/pipeline_status.py --log <pipeline log> --once     # print once

Why a separate script: the pipeline runs unattended for hours and its log is a
wall of tqdm redraws. This reads that log (plus the background embedding log)
and shows one line per step: done / running (with a progress bar) / pending,
and a rough time-remaining estimate. It only READS files, so it is safe to run
while the pipeline is going.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

RUN = Path("data/runs/enterprise_rag_10k")

# (step number, label, estimated minutes from measured rates on this laptop).
# Estimates are only used for steps that have not started; a running step uses
# tqdm's own ETA, which is based on its real speed.
STEPS = [
    ("3", "MiniLM rerank (500 q)", 6),
    ("4", "Retrieval report", 1),
    ("5", "Calibrate refusal threshold (100 dev q)", 4),
    # Step 6 (bge-base embedding comparison) was dropped for the first prototype:
    # it competed with the LLM for memory and is not needed for the core results.
    # ~100 s/question measured on an M3 running alone: ~50 s of that is qwen2.5:7b
    # reading the ~3,200-token prompt (~60-70 tokens/s), the rest is writing + the judge.
    ("7a", "Generation eval: dense_only (60 q)", 100),
    ("7b", "Generation eval: hybrid_rerank (60 q)", 100),
    ("8", "Latency test (20 requests)", 13),
]

# A tqdm redraw looks like: "scoring:  20%|██  | 20/100 [00:37<01:50,  1.38s/q]"
TQDM = re.compile(r"(?P<desc>[\w:\-]+):\s+\d+%\|.*?\|\s*(?P<n>\d+)/(?P<total>\d+)\s*\[(?P<el>[\d:]+)<(?P<eta>[\d:?]+)")
HEADER = re.compile(r"^=== \[(?P<t>[\d:]+)\] (?P<step>\S+)")


def lines_of(path: Path) -> list[str]:
    """tqdm redraws with '\\r', so split on both '\\r' and '\\n' to get every redraw."""
    if not path.exists():
        return []
    return [l for l in re.split(r"[\r\n]", path.read_text(errors="replace")) if l.strip()]


def last_tqdm(lines: list[str], desc_prefix: str) -> re.Match | None:
    for l in reversed(lines):
        m = TQDM.search(l)
        if m and m.group("desc").startswith(desc_prefix):
            return m
    return None


def hms_to_min(s: str) -> float:
    if "?" in s:
        return 0.0
    parts = [int(p) for p in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    return h * 60 + m + sec / 60


def bar(n: int, total: int, width: int = 24) -> str:
    filled = int(width * n / total) if total else 0
    return "█" * filled + "·" * (width - filled)


def embed_alive() -> bool:
    """Is the bge-base embedding process still running? (pgrep exits 0 if it finds one.)"""
    return subprocess.run(["pgrep", "-f", "embedding_compare embed"], capture_output=True).returncode == 0


def status(log: Path) -> str:
    main = lines_of(log)
    emb = lines_of(RUN / "embed_bge-base.log")
    headers = [HEADER.match(l) for l in main]
    started = {m.group("step"): m.group("t") for m in headers if m}
    text = "\n".join(main)

    # Which steps are done is decided from the files/log markers each step leaves behind,
    # not from guessing - so a crash shows up as "running" forever plus an error line.
    done = {
        "3": "4/8" in started,
        "4": (RUN / "report.md").exists(),
        "5": "calibrated RERANK_SCORE_THRESHOLD" in text,
        "6": (RUN / "emb_bge-base.npy").exists(),
        "7a": last_tqdm(main, "hybrid_rerank") is not None or (RUN / "generation_eval.md").exists(),
        "7b": (RUN / "generation_eval.md").exists(),
        "6r": (RUN / "embedding_comparison.md").exists(),
        "8": (RUN / "latency.txt").exists() and "done -" in text,
    }
    # The tqdm description each running step prints, and which log it is in.
    probe = {
        "3": (main, "rerank:minilm"), "5": (main, "scoring"), "6": (emb, "embed:bge-base"),
        "7a": (main, "dense_only"), "7b": (main, "hybrid_rerank"),
    }
    is_running = {
        "3": "3/8" in started, "4": "4/8" in started, "5": "5/8" in started, "6": "6/8" in started,
        "7a": "7/8" in started, "7b": last_tqdm(main, "hybrid_rerank") is not None,
        "6r": "waiting" in started, "8": "8/8" in started,
    }

    out = [f"10K pipeline status  ({datetime.now():%H:%M:%S})", ""]
    remaining = 0.0
    bg_remaining = 0.0  # step 6 runs in parallel with 7a/7b, so don't add it to the total
    for key, label, est in STEPS:
        if done[key]:
            out.append(f"  [done]    {label}")
            continue
        m = last_tqdm(*probe[key]) if key in probe else None
        if key == "6" and is_running[key] and not embed_alive():
            # Started, not finished, and no process: it was stopped (it competed with
            # the LLM for memory) and is re-run on its own after generation.
            out.append(f"  [stopped] {label}  - re-runs after generation (~{est} min)")
            remaining += est
            continue
        if is_running[key] and m:
            n, total = int(m.group("n")), int(m.group("total"))
            eta = hms_to_min(m.group("eta"))
            out.append(f"  [running] {label}\n            {bar(n, total)} {n}/{total}  "
                       f"elapsed {m.group('el')}  left ~{m.group('eta')}")
        elif is_running[key]:
            eta = est
            out.append(f"  [running] {label}  (no progress bar yet)")
        else:
            eta = est
            out.append(f"  [pending] {label}  (~{est} min)")
        if key == "6":
            bg_remaining = eta
        else:
            remaining += eta

    total_left = max(remaining, bg_remaining)
    out += ["", f"  Estimated time left: ~{int(total_left // 60)} h {int(total_left % 60)} min"
                "   (rough: LLM answer time varies a lot)"]

    errors = [l for l in main + emb if re.search(r"Traceback|Error|refusing", l)]
    if errors:
        out += ["", "  !! ERROR in logs:", "     " + errors[-1][:150]]
    if "done -" in text:
        out += ["", "  ALL STEPS FINISHED."]
    return "\n".join(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", type=Path, required=True, help="the file the pipeline's output is redirected to")
    p.add_argument("--once", action="store_true", help="print once and exit")
    p.add_argument("--every", type=float, default=5.0, help="refresh interval in seconds")
    a = p.parse_args()
    os.chdir(Path(__file__).resolve().parent.parent)  # paths above are relative to the project root
    while True:
        s = status(a.log)
        if a.once:
            print(s)
            break
        print("\033[2J\033[H" + s + "\n\n  (Ctrl+C to quit - the pipeline keeps running)", flush=True)
        if "ALL STEPS FINISHED" in s:
            break
        time.sleep(a.every)
