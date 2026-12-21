"""Regression test for _looks_like_refusal.

    python scripts/test_refusal_detection.py

Why this exists: the refusal detector used to be a substring search over the
whole answer, and it scored a 1,110-character answer that confidently invented
Finance GL codes as a *correct refusal*, because the words "not specified in"
appeared in a hedge 700 characters in. That single false positive reported the
gated pipeline's refusal accuracy as 100% when it was really 0%. The cases
below are the real answers that exposed it, plus the edge cases the fix has to
keep getting right.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.run_eval import _looks_like_refusal  # noqa: E402
from src.graph.prompts import REFUSAL_MESSAGE  # noqa: E402

# (answer, expected, label)
CASES: list[tuple[str, bool, str]] = [
    (REFUSAL_MESSAGE, True, "the gate's own fixed refusal string"),
    ("", False, "empty answer"),
    ("   \n  ", False, "whitespace-only answer"),

    # --- the bug: a hedge that then answers anyway (qst_0484, hybrid_rerank) ---
    ("The complete mapping of `billing_tag` is not explicitly provided in the given "
     "context. However, based on the information available, we can infer that the "
     "billing_tag maps to CC-4103 (Events - Logistics) [dsid_c76209f6].",
     False, "hedge, pivot, then answers anyway"),

    # --- genuine baseline refusals: the decline IS the answer (qst_0484/0191, dense_only) ---
    ("The provided context does not contain specific information about the complete "
     "mapping of `billing_tag`, nor does it specify where this mapping source-of-truth "
     "is maintained. Therefore, I cannot provide a complete answer based solely on the "
     "given documents [dsid_ccaf6266, dsid_dc8da53a].",
     True, "declines and stops, even though it lists the docs it looked at"),
    ("The context provided does not contain specific information about a surge in vector "
     "writes in March. Therefore, I cannot provide a technical cause for the symptoms "
     "based on the given documents [dsid_e8456194].",
     True, "declines and stops, with a trailing citation list"),

    # --- answers that merely mention a gap in passing ---
    ("The limit is 30s [dsid_a]. Note the retry count is not specified in the docs.",
     False, "states a fact, then notes a gap - an answer, not a refusal"),
    ("The p95 target is 0.5s for short prompts [dsid_a].",
     False, "a decimal must not be read as a sentence boundary"),

    # --- clean declines in various shapes ---
    ("The context does not contain this information.", True, "short clean decline"),
    ("I could not find information in the indexed documents.\nNothing was relevant.",
     True, "newline-separated decline"),
    ("No information about the rollback window appears in these documents.",
     True, "decline led by the cue"),
]


def main() -> int:
    failures = 0
    for answer, expected, label in CASES:
        got = _looks_like_refusal(answer)
        ok = got == expected
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} expected={str(expected):<5} got={str(got):<5} {label}")

    print(f"\n{len(CASES) - failures}/{len(CASES)} passed")
    if failures:
        print(f"{failures} FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
