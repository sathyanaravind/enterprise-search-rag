"""LLM-as-a-judge scoring, run against the same local Ollama model.

Why two separate axes:
  * correctness  - is what the answer says actually right (and not invented)?
  * completeness - does it cover the facts the gold answer requires?
An answer can be perfectly correct and still useless because it covered one of
four required facts, so a single score would hide the interesting failure.
Overall = correctness * completeness, which punishes being wrong *or* thin.
"""

from __future__ import annotations

import json
import re

from src.config import settings

JUDGE_SYSTEM = """You are a strict evaluator of answers from a retrieval system. \
You score an answer against a gold answer and a list of required facts.

Return ONLY a JSON object, no other text:
{"correctness": <0.0-1.0>, "completeness": <0.0-1.0>, "reason": "<one sentence>"}

correctness  = is every claim in the answer supported by the gold answer / required
               facts? 1.0 = all claims right; 0.0 = contradicts the gold answer or
               invents facts. Citation ids are not claims; ignore them.
completeness = what fraction of the required facts does the answer actually state?
               1.0 = all of them; 0.0 = none.
"""

# The refusal rule depends on whether the question CAN be answered, and that is a
# property of the question, not of the answer. Baking the unanswerable rule into
# one shared prompt let the judge award 1.0/1.0 to a refusal of an *answerable*
# question (qst_0249), which handed the gated pipeline a free perfect score for
# its own false refusal - the exact failure the false-refusal metric exists to
# catch. These two rules are mutually exclusive and exactly one is appended.
RULE_UNANSWERABLE = """

This question is UNANSWERABLE from the documents. The gold answer requires the \
responder to say so. Saying "I could not find this information" is then fully \
CORRECT and fully COMPLETE (1.0 / 1.0). Confidently answering it anyway is 0.0 / 0.0, \
and so is hedging first and then answering it anyway."""

RULE_ANSWERABLE = """

This question IS answerable from the documents. Declining to answer it is therefore \
a failure, not a safe choice: score any refusal, non-answer or "I could not find \
this information" 0.0 / 0.0, however well phrased. Score a real attempt on its \
merits against the required facts."""

JUDGE_USER = """Question: {question}

Gold answer: {gold_answer}

Required facts:
{facts}

Answer to score:
{answer}

JSON:"""


def _parse(raw: str) -> dict:
    """Pull the JSON object out of the model's reply, tolerating stray prose."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"correctness": 0.0, "completeness": 0.0, "reason": f"unparseable: {raw[:80]}"}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"correctness": 0.0, "completeness": 0.0, "reason": f"bad json: {raw[:80]}"}

    def clamp(key: str) -> float:
        try:
            return max(0.0, min(1.0, float(data.get(key, 0.0))))
        except (TypeError, ValueError):
            return 0.0

    return {
        "correctness": clamp("correctness"),
        "completeness": clamp("completeness"),
        "reason": str(data.get("reason", ""))[:200],
    }


def judge_answer(
    question: str,
    gold_answer: str,
    answer_facts: list[str],
    answer: str,
    unanswerable: bool = False,
) -> dict:
    from openai import OpenAI

    if not (answer or "").strip():
        return {"correctness": 0.0, "completeness": 0.0, "overall": 0.0, "reason": "empty answer"}

    client = OpenAI(
        base_url=settings.ollama_base_url,
        api_key=settings.ollama_api_key,
        timeout=settings.llm_timeout_s,
    )
    facts = "\n".join(f"- {f}" for f in (answer_facts or [])) or "- (none listed)"
    system = JUDGE_SYSTEM + (RULE_UNANSWERABLE if unanswerable else RULE_ANSWERABLE)
    try:
        resp = client.chat.completions.create(
            model=settings.judge_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": JUDGE_USER.format(
                    question=question, gold_answer=gold_answer, facts=facts, answer=answer
                )},
            ],
        )
        scored = _parse(resp.choices[0].message.content or "")
    except Exception as exc:  # noqa: BLE001 - a judge failure must not kill the run
        # Include "overall": aggregate() reads it for every row, and a missing key
        # here used to crash the run at the END of a mode, losing every answer.
        return {"correctness": 0.0, "completeness": 0.0, "overall": 0.0,
                "reason": f"judge error: {type(exc).__name__}"}

    scored["overall"] = round(scored["correctness"] * scored["completeness"], 4)
    return scored
