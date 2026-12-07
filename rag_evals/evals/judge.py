"""LLM-as-judge with written rubrics and strict JSON output parsing."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel

from rag_evals.index.base import Hit
from rag_evals.llm.base import Completion, LLMProvider
from rag_evals.rag.pipeline import format_sources

CORRECTNESS_RUBRIC = """You are an impartial evaluator grading a RAG system's answer against a reference answer.

Rubric:
- "correct": All key facts, numbers, dates, and conditions in the reference answer are present and accurate in the candidate answer, with no contradicting errors. For unanswerable questions, the candidate clearly refuses to answer from insufficient context.
- "partially_correct": Some key facts from the reference answer are present, but important details, conditions, or numbers are missing or imprecise.
- "incorrect": The answer is factually wrong, contradicts the reference answer, misses the core point, or fabricates an answer to an unanswerable question.

Respond with ONLY valid JSON matching this exact schema:
{"label": "correct" | "partially_correct" | "incorrect", "reason": "<one concise sentence>"}"""

FAITHFULNESS_RUBRIC = """You are an impartial evaluator checking whether a candidate answer is faithfully supported by the retrieved sources.

Instructions:
1. Split the candidate answer into atomic factual claims (ignore pure refusal statements).
2. For each claim, mark "supported": true ONLY if the provided sources explicitly support that claim; otherwise false.
3. If the answer is a refusal stating insufficient context, return {"claims": [], "reason": "Refusal statement."}.

Respond with ONLY valid JSON matching this exact schema:
{"claims": [{"claim": "<text>", "supported": true | false}], "reason": "<one concise sentence>"}"""


class CorrectnessJudgment(BaseModel):
    label: Literal["correct", "partially_correct", "incorrect"]
    reason: str
    completion: Completion


class ClaimCheck(BaseModel):
    claim: str
    supported: bool


class FaithfulnessJudgment(BaseModel):
    claims: list[ClaimCheck]
    score: float
    reason: str
    completion: Completion


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_object(text: str) -> dict:
    """Extract and parse a JSON object from LLM output."""
    cleaned = text.strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


class LLMJudge:
    """LLM-as-judge for correctness and faithfulness."""

    def __init__(
        self,
        provider: LLMProvider,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens

    def judge_correctness(
        self,
        question: str,
        reference_answer: str,
        candidate_answer: str,
        item_type: str = "factual",
    ) -> CorrectnessJudgment:
        user_prompt = (
            f"Question type: {item_type}\n"
            f"Question: {question}\n\n"
            f"Reference answer:\n{reference_answer}\n\n"
            f"Candidate answer:\n{candidate_answer}\n\n"
            "Return JSON only."
        )
        completion = self.provider.generate(
            [
                {"role": "system", "content": CORRECTNESS_RUBRIC},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        parsed = _parse_json_object(completion.text)
        label = parsed.get("label", "incorrect")
        if label not in ("correct", "partially_correct", "incorrect"):
            label = "incorrect"
        reason = str(parsed.get("reason", "Could not parse judge output."))
        return CorrectnessJudgment(label=label, reason=reason, completion=completion)

    def judge_faithfulness(
        self,
        question: str,
        candidate_answer: str,
        hits: list[Hit],
    ) -> FaithfulnessJudgment:
        sources = format_sources(hits)
        user_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved sources:\n{sources}\n\n"
            f"Candidate answer:\n{candidate_answer}\n\n"
            "Return JSON only."
        )
        completion = self.provider.generate(
            [
                {"role": "system", "content": FAITHFULNESS_RUBRIC},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        parsed = _parse_json_object(completion.text)
        raw_claims = parsed.get("claims") or []
        claims: list[ClaimCheck] = []
        for c in raw_claims:
            if isinstance(c, dict) and "claim" in c:
                claims.append(
                    ClaimCheck(claim=str(c["claim"]), supported=bool(c.get("supported", False)))
                )
        score = sum(1 for c in claims if c.supported) / len(claims) if claims else 1.0
        reason = str(parsed.get("reason", ""))
        return FaithfulnessJudgment(
            claims=claims,
            score=round(score, 4),
            reason=reason,
            completion=completion,
        )
