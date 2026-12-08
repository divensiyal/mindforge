"""Offline extractive reader: a stand-in for an LLM when no provider is configured.

It is NOT a language model. It can only copy text out of the context it is given,
which is enough to exercise the whole pipeline (and the demo) with no API key:
- no context (base model setup)  -> "I don't know"
- fill-in-the-blank question     -> finds the matching sentence and extracts the blank
- any other question             -> returns the context sentence with the most word overlap
"""

import re

from app.core.llm import LLMResponse

BLANK = "_____"
_WORD = re.compile(r"\w+")


def _blank_pattern(template: str) -> re.Pattern | None:
    if BLANK not in template:
        return None
    escaped = re.escape(template.strip().rstrip(".!?"))
    escaped = escaped.replace(re.escape(BLANK), r"(.+?)").replace(r"\ ", r"\s+")
    return re.compile(escaped, re.IGNORECASE)


class ExtractiveReader:
    name = "offline-extractive-reader"

    def chat(self, system: str, user: str) -> LLMResponse:
        if "Context:" not in user or "\n\nQuestion:" not in user:
            return LLMResponse(text="I don't know")
        context, question = user.split("\n\nQuestion:", 1)
        context = context.replace("Context:\n", "", 1)
        question = question.strip()

        template = question.split("Fill in the blank:", 1)[-1]
        pattern = _blank_pattern(template)
        if pattern:
            match = pattern.search(context)
            return LLMResponse(text=match.group(1).strip() if match else "I don't know")

        q = set(_WORD.findall(question.lower()))
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", context) if s.strip()]
        if not sentences:
            return LLMResponse(text="I don't know")
        best = max(sentences, key=lambda s: len(q & set(_WORD.findall(s.lower()))))
        return LLMResponse(text=best.strip())
