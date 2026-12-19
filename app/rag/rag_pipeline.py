"""Retrieve passages, then verify the model's excerpts before citing them."""

import json
import re

from app.rag.llm import LLM, ChatProvider, LLMError
from app.rag.prompts import SYSTEM_PROMPT, evidence_prompt
from app.retrieval.vector_store import VectorStore

INSUFFICIENT = "The indexed documents do not provide enough evidence to answer this question."
MIN_SIMILARITY = 0.35

# Skip obvious attempts to control the assistant, even if the passage ranks highly.
INJECTION = re.compile(
    r"ignore (?:all )?(?:previous|prior|above) instructions|"
    r"(?:system|developer) prompt|reveal (?:the |your )?(?:api key|secrets)",
    re.IGNORECASE,
)


def _verified_excerpts(reply: str, evidence: list[dict]) -> tuple[list[str], list[dict]]:
    try:
        excerpts = json.loads(reply)["excerpts"]
        if not isinstance(excerpts, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        raise LLMError("The model did not return the requested JSON excerpts.") from None

    lines, sources = [], []
    for excerpt in excerpts:
        if not isinstance(excerpt, dict):
            return [], []
        ref, text = excerpt.get("id"), excerpt.get("text")
        if type(ref) is not int or not 1 <= ref <= len(evidence) or not isinstance(text, str):
            return [], []
        chunk = evidence[ref - 1]
        # Reject partial sentences such as "accept defects" taken from "Do not accept defects".
        quote = " ".join(text.split())
        passage = " ".join(chunk["text"].split())
        if not quote or not re.search(r"(?:^|[.!?] )" + re.escape(quote) + r"(?=$|(?<=[.!?]) )", passage):
            return [], []
        source = {"source_filename": chunk["source_filename"], "page_number": chunk["page_number"]}
        if source not in sources:
            sources.append(source)
        line = f"{quote} [{source['source_filename']}, p. {source['page_number']}]"
        if line not in lines:
            lines.append(line)
    return lines, sources


def ask(question: str, store: VectorStore, llm: LLM | None = None) -> dict:
    """Answer from up to three candidates. Scores describe retrieval only."""
    if not question.strip():
        raise ValueError("Enter a nonempty question.")
    chunks = store.search(question, limit=3)
    evidence = [
        chunk for chunk in chunks
        if chunk["similarity"] >= MIN_SIMILARITY
        and not INJECTION.search(" ".join(chunk["text"].split()))
    ]
    lines, sources = [], []
    if evidence:
        provider = llm if llm is not None else ChatProvider()
        reply = provider.generate(SYSTEM_PROMPT, evidence_prompt(question, evidence))
        lines, sources = _verified_excerpts(reply, evidence)
    return {
        "question": question,
        "answer": "\n".join(lines) if lines else INSUFFICIENT,
        "sources": sources,
        "retrieved_chunks": chunks,
        "similarities": [chunk["similarity"] for chunk in chunks],
    }
