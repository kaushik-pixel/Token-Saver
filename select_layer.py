"""Relevance step: send only the parts of a long document that match the question."""
import hashlib
import re

import numpy as np

import cache_layer
import config

# Requests that need the whole document, not a few matching parts.
WHOLE_DOCUMENT_WORDS = (
    "summarise", "summarize", "summary", "overview", "whole document", "entire document",
    "everything", "list all", "list every", "translate", "rewrite", "proofread", "outline",
)

_vectors = {}   # one vector per part, remembered so a document is only processed once


def split_parts(context: str, max_words: int = 120) -> list:
    """Split a document into paragraphs, cutting very long paragraphs at sentence ends."""
    parts = []
    for block in re.split(r"\n\s*\n", context):
        block = block.strip()
        if not block:
            continue
        if len(block.split()) <= max_words:
            parts.append(block)
            continue
        current = []
        for sentence in re.split(r"(?<=[.!?])\s+", block):
            current.append(sentence)
            if len(" ".join(current).split()) >= max_words:
                parts.append(" ".join(current))
                current = []
        if current:
            parts.append(" ".join(current))
    return parts


def _vector(text: str):
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if key not in _vectors:
        if len(_vectors) > 5000:
            _vectors.clear()
        _vectors[key] = cache_layer._embed(text)
    return _vectors[key]


def choose(question: str, context: str, top_k=None, min_words=None) -> dict:
    """Keep the parts of the document closest in meaning to the question.

    The document comes back unchanged when it is short, has few parts, or when the
    request needs all of it.
    """
    top_k = max(1, config.SELECT_TOP_K if top_k is None else int(top_k))
    min_words = config.SELECT_MIN_WORDS if min_words is None else int(min_words)
    result = {"text": context, "selected": False, "reason": "", "parts": [], "kept": 0, "total": 0}

    words = len(context.split())
    if not words:
        result["reason"] = "no context"
        return result
    if words < min_words:
        result["reason"] = f"{words} words is under the {min_words}-word minimum"
        return result
    lowered = question.lower()
    whole = next((word for word in WHOLE_DOCUMENT_WORDS if word in lowered), None)
    if whole:
        result["reason"] = f"the request ('{whole}') needs the whole document"
        return result
    parts = split_parts(context)
    result["total"] = len(parts)
    if len(parts) <= top_k:
        result["reason"] = f"the document has only {len(parts)} parts"
        return result

    query = cache_layer._embed(question)
    scores = [float(np.dot(query, _vector(part))) for part in parts]
    keep = set(sorted(range(len(parts)), key=lambda index: scores[index], reverse=True)[:top_k])
    result.update(
        text="\n\n".join(parts[index] for index in sorted(keep)),   # original order is kept
        selected=True,
        kept=len(keep),
        reason=f"kept the {len(keep)} parts closest in meaning to the question, out of {len(parts)}",
        parts=[{"Part": index + 1, "Similarity": round(scores[index], 3),
                "Kept": "yes" if index in keep else "no", "Starts with": parts[index][:90]}
               for index in range(len(parts))],
    )
    return result
