"""A small semantic cache that shows its working.

Each saved question is stored with a list of numbers (an embedding) that captures
its meaning. A new question is compared with every saved one in the same scope.
If the closest is similar enough, its answer is reused and no model is called.
"""
import sqlite3
import time

import numpy as np

import config

_db = sqlite3.connect("cache.db", check_same_thread=False)
_db.execute(
    "CREATE TABLE IF NOT EXISTS answers "
    "(scope TEXT, question TEXT, answer TEXT, vector BLOB, created REAL)"
)
_db.commit()

_embedder = None   # the embedding model, loaded on first use


def _embed(text: str) -> np.ndarray:
    """Turn text into a unit-length list of numbers. Runs on this machine."""
    global _embedder
    if _embedder is None:
        from gptcache.embedding import Onnx
        _embedder = Onnx()
    vector = np.asarray(_embedder.to_embeddings(text), dtype="float32").ravel()
    length = float(np.linalg.norm(vector))
    return vector / length if length else vector


def find(question: str, scope: str = "general", threshold=None) -> dict:
    """Look for a saved question with the same meaning. Always reports the closest match."""
    threshold = config.CACHE_SIMILARITY if threshold is None else float(threshold)
    rows = _db.execute(
        "SELECT question, answer, vector FROM answers WHERE scope = ?", (scope,)
    ).fetchall()
    result = {"hit": False, "answer": None, "matched_question": "", "similarity": 0.0,
              "threshold": threshold, "entries": len(rows)}
    if not rows:
        return result

    query = _embed(question)
    best_score, best = -1.0, None
    for saved_question, saved_answer, blob in rows:
        saved = np.frombuffer(blob, dtype="float32")
        if saved.shape != query.shape:
            continue   # saved with a different embedding model
        score = float(np.dot(query, saved))
        if score > best_score:
            best_score, best = score, (saved_question, saved_answer)
    if best is None:
        return result

    result["similarity"] = round(best_score, 4)
    result["matched_question"] = best[0]
    if best_score >= threshold:
        result["hit"] = True
        result["answer"] = best[1]
    return result


def lookup(question: str, scope: str = "general"):
    """Return a saved answer, or None when nothing similar enough is stored."""
    found = find(question, scope)
    return found["answer"] if found["hit"] else None


def store(question: str, answer: str, scope: str = "general") -> None:
    _db.execute("DELETE FROM answers WHERE scope = ? AND question = ?", (scope, question))
    _db.execute(
        "INSERT INTO answers VALUES (?,?,?,?,?)",
        (scope, question, answer, _embed(question).tobytes(), time.time()),
    )
    _db.commit()


def size() -> int:
    return _db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]


def clear() -> None:
    _db.execute("DELETE FROM answers")
    _db.commit()
