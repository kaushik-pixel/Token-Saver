import sqlite3
import time

_db = sqlite3.connect("ledger.db", check_same_thread=False)
_db.execute(
    """CREATE TABLE IF NOT EXISTS requests (
        ts REAL, team TEXT, question TEXT, source TEXT, model TEXT,
        context_tokens_before INTEGER, context_tokens_after INTEGER,
        input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL
    )"""
)
_db.execute("CREATE TABLE IF NOT EXISTS redactions (ts REAL, team TEXT, kind TEXT, items INTEGER)")
_db.execute("CREATE TABLE IF NOT EXISTS savings (ts REAL, team TEXT, baseline_tokens INTEGER, billed_tokens INTEGER)")
_db.commit()


def record(team, question, source, model="", context_tokens_before=0,
           context_tokens_after=0, input_tokens=0, output_tokens=0, cost_usd=0.0):
    _db.execute(
        "INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?)",
        (time.time(), team, question, source, model, context_tokens_before,
         context_tokens_after, input_tokens, output_tokens, cost_usd),
    )
    _db.commit()


def record_redactions(team, masked: dict) -> None:
    """Store how many items of each type were masked. The values are never stored."""
    for kind, items in masked.items():
        _db.execute("INSERT INTO redactions VALUES (?,?,?,?)", (time.time(), team, kind, items))
    _db.commit()


def record_saving(team, baseline_tokens: int, billed_tokens: int) -> None:
    """Store what the request would have used without Token Saver, and what it did use."""
    _db.execute("INSERT INTO savings VALUES (?,?,?,?)",
                (time.time(), team, baseline_tokens, billed_tokens))
    _db.commit()


def summary() -> dict:
    row = _db.execute(
        """SELECT COUNT(*),
                  COALESCE(SUM(source = 'cache'), 0),
                  COALESCE(SUM(context_tokens_before - context_tokens_after), 0),
                  COALESCE(SUM(input_tokens), 0),
                  COALESCE(SUM(output_tokens), 0),
                  COALESCE(SUM(cost_usd), 0)
           FROM requests"""
    ).fetchone()
    names = ["requests", "cache_hits", "tokens_removed_by_compression",
             "input_tokens", "output_tokens", "cost_usd"]
    return dict(zip(names, row))


def saving_totals() -> dict:
    baseline, billed = _db.execute(
        "SELECT COALESCE(SUM(baseline_tokens), 0), COALESCE(SUM(billed_tokens), 0) FROM savings"
    ).fetchone()
    return {"baseline_tokens": baseline, "billed_tokens": billed,
            "tokens_avoided": max(0, baseline - billed)}


def by_team() -> list:
    return _db.execute(
        """SELECT team, COUNT(*), SUM(source = 'cache'), SUM(cost_usd)
           FROM requests GROUP BY team ORDER BY SUM(cost_usd) DESC"""
    ).fetchall()


def redaction_totals() -> list:
    return _db.execute(
        "SELECT kind, SUM(items) FROM redactions GROUP BY kind ORDER BY kind"
    ).fetchall()


def recent(limit: int = 25) -> list:
    return _db.execute(
        """SELECT ts, team, question, source, model, input_tokens, output_tokens, cost_usd
           FROM requests ORDER BY ts DESC LIMIT ?""", (limit,)
    ).fetchall()


def reset() -> None:
    for table in ("requests", "redactions", "savings"):
        _db.execute(f"DELETE FROM {table}")
    _db.commit()
