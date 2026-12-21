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
_db.commit()


def record(team, question, source, model="", context_tokens_before=0,
           context_tokens_after=0, input_tokens=0, output_tokens=0, cost_usd=0.0):
    _db.execute(
        "INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?)",
        (time.time(), team, question, source, model, context_tokens_before,
         context_tokens_after, input_tokens, output_tokens, cost_usd),
    )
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


def by_team() -> list:
    return _db.execute(
        """SELECT team, COUNT(*), SUM(source = 'cache'), SUM(cost_usd)
           FROM requests GROUP BY team ORDER BY SUM(cost_usd) DESC"""
    ).fetchall()