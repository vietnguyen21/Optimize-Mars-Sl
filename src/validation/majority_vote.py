"""V0, V1 (U6 majority vote), V2 (U34 System-1 selection), and U5 seed helpers."""

import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple


def sampling_seed(line: int, sample_idx: int) -> int:
    """U5 per-sample seed: 42 + 1000 * line + sample_idx (line is 0-based original file line)."""
    if line < 0 or sample_idx < 0:
        raise ValueError("line and sample_idx must be non-negative")
    return 42 + 1000 * int(line) + int(sample_idx)


def _sqlite_readonly_uri(db_path: str) -> str:
    """Build a properly percent-escaped SQLite read-only file URI."""
    return f"{Path(os.path.abspath(db_path)).as_uri()}?mode=ro"


_DENIED_SQLITE_ACTIONS = frozenset({
    sqlite3.SQLITE_ATTACH,
    sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_INSERT,
    sqlite3.SQLITE_UPDATE,
    sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_CREATE_INDEX,
    sqlite3.SQLITE_CREATE_TRIGGER,
    sqlite3.SQLITE_CREATE_VIEW,
    sqlite3.SQLITE_CREATE_TEMP_TABLE,
    sqlite3.SQLITE_DROP_TABLE,
    sqlite3.SQLITE_DROP_INDEX,
    sqlite3.SQLITE_DROP_TRIGGER,
    sqlite3.SQLITE_DROP_VIEW,
    sqlite3.SQLITE_ALTER_TABLE,
    sqlite3.SQLITE_PRAGMA,
})


def _readonly_authorizer(
    action_code: int,
    arg1: Optional[str],
    arg2: Optional[str],
    db_name: Optional[str],
    trigger_name: Optional[str],
) -> int:
    if action_code in _DENIED_SQLITE_ACTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def execute_readonly_sqlite(
    sql: str,
    db_path: str,
    timeout_s: float = 30.0,
) -> Tuple[bool, Optional[List[Tuple[Any, ...]]], Optional[str]]:
    """
    Execute a SQL query on a read-only SQLite connection with a wall-clock timeout.
    Escapes the file URI and blocks ATTACH/write actions via SQLite authorizer.
    Returns (ok, rows, error_message). Empty result sets return (True, [], None).
    """
    clean_sql = (sql or "").strip()
    if not clean_sql:
        return False, None, "empty_sql"

    deadline = time.monotonic() + float(timeout_s)
    timed_out = False

    def _progress() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1
        return 0

    uri = _sqlite_readonly_uri(db_path)
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=timeout_s)) as conn:
            conn.set_authorizer(_readonly_authorizer)
            conn.set_progress_handler(_progress, 1000)
            try:
                rows = conn.execute(clean_sql).fetchall()
                return True, rows, None
            finally:
                conn.set_progress_handler(None, 0)
                conn.set_authorizer(None)
    except sqlite3.OperationalError as exc:
        if timed_out or "interrupted" in str(exc).lower():
            return False, None, "timeout"
        return False, None, str(exc)
    except Exception as exc:
        return False, None, str(exc)


def _extract_candidate(cand: Any, fallback_idx: int) -> Tuple[int, str]:
    if isinstance(cand, dict):
        idx = int(cand.get("sample_idx", cand.get("candidate_id", fallback_idx)))
        sql = str(cand.get("sql", ""))
    elif isinstance(cand, str):
        idx, sql = fallback_idx, cand
    else:
        idx = int(getattr(cand, "sample_idx", getattr(cand, "candidate_id", fallback_idx)))
        sql = str(getattr(cand, "sql", ""))
    return idx, sql


def select_v0(candidates: Sequence[Any]) -> Dict[str, Any]:
    """V0: K=1 greedy, no validator. Returns the single greedy candidate (smallest sample_idx)."""
    if not candidates:
        return {"selected_sql": "", "selected_sample_idx": None, "abstained": False}
    parsed = sorted((_extract_candidate(c, i) for i, c in enumerate(candidates)), key=lambda x: x[0])
    idx, sql = parsed[0]
    return {"selected_sql": sql, "selected_sample_idx": idx, "abstained": False}


def majority_vote_v1(
    candidates: Sequence[Any],
    db_path: str,
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """
    V1 majority vote (QUC U6):
      - Execute each candidate with 30 s timeout.
      - Group valid results by frozenset(rows); empty result set is valid.
      - Discard errored candidates; if all error, return selected_sql="" (wrong).
      - Break ties by the group containing the smallest sample_idx.
    """
    groups: Dict[FrozenSet[Tuple[Any, ...]], List[Tuple[int, str]]] = {}
    logs: List[Dict[str, Any]] = []

    for i, cand in enumerate(candidates):
        idx, sql = _extract_candidate(cand, i)
        ok, rows, err = execute_readonly_sqlite(sql, db_path, timeout_s=timeout_s)
        logs.append({
            "sample_idx": idx,
            "sql": sql,
            "exec_ok": ok,
            "n_rows": len(rows) if ok and rows is not None else None,
            "error": err,
        })
        if ok and rows is not None:
            key = frozenset(rows)
            groups.setdefault(key, []).append((idx, sql))

    if not groups:
        return {
            "selected_sql": "",
            "selected_sample_idx": None,
            "winning_votes": 0,
            "total_valid": 0,
            "abstained": False,
            "candidate_logs": logs,
        }

    # Sort each group by sample_idx ascending, then pick max votes and min sample_idx on ties.
    best_group = min(
        (sorted(members, key=lambda x: x[0]) for members in groups.values()),
        key=lambda members: (-len(members), members[0][0]),
    )
    winner_idx, winner_sql = best_group[0]
    total_valid = sum(len(m) for m in groups.values())
    return {
        "selected_sql": winner_sql,
        "selected_sample_idx": winner_idx,
        "winning_votes": len(best_group),
        "total_valid": total_valid,
        "abstained": False,
        "candidate_logs": logs,
    }


def select_v2(
    candidates: Sequence[Any],
    scores: Sequence[float],
    tau: float,
) -> Dict[str, Any]:
    """
    V2 System-1 selection (QUC U34):
      - Pick candidate with highest calibrated score (ties broken by smallest sample_idx).
      - Abstain if best_score < tau (score == tau is accepted).
    """
    if len(candidates) != len(scores):
        raise ValueError("candidates and scores must have the same length")
    if not candidates:
        return {"selected_sql": "", "selected_sample_idx": None, "confidence": 0.0, "abstained": True}

    scored = []
    for i, (cand, score) in enumerate(zip(candidates, scores)):
        idx, sql = _extract_candidate(cand, i)
        scored.append((idx, sql, float(score)))

    # Highest score first; smallest sample_idx breaks ties.
    best_idx, best_sql, best_score = min(scored, key=lambda x: (-x[2], x[0]))
    abstained = best_score < float(tau)
    return {
        "selected_sql": "" if abstained else best_sql,
        "selected_sample_idx": None if abstained else best_idx,
        "confidence": best_score,
        "abstained": abstained,
    }
