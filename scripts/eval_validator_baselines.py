"""Evaluate V1 (reusing majority_vote_v1), first candidate, and cal-A-only System-1 / V0 baselines.

--split bird_dev runs only from the S5.4 cell of notebooks/05_end_to_end_evaluation.ipynb, with --split-file
test.jsonl and --train-data; V0/V1 only, never System-1."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.training.runtime import resolve_db
from src.validation.majority_vote import majority_vote_v1, select_v0, select_v2

V0F_EXPECTED_N = {"cal_a": 300, "cal_b": 353, "bird_dev": 1534}  # questions of one frozen V0 predictions.jsonl
V0F_K = 4  # samples per question; sample_idx is exactly 0..3


def read_jsonl_lf(path: str) -> List[Dict[str, Any]]:
    """Read UTF-8 JSONL splitting strictly on LF (CONTRACTS §1); reject blank middle lines."""
    raw = Path(path).read_bytes()
    if not raw:
        return []
    parts = raw.split(b"\n")
    if parts and parts[-1] == b"":
        parts = parts[:-1]
    rows: List[Dict[str, Any]] = []
    for idx, line in enumerate(parts):
        if not line:
            raise ValueError(f"Blank middle line at index {idx} in {path}")
        rows.append(json.loads(line.decode("utf-8")))
    return rows


def write_jsonl_lf(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _parse_bool_flag(val: Any, field_name: str, context: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    raise ValueError(f"{context}: field {field_name!r} must be bool or 0/1 int, got {val!r}")


def _parse_int_id(val: Any, field_name: str, context: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        if isinstance(val, str) and val.isdigit():
            return int(val)
        raise ValueError(f"{context}: field {field_name!r} must be an integer, got {val!r}")
    return int(val)


def load_split_map(split_file: str, split_name: str) -> List[Tuple[str, str]]:
    """Build ordered (question_id, db_id) list from raw split JSONL using LF-only line indices."""
    if split_name == "bird_dev":  # S5.4 gate, 1,534 rows, 11 DBs, ids test:<line> as in eval_generator_only.py
        from scripts.generate_candidates import load_input
        return [(r["question_id"], r["db_id"]) for r in load_input("bird_dev", split_file)]
    prefix = "retrieval_dev" if split_name == "cal_a" else "cal_b"
    rows = read_jsonl_lf(split_file)
    result: List[Tuple[str, str]] = []
    for i, row in enumerate(rows):
        db_id = row.get("db_id")
        if not isinstance(db_id, str) or not db_id.strip():
            raise ValueError(f"{split_file} row {i} missing valid db_id")
        qid = f"{prefix}:{i}"
        result.append((qid, db_id))
    return result


def validate_and_group_candidates(
    candidate_records: Sequence[Dict[str, Any]],
    expected_split: str,
) -> Dict[str, Tuple[str, List[Dict[str, Any]]]]:
    """
    QA-T62-06: reject duplicate (question_id, sample_idx) pairs (raising ValueError) while preserving
    different sample_idx entries even when their SQL strings are identical.
    Also enforces split match and consistent db_id per question_id.
    """
    if not candidate_records:
        raise ValueError("candidates list must be nonempty")

    seen_keys = set()
    grouped: Dict[str, Tuple[str, List[Dict[str, Any]]]] = {}

    for i, row in enumerate(candidate_records):
        ctx = f"candidates row {i}"
        qid = row.get("question_id")
        db_id = row.get("db_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"{ctx}: missing valid 'question_id'")
        if not isinstance(db_id, str) or not db_id.strip():
            raise ValueError(f"{ctx}: missing valid 'db_id'")
        if "split" in row and row["split"] != expected_split:
            raise ValueError(f"{ctx}: expected split={expected_split!r}, got {row['split']!r}")
        if "sample_idx" not in row:
            raise ValueError(f"{ctx}: missing required field 'sample_idx'")
        s_idx = _parse_int_id(row["sample_idx"], "sample_idx", ctx)
        if "sql" not in row or not isinstance(row["sql"], str):
            raise ValueError(f"{ctx}: missing string field 'sql'")
        if "exec_match" not in row:
            raise ValueError(f"{ctx}: missing required field 'exec_match'")
        exec_match = _parse_bool_flag(row["exec_match"], "exec_match", ctx)

        key = (qid, s_idx)
        if key in seen_keys:
            raise ValueError(
                f"Duplicate candidate key (question_id={qid!r}, sample_idx={s_idx}) in {expected_split}"
            )
        seen_keys.add(key)

        norm_row = dict(row, sample_idx=s_idx, exec_match=exec_match)
        if qid not in grouped:
            grouped[qid] = (db_id, [norm_row])
        else:
            prev_db, items = grouped[qid]
            if prev_db != db_id:
                raise ValueError(
                    f"Conflicting db_id for {qid!r}: {prev_db!r} vs {db_id!r}"
                )
            items.append(norm_row)

    for qid in grouped:
        db_id, items = grouped[qid]
        grouped[qid] = (db_id, sorted(items, key=lambda r: r["sample_idx"]))
    return grouped


def resolve_question_order(
    grouped: Dict[str, Tuple[str, List[Dict[str, Any]]]],
    total_questions: int,
    split_map: Optional[Sequence[Tuple[str, str]]] = None,
) -> Tuple[List[Tuple[str, str]], int, int]:
    """
    QA-T62-07: keep denominator n = total_questions and track n_present distinctly.
    Raises ValueError if n < n_present or if candidates disagree with split_map.
    """
    n_present = len(grouped)
    if total_questions <= 0:
        raise ValueError(f"total_questions must be positive, got {total_questions}")
    if total_questions < n_present:
        raise ValueError(
            f"total_questions ({total_questions}) < n_present ({n_present})"
        )

    if split_map is not None:
        if len(split_map) != total_questions:
            raise ValueError(
                f"split_file has {len(split_map)} questions, expected total_questions={total_questions}"
            )
        split_dict = dict(split_map)
        for qid, (db_id, _) in grouped.items():
            if qid not in split_dict:
                raise ValueError(f"Candidate question_id {qid!r} not found in split_file")
            if split_dict[qid] != db_id:
                raise ValueError(
                    f"db_id mismatch for {qid!r}: candidates={db_id!r} vs split_file={split_dict[qid]!r}"
                )
        return list(split_map), total_questions, n_present

    ordered = [(qid, grouped[qid][0]) for qid in sorted(grouped.keys())]
    return ordered, total_questions, n_present


def evaluate_v1_and_first_candidate(
    grouped: Dict[str, Tuple[str, List[Dict[str, Any]]]],
    question_order: Sequence[Tuple[str, str]],
    db_dir: str,
    total_questions: int,
    timeout_s: float = 30.0,
    progress_every: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Reuse majority_vote_v1 and select_v0 from src/validation/majority_vote.py.
    Questions missing from candidates count as incorrect (sample_idx=None, ex=False).
    """
    if not db_dir or not os.path.isdir(db_dir):
        raise ValueError(f"db_dir must point to an existing directory, got {db_dir!r}")

    v1_rows: List[Dict[str, Any]] = []
    first_rows: List[Dict[str, Any]] = []

    for pos, (qid, db_id) in enumerate(question_order, 1):
        if qid not in grouped:
            v1_rows.append({
                "question_id": qid, "db_id": db_id, "sample_idx": None,
                "ex": False, "present": False, "winning_votes": 0, "total_valid": 0,
            })
            first_rows.append({
                "question_id": qid, "db_id": db_id, "sample_idx": None,
                "ex": False, "present": False,
            })
            continue

        _, cands = grouped[qid]
        cand_by_idx = {c["sample_idx"]: c for c in cands}

        try:
            db_path = resolve_db(db_dir, db_id)
        except FileNotFoundError as exc:
            raise ValueError(f"SQLite database missing for db_id={db_id!r} under {db_dir!r}") from exc

        res_v1 = majority_vote_v1(cands, db_path, timeout_s=timeout_s)
        sel_idx_v1 = res_v1["selected_sample_idx"]
        ex_v1 = False if sel_idx_v1 is None else bool(cand_by_idx[sel_idx_v1]["exec_match"])
        v1_rows.append({
            "question_id": qid,
            "db_id": db_id,
            "sample_idx": sel_idx_v1,
            "ex": ex_v1,
            "present": True,
            "winning_votes": int(res_v1["winning_votes"]),
            "total_valid": int(res_v1["total_valid"]),
        })

        res_first = select_v0(cands)
        sel_idx_first = res_first["selected_sample_idx"]
        ex_first = False if sel_idx_first is None else bool(cand_by_idx[sel_idx_first]["exec_match"])
        first_rows.append({
            "question_id": qid,
            "db_id": db_id,
            "sample_idx": sel_idx_first,
            "ex": ex_first,
            "present": True,
        })

        if progress_every and pos % progress_every == 0:
            print(f"  [V1] processed {pos}/{len(question_order)} present/ordered questions", flush=True)

    # Pad any trailing missing questions if split_file was not provided
    missing_count = total_questions - len(v1_rows)
    for k in range(missing_count):
        v1_rows.append({
            "question_id": f"__missing__:{k}", "db_id": "", "sample_idx": None,
            "ex": False, "present": False, "winning_votes": 0, "total_valid": 0,
        })
        first_rows.append({
            "question_id": f"__missing__:{k}", "db_id": "", "sample_idx": None,
            "ex": False, "present": False,
        })

    return v1_rows, first_rows


def evaluate_system1_from_logits(
    grouped: Dict[str, Tuple[str, List[Dict[str, Any]]]],
    question_order: Sequence[Tuple[str, str]],
    logit_records: Sequence[Dict[str, Any]],
    total_questions: int,
) -> List[Dict[str, Any]]:
    """
    Select highest raw_logit candidate per question on cal-A using select_v2(tau=-inf).
    Strictly rejects non-cal_a records, duplicate (question_id, sample_idx), NaN/Inf logits,
    and label vs exec_match mismatches.
    """
    seen_keys = set()
    by_q: Dict[str, List[Tuple[Dict[str, Any], float]]] = {}

    for i, row in enumerate(logit_records):
        ctx = f"system1_logits row {i}"
        if row.get("split") != "cal_a":
            raise ValueError(f"{ctx}: System-1 scoring only allowed on split='cal_a', got {row.get('split')!r}")
        qid = row.get("question_id")
        db_id = row.get("db_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"{ctx}: missing valid 'question_id'")
        s_idx = _parse_int_id(row.get("sample_idx"), "sample_idx", ctx)
        val = row.get("raw_logit")
        if val is None or isinstance(val, bool):
            raise ValueError(f"{ctx}: invalid raw_logit {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{ctx}: non-finite raw_logit {val!r}")

        key = (qid, s_idx)
        if key in seen_keys:
            raise ValueError(f"Duplicate System-1 logit key (question_id={qid!r}, sample_idx={s_idx})")
        seen_keys.add(key)

        if qid not in grouped:
            raise ValueError(f"{ctx}: question_id {qid!r} missing from candidates_cal_a")
        cand_db, cands = grouped[qid]
        if db_id is not None and db_id != cand_db:
            raise ValueError(f"{ctx}: db_id mismatch for {qid!r}: {db_id!r} vs {cand_db!r}")
        cand_by_idx = {c["sample_idx"]: c for c in cands}
        if s_idx not in cand_by_idx:
            raise ValueError(f"{ctx}: (question_id={qid!r}, sample_idx={s_idx}) not in candidates_cal_a")
        if "label" in row and row["label"] is not None:
            lbl = _parse_bool_flag(row["label"], "label", ctx)
            if lbl != bool(cand_by_idx[s_idx]["exec_match"]):
                raise ValueError(
                    f"{ctx}: label ({lbl}) disagrees with exec_match ({cand_by_idx[s_idx]['exec_match']})"
                )

        by_q.setdefault(qid, []).append((cand_by_idx[s_idx], fval))

    out_rows: List[Dict[str, Any]] = []
    for qid, db_id in question_order:
        items = by_q.get(qid, [])
        if not items:
            out_rows.append({
                "question_id": qid, "db_id": db_id, "sample_idx": None,
                "ex": False, "present": qid in grouped, "raw_logit": None,
            })
            continue
        cands_q = [c for c, _ in items]
        scores_q = [s for _, s in items]
        res = select_v2(cands_q, scores_q, tau=float("-inf"))
        sel_idx = res["selected_sample_idx"]
        cand_map = {c["sample_idx"]: c for c in cands_q}
        ex = False if sel_idx is None else bool(cand_map[sel_idx]["exec_match"])
        out_rows.append({
            "question_id": qid,
            "db_id": db_id,
            "sample_idx": sel_idx,
            "ex": ex,
            "present": True,
            "raw_logit": float(res["confidence"]),
        })

    for k in range(total_questions - len(out_rows)):
        out_rows.append({
            "question_id": f"__missing__:{k}", "db_id": "", "sample_idx": None,
            "ex": False, "present": False, "raw_logit": None,
        })
    return out_rows


def mcnemar_exact_two_sided(a: Sequence[int], b: Sequence[int]) -> Tuple[int, int, float]:
    """Exact two-sided McNemar test using binomial tail (unadjusted p-value)."""
    if len(a) != len(b):
        raise ValueError("Paired sequences must have equal length")
    b_only_a = 0
    c_only_b = 0
    for x, y in zip(a, b):
        if x not in (0, 1) or y not in (0, 1):
            raise ValueError("Paired values must be binary 0/1")
        if x == 1 and y == 0:
            b_only_a += 1
        elif x == 0 and y == 1:
            c_only_b += 1
    m = b_only_a + c_only_b
    if m == 0:
        return 0, 0, 1.0
    k = min(b_only_a, c_only_b)
    if m <= 1000:
        p_tail = sum(math.comb(m, i) for i in range(k + 1)) / float(1 << m)
    else:
        log2 = math.log(2.0)
        lgamma_m1 = math.lgamma(m + 1)
        p_tail = sum(
            math.exp(lgamma_m1 - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * log2)
            for i in range(k + 1)
        )
    return b_only_a, c_only_b, min(1.0, 2.0 * p_tail)


def paired_bootstrap_delta_ex(
    a: Sequence[int],
    b: Sequence[int],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """QUC §9 / U8 paired comparison: delta EX, exact two-sided McNemar p (unadjusted), 95% bootstrap CI."""
    a_arr = np.asarray(a, dtype=np.int64)
    b_arr = np.asarray(b, dtype=np.int64)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 1 or len(a_arr) == 0:
        raise ValueError("Paired arrays must be nonempty 1-D arrays of equal length")
    if not np.isin(a_arr, [0, 1]).all() or not np.isin(b_arr, [0, 1]).all():
        raise ValueError("Paired arrays must contain only 0 and 1")

    n = int(len(a_arr))
    b_only_a, c_only_b, p_val = mcnemar_exact_two_sided(a_arr.tolist(), b_arr.tolist())
    both_correct = int(np.sum((a_arr == 1) & (b_arr == 1)))
    both_wrong = int(np.sum((a_arr == 0) & (b_arr == 0)))
    diffs = (a_arr - b_arr).astype(np.float64)
    delta_ex = float(diffs.mean())

    rng = np.random.default_rng(seed)
    if n * n_resamples <= 20_000_000:
        idx = rng.integers(0, n, size=(n_resamples, n))
        boot = diffs[idx].mean(axis=1)
    else:
        boot = np.empty(n_resamples, dtype=np.float64)
        chunk = max(1, 20_000_000 // n)
        for start in range(0, n_resamples, chunk):
            end = min(n_resamples, start + chunk)
            idx = rng.integers(0, n, size=(end - start, n))
            boot[start:end] = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    return {
        "n": n,
        "a_correct": int(a_arr.sum()),
        "b_correct": int(b_arr.sum()),
        "a_ex": float(a_arr.mean()),
        "b_ex": float(b_arr.mean()),
        "delta_ex": delta_ex,
        "delta_ex_pct_pts": delta_ex * 100.0,
        "b_only_a_correct": b_only_a,
        "c_only_b_correct": c_only_b,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "mcnemar_p_two_sided_unadjusted": float(p_val),
        "p_adjusted": False,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
    }


def match_v0_predictions(
    v1_rows: Sequence[Dict[str, Any]],
    v0_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Join V1 rows with V0 greedy predictions.jsonl strictly on question_id and verify db_id."""
    if not v0_records:
        raise ValueError("v0_predictions must be nonempty")
    v1_map = {str(r["question_id"]): r for r in v1_rows}
    seen_qids = set()
    matched: List[Dict[str, Any]] = []

    for i, row in enumerate(v0_records):
        ctx = f"v0_predictions row {i}"
        qid = row.get("question_id")
        db_id = row.get("db_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"{ctx}: missing valid 'question_id'")
        if not isinstance(db_id, str) or not db_id.strip():
            raise ValueError(f"{ctx}: missing valid 'db_id'")
        if "ex" not in row:
            raise ValueError(f"{ctx}: missing required field 'ex'")
        if qid in seen_qids:
            raise ValueError(f"{ctx}: duplicate question_id {qid!r}")
        seen_qids.add(qid)
        if qid not in v1_map:
            raise ValueError(f"{ctx}: question_id {qid!r} not found in V1 results")
        v1_row = v1_map[qid]
        if v1_row["db_id"] != db_id:
            raise ValueError(
                f"{ctx}: db_id mismatch for {qid!r}: v0={db_id!r} vs v1={v1_row['db_id']!r}"
            )
        ex_v0 = _parse_bool_flag(row["ex"], "ex", ctx)
        matched.append({
            "question_id": qid,
            "db_id": db_id,
            "v1_sample_idx": v1_row["sample_idx"],
            "v1_ex": bool(v1_row["ex"]),
            "v0_ex": ex_v0,
        })
    return matched


def v0f_triggers(
    question_rows: Sequence[Dict[str, Any]],
    v0_records: Sequence[Dict[str, Any]],
    expected_n: int,
) -> List[Dict[str, Any]]:
    """match_v0_predictions on exactly question_rows, plus triggered = the stored V0 exec_ok is False.
    The SQL is never executed again. Also used by generate_candidates.py --triggered-by."""
    matched = match_v0_predictions(question_rows, v0_records)
    wanted = {r["question_id"] for r in question_rows}
    if len(wanted) != len(question_rows):
        raise ValueError("duplicate question_id in the V0-F question set")
    if len(matched) != len(wanted):
        raise ValueError(f"v0_predictions is missing {len(wanted) - len(matched)} question_ids: "
                         f"{sorted(wanted - {m['question_id'] for m in matched})[:3]}")
    if len(matched) != expected_n:
        raise ValueError(f"V0-F needs exactly {expected_n} questions, got {len(matched)}")
    for m, row in zip(matched, v0_records):
        if not isinstance(row.get("exec_ok"), bool):
            raise ValueError(f"{m['question_id']}: V0 exec_ok must be true or false, got {row.get('exec_ok')!r}")
        m["triggered"] = not row["exec_ok"]
        if m["triggered"] and m["v0_ex"]:
            raise ValueError(f"AUDIT STOP: {m['question_id']} has V0 exec_ok=False but ex=True")
    return matched


def score_v0f(
    v1_rows: Sequence[Dict[str, Any]],
    v0_records: Sequence[Dict[str, Any]],
    expected_n: int,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """V0-F (M22): V0 with execution fallback. Untriggered keeps V0 ex; triggered takes V1 ex (no winner = wrong).

    v1_rows: exactly the V0 questions, present=False where V1 has no candidates.
    Returns (per-question rows, question_ids V1 did not cover). V1 without candidates counts as wrong
    only for an over-length prompt (V0 n_calls 0); otherwise v1_ex is None."""
    present = {r["question_id"]: r["present"] for r in v1_rows}
    out: List[Dict[str, Any]] = []
    uncovered: List[str] = []
    for m, row in zip(v0f_triggers(v1_rows, v0_records, expected_n), v0_records):
        qid = m["question_id"]
        n_calls = row.get("n_calls")
        v1_ex: Optional[bool] = m["v1_ex"]
        if not present[qid] and not (type(n_calls) is int and n_calls == 0):
            if m["triggered"]:
                raise ValueError(f"{qid}: triggered, but V1 has no candidates and V0 n_calls is {n_calls!r}, not 0")
            uncovered.append(qid)
            v1_ex = None
        out.append({
            "question_id": qid,
            "db_id": m["db_id"],
            "triggered": m["triggered"],
            "v0_ex": m["v0_ex"],
            "v1_ex": v1_ex,
            "v0f_ex": v1_ex if m["triggered"] else m["v0_ex"],
            "v1_sample_idx": m["v1_sample_idx"],
        })
    return out, uncovered


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Optional[List[float]]:
    """Exact two-sided binomial CI by bisection on the binomial tail; None when n = 0."""
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return None

    def lower(x: int) -> float:  # the p with P(X >= x | n, p) = alpha / 2
        if x == 0:
            return 0.0
        log_comb = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(x, n + 1)]
        lo, hi = 0.0, 1.0
        for _ in range(60):
            p = (lo + hi) / 2
            tail = math.fsum(math.exp(c + i * math.log(p) + (n - i) * math.log1p(-p))
                             for i, c in enumerate(log_comb, x))
            lo, hi = (p, hi) if tail < alpha / 2 else (lo, p)
        return (lo + hi) / 2

    return [lower(k), 1.0 - lower(n - k)]


_SQL_COMMENT_OR_QUOTED = re.compile(
    r"""(--[^\n]*|/\*.*?(?:\*/|\Z))|'(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]""", re.DOTALL)


def count_executor_sensitive_sql(sqls: Sequence[str]) -> Dict[str, int]:
    """Count, by text only, SQL on which execute_query_safely (stored exec_ok and ex) and
    execute_readonly_sqlite (V1 vote) can differ: the vote denies PRAGMA and accepts a statement without a
    result set as a valid empty result. Categories can overlap."""
    counts = dict.fromkeys(("pragma", "comment_only", "only_semicolons", "multiple_statements", "begin",
                            "other_non_query"), 0)
    for sql in sqls:
        if not sql.strip():  # an error in both executors
            continue
        bare = _SQL_COMMENT_OR_QUOTED.sub(lambda m: " " if m.group(1) else " x ", sql).strip()
        first = re.match(r"[\s;(]*(\w*)", bare).group(1).upper()
        counts["pragma"] += bool(re.search(r"\bpragma(_\w+)?\b", bare, re.IGNORECASE))
        counts["comment_only"] += not bare
        counts["only_semicolons"] += bool(bare) and not bare.strip("; \t\r\n")
        counts["multiple_statements"] += bool(re.search(r"[^\s;][^;]*;\s*\S", bare))
        counts["begin"] += first == "BEGIN"
        counts["other_non_query"] += first not in ("", "SELECT", "WITH", "VALUES", "EXPLAIN", "PRAGMA", "BEGIN")
    return dict(counts, n_sql=len(sqls))


def summarize_v0f(rows: Sequence[Dict[str, Any]], uncovered: Sequence[str]) -> Dict[str, Any]:
    n = len(rows)
    n_triggered = sum(r["triggered"] for r in rows)
    n_correct = sum(r["v0f_ex"] for r in rows)
    n_rescued = sum(r["triggered"] and r["v0f_ex"] for r in rows)
    return {
        "n": n,
        "v0f_correct": n_correct,
        "v0f_ex": n_correct / n,
        "n_triggered": n_triggered,
        "trigger_rate": n_triggered / n,
        "n_rescued": n_rescued,
        "rescued_per_triggered": n_rescued / n_triggered if n_triggered else None,
        "rescued_per_triggered_ci95_exact": clopper_pearson(n_rescued, n_triggered),
        "rescued_per_n": n_rescued / n,
        "rescued_per_n_ci95_exact": clopper_pearson(n_rescued, n),
        "generations_per_question_nominal": 1 + V0F_K * n_triggered / n,
        "v0f_vs_v0": "V0-F minus V0 is non-negative by construction: only questions whose V0 SQL failed "
                     "to execute (all wrong under V0) can change.",
        "v1_comparisons_skipped": (
            f"V1 has no candidates for {len(uncovered)} of {n} V0 questions with n_calls > 0 "
            f"(first: {list(uncovered[:3])}); V1 EX is not reported" if uncovered else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, help="Path to candidates_<split>.jsonl")
    parser.add_argument("--split", required=True, choices=["cal_a", "cal_b", "bird_dev"])
    parser.add_argument("--db-dir", required=True, help="Directory containing SQLite databases")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--total-questions", type=int, default=None, help="Denominator n (default 662 cal_a, 353 cal_b, 1534 bird_dev)")
    parser.add_argument("--split-file", default=None, help="Raw split JSONL (retrieval_dev.jsonl / cal_b.jsonl, optional; test.jsonl, required for bird_dev)")
    parser.add_argument("--train-data", nargs="+", default=None,
                        help="Train JSONL path(s) for the overlap check (bird_dev only, required)")
    parser.add_argument("--system1-logits", default=None, help="cal-A only JSONL with question_id, sample_idx, raw_logit")
    parser.add_argument("--v0-predictions", default=None, help="Optional V0 greedy predictions.jsonl")
    parser.add_argument("--v0f", action="store_true",
                        help="Also score V0-F, V0 with execution fallback (needs --v0-predictions and --split-file)")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    if args.split == "cal_b" and args.system1_logits is not None:
        raise ValueError("Refusing to evaluate System-1 on cal-B (M19 decision: cal-B is report-only for V0/V1).")
    if (args.split == "bird_dev") != bool(args.train_data):
        raise SystemExit("--train-data is required for --split bird_dev and only read there")
    if args.split == "bird_dev":
        if args.system1_logits is not None:
            raise ValueError("Refusing to evaluate System-1 on bird_dev (the test split is V0/V1 only).")
        if not args.split_file:
            raise SystemExit("--split-file is required for --split bird_dev")
        from scripts.eval_generator_only import check_train_eval_no_overlap
        from scripts.generate_candidates import load_input
        check_train_eval_no_overlap([Path(p) for p in args.train_data], load_input("bird_dev", args.split_file))

    if args.v0f and not (args.v0_predictions and args.split_file):
        raise SystemExit("--v0f requires --v0-predictions and --split-file")
    if args.v0f and args.timeout_s != 30:
        raise SystemExit("--v0f requires --timeout-s 30, the V0 execution timeout (M22)")

    default_n = {"cal_a": 662, "cal_b": 353, "bird_dev": 1534}[args.split]
    total_n = args.total_questions if args.total_questions is not None else default_n
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cand_rows = read_jsonl_lf(args.candidates)
    # Under --v0f an empty file is valid: nothing triggered, or only over-length prompts.
    grouped = {} if args.v0f and not cand_rows else validate_and_group_candidates(cand_rows, expected_split=args.split)
    if args.v0f:
        for qid, (_, cands) in grouped.items():
            idxs = [c["sample_idx"] for c in cands]
            if idxs != list(range(V0F_K)):
                raise ValueError(f"{qid}: --v0f needs sample_idx exactly 0..{V0F_K - 1}, got {idxs}")
    split_map = load_split_map(args.split_file, args.split) if args.split_file else None
    question_order, n_total, n_present = resolve_question_order(grouped, total_n, split_map=split_map)

    print(f"[{args.split}] n={n_total}, n_present={n_present}, n_missing={n_total - n_present}, candidate_rows={len(cand_rows)}", flush=True)

    v1_rows, first_rows = evaluate_v1_and_first_candidate(
        grouped, question_order, args.db_dir, total_questions=n_total,
        timeout_s=args.timeout_s, progress_every=args.progress_every,
    )
    v0f_rows, uncovered = [], []
    if args.v0f:  # before any file is written: a failed check leaves no numbers behind
        v0f_scope = v1_rows
        if args.split == "cal_a":  # V0 ran on the fixed 300 of the 662
            from src.evaluation.generator_only import cal_a_300_indices
            cal_a300 = {f"retrieval_dev:{i}" for i in cal_a_300_indices()}
            v0f_scope = [r for r in v1_rows if r["question_id"] in cal_a300]
        v0f_rows, uncovered = score_v0f(v0f_scope, read_jsonl_lf(args.v0_predictions), V0F_EXPECTED_N[args.split])
    # With partial V1 coverage a missing question is not a wrong V1 answer, so it gets no row.
    write_jsonl_lf(out / f"v1_{args.split}_predictions.jsonl", [r for r in v1_rows if r["present"] or not uncovered])
    write_jsonl_lf(out / f"first_candidate_{args.split}_predictions.jsonl",
                   [r for r in first_rows if r["present"] or not uncovered])

    v1_vec = [1 if r["ex"] else 0 for r in v1_rows]
    first_vec = [1 if r["ex"] else 0 for r in first_rows]

    summary: Dict[str, Any] = {
        "split": args.split,
        "n": n_total,
        "n_present": n_present,
        "n_missing": n_total - n_present,
        "timeout_s": args.timeout_s,
        "candidates_sha256": sha256_file(args.candidates),
        "v1_correct": int(sum(v1_vec)),
        "v1_ex": float(sum(v1_vec) / n_total),
        "first_candidate_correct": int(sum(first_vec)),
        "first_candidate_ex": float(sum(first_vec) / n_total),
        "v1_all_error_questions": int(sum(1 for r in v1_rows if r["present"] and r["sample_idx"] is None)),
        "comparisons": {},
    }

    if args.split == "cal_a":
        summary["comparisons"]["v1_vs_first_candidate_cal_a"] = paired_bootstrap_delta_ex(
            v1_vec, first_vec, n_resamples=args.n_resamples, seed=args.seed
        )

    if args.system1_logits is not None:
        logit_rows = read_jsonl_lf(args.system1_logits)
        s1_rows = evaluate_system1_from_logits(grouped, question_order, logit_rows, total_questions=n_total)
        write_jsonl_lf(out / f"system1_{args.split}_predictions.jsonl", s1_rows)
        s1_vec = [1 if r["ex"] else 0 for r in s1_rows]
        summary["system1_correct"] = int(sum(s1_vec))
        summary["system1_ex"] = float(sum(s1_vec) / n_total)
        summary["system1_logits_sha256"] = sha256_file(args.system1_logits)
        summary["comparisons"]["v1_vs_system1_cal_a"] = paired_bootstrap_delta_ex(
            v1_vec, s1_vec, n_resamples=args.n_resamples, seed=args.seed
        )
        summary["comparisons"]["system1_vs_first_candidate_cal_a"] = paired_bootstrap_delta_ex(
            s1_vec, first_vec, n_resamples=args.n_resamples, seed=args.seed
        )

    if args.v0_predictions is not None:
        v0_records = read_jsonl_lf(args.v0_predictions)
        matched = match_v0_predictions(v1_rows, v0_records)
        label = "cal_a300" if (args.split == "cal_a" and len(matched) == 300) else args.split
        if not uncovered:
            write_jsonl_lf(out / f"v1_{label}_vs_v0.jsonl", matched)
        v1_m = [1 if r["v1_ex"] else 0 for r in matched]
        v0_m = [1 if r["v0_ex"] else 0 for r in matched]
        summary["v0_comparison_n"] = len(matched)
        summary["v0_correct"] = int(sum(v0_m))
        summary["v0_ex"] = float(sum(v0_m) / len(matched))
        summary["v0_matched_v1_correct"] = int(sum(v1_m))
        summary["v0_matched_v1_ex"] = float(sum(v1_m) / len(matched))
        summary["v0_predictions_sha256"] = sha256_file(args.v0_predictions)
        summary["comparisons"][f"v1_vs_v0_{label}"] = paired_bootstrap_delta_ex(
            v1_m, v0_m, n_resamples=args.n_resamples, seed=args.seed
        )
        if args.v0f:
            write_jsonl_lf(out / f"v0f_{label}.jsonl", v0f_rows)
            scored = {r["question_id"] for r in v0f_rows}
            summary["v0f"] = dict(
                summarize_v0f(v0f_rows, uncovered),
                v0_predictions_sha256=summary["v0_predictions_sha256"],
                candidates_sha256=summary["candidates_sha256"],
                executor_sensitive_sql={
                    "v0_pred_sql": count_executor_sensitive_sql([r["pred_sql"] for r in v0_records]),
                    "v1_candidates": count_executor_sensitive_sql(
                        [c["sql"] for c in cand_rows if c["question_id"] in scored]),
                },
            )
            if uncovered:
                summary["comparisons"] = {}
                for key in ("v1_correct", "v1_ex", "first_candidate_correct", "first_candidate_ex",
                            "v0_matched_v1_correct", "v0_matched_v1_ex"):
                    summary[key] = None
            else:
                summary["comparisons"][f"v1_vs_v0f_{label}"] = paired_bootstrap_delta_ex(
                    [int(r["v1_ex"]) for r in v0f_rows], [int(r["v0f_ex"]) for r in v0f_rows],
                    n_resamples=args.n_resamples, seed=args.seed
                )
    else:
        summary["k1_greedy_ex"] = None

    (out / f"{args.split}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
