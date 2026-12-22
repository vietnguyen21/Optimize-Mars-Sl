"""S5.3 ablation statistics and VES evaluation on cal-A 300 (QUC s7, s9, U7, U8).

Reads predictions.jsonl from the team Drive ``runs/`` directory (never modifying
any run's ``metrics.json``), computes VES **once per run** using the official
BIRD ``evaluation_ves.py`` (5 iterations by default, or 3 if slow, 30 s timeout,
on a single machine), and computes McNemar exact binomial + paired bootstrap
95% CI (n_resamples=10000, seed=42) for all S5.3 ablation pairs.

Outputs under ``<out_dir>`` (default ``<runs_dir>/m5-stats-s53-seed42/cal_a300``):
  * ``ves_per_run.json`` — single-pass VES per run + provenance (BIRD commit, date, machine)
  * ``<pair>.json`` — one JSON file per ablation pair (status="ok" or "missing_data")
"""
import argparse
import importlib.util
import json
import math
import os
import platform
import sqlite3
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

EXPECTED_N = 300
DEFAULT_N_RESAMPLES = 10000
DEFAULT_BOOTSTRAP_SEED = 42
DEFAULT_ITERATE_NUM = 5
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_RUNS_SUBDIR = "m5-stats-s53-seed42/cal_a300"

# All 15 runs involved in S5.3 on cal-A 300.
RUN_SPECS: Dict[str, Tuple[str, str, str]] = {
    "b0_full_seed42": ("m5-eval-b0-seed42", "cal_a300", "full"),
    "b1_sprime_seed42": ("m5-eval-b1-seed42", "cal_a300", "sprime"),
    "b2_sprime_seed42": ("m5-eval-b2-seed42", "cal_a300", "sprime"),
    "b3_full_seed42": ("m5-eval-b3-seed42", "cal_a300", "full"),
    "b3_sprime_seed42": ("m5-eval-b3-seed42", "cal_a300", "sprime"),
    "b3_full_seed43": ("m5-eval-b3-seed43", "cal_a300", "full"),
    "b3_sprime_seed43": ("m5-eval-b3-seed43", "cal_a300", "sprime"),
    "b3_full_seed44": ("m5-eval-b3-seed44", "cal_a300", "full"),
    "b3_sprime_seed44": ("m5-eval-b3-seed44", "cal_a300", "sprime"),
    "b4_full_seed42": ("m5-eval-b4-seed42", "cal_a300", "full"),
    "b4_sprime_seed42": ("m5-eval-b4-seed42", "cal_a300", "sprime"),
    "b4_full_seed43": ("m5-eval-b4-seed43", "cal_a300", "full"),
    "b4_sprime_seed43": ("m5-eval-b4-seed43", "cal_a300", "sprime"),
    "b4_full_seed44": ("m5-eval-b4-seed44", "cal_a300", "full"),
    "b4_sprime_seed44": ("m5-eval-b4-seed44", "cal_a300", "sprime"),
}

# Ablation pairs required by S5.3: (pair_name, run_a_key, run_b_key, description).
ABLATION_PAIRS: List[Tuple[str, str, str, str]] = [
    ("b0_full_vs_b1_sprime", "b0_full_seed42", "b1_sprime_seed42", "Effect of S' on base model (seed 42)"),
    ("b1_sprime_vs_b2_sprime", "b1_sprime_seed42", "b2_sprime_seed42", "B1 vs B2 reference (S', seed 42)"),
    ("b2_sprime_vs_b3_sprime_seed42", "b2_sprime_seed42", "b3_sprime_seed42", "B2 vs B3 (S', seed 42)"),
    ("b2_sprime_vs_b4_sprime_seed42", "b2_sprime_seed42", "b4_sprime_seed42", "B2 vs B4 (S', seed 42)"),
    ("b3_vs_b4_full_seed42", "b3_full_seed42", "b4_full_seed42", "B3 vs B4 (full, seed 42)"),
    ("b3_vs_b4_full_seed43", "b3_full_seed43", "b4_full_seed43", "B3 vs B4 (full, seed 43)"),
    ("b3_vs_b4_full_seed44", "b3_full_seed44", "b4_full_seed44", "B3 vs B4 (full, seed 44)"),
    ("b3_vs_b4_sprime_seed42", "b3_sprime_seed42", "b4_sprime_seed42", "B3 vs B4 (S', seed 42)"),
    ("b3_vs_b4_sprime_seed43", "b3_sprime_seed43", "b4_sprime_seed43", "B3 vs B4 (S', seed 43)"),
    ("b3_vs_b4_sprime_seed44", "b3_sprime_seed44", "b4_sprime_seed44", "B3 vs B4 (S', seed 44)"),
    ("b3_full_vs_sprime_seed42", "b3_full_seed42", "b3_sprime_seed42", "B3 full vs S' (seed 42)"),
    ("b3_full_vs_sprime_seed43", "b3_full_seed43", "b3_sprime_seed43", "B3 full vs S' (seed 43)"),
    ("b3_full_vs_sprime_seed44", "b3_full_seed44", "b3_sprime_seed44", "B3 full vs S' (seed 44)"),
    ("b4_full_vs_sprime_seed42", "b4_full_seed42", "b4_sprime_seed42", "B4 full vs S' (seed 42)"),
    ("b4_full_vs_sprime_seed43", "b4_full_seed43", "b4_sprime_seed43", "B4 full vs S' (seed 43)"),
    ("b4_full_vs_sprime_seed44", "b4_full_seed44", "b4_sprime_seed44", "B4 full vs S' (seed 44)"),
]


def read_jsonl_lf(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file splitting strictly on LF (QUC s3.4)."""
    parts = path.read_bytes().split(b"\n")
    if parts and parts[-1] == b"":
        parts.pop()
    rows: List[Dict[str, Any]] = []
    for i, part in enumerate(parts):
        if not part.strip():
            raise ValueError(f"{path}: blank line at row {i}")
        rows.append(json.loads(part.decode("utf-8")))
    return rows


def load_gold_map(data_path: Path) -> Dict[str, Dict[str, str]]:
    """Map ``<stem>:<0-based line>`` -> ``{"db_id": ..., "gold_sql": ...}``."""
    rows = read_jsonl_lf(data_path)
    stem = data_path.stem
    out: Dict[str, Dict[str, str]] = {}
    for idx, row in enumerate(rows):
        qid = f"{stem}:{idx}"
        gold_sql = row.get("SQL", row.get("sql", ""))
        out[qid] = {"db_id": row["db_id"], "gold_sql": gold_sql}
    return out


def resolve_db_path(db_dir: Path, db_id: str) -> Path:
    """Resolve BIRD SQLite database path under ``db_dir``."""
    nested = db_dir / db_id / f"{db_id}.sqlite"
    if nested.exists():
        return nested
    flat = db_dir / f"{db_id}.sqlite"
    if flat.exists():
        return flat
    raise FileNotFoundError(f"SQLite database for {db_id!r} not found under {db_dir}")


def prediction_path_for(runs_dir: Path, run_key: str) -> Path:
    run_id, split_dir, schema_mode = RUN_SPECS[run_key]
    return runs_dir / run_id / split_dir / schema_mode / "predictions.jsonl"


def validate_predictions(
    preds_a: List[Dict[str, Any]],
    preds_b: List[Dict[str, Any]],
    expected_n: int = EXPECTED_N,
) -> List[str]:
    """Verify exact question_id set, order, and count (QUC s9 / S5.3)."""
    ids_a = [r["question_id"] for r in preds_a]
    ids_b = [r["question_id"] for r in preds_b]
    if len(ids_a) != expected_n:
        raise ValueError(f"Expected {expected_n} predictions in run A, got {len(ids_a)}")
    if len(ids_b) != expected_n:
        raise ValueError(f"Expected {expected_n} predictions in run B, got {len(ids_b)}")
    if len(set(ids_a)) != expected_n:
        raise ValueError("Duplicate question_id in run A")
    if len(set(ids_b)) != expected_n:
        raise ValueError("Duplicate question_id in run B")
    if ids_a != ids_b:
        if set(ids_a) != set(ids_b):
            diff_a = sorted(set(ids_a) - set(ids_b))[:5]
            diff_b = sorted(set(ids_b) - set(ids_a))[:5]
            raise ValueError(f"question_id set mismatch: A-B={diff_a}, B-A={diff_b}")
        raise ValueError("question_id order mismatch between run A and run B")
    return ids_a


def mcnemar_exact_binomial(ex_a: Sequence[bool], ex_b: Sequence[bool]) -> Dict[str, Any]:
    """Two-sided exact binomial McNemar test on paired boolean outcomes."""
    if len(ex_a) != len(ex_b):
        raise ValueError("Paired sequences must have the same length")
    n00 = n01 = n10 = n11 = 0
    for a, b in zip(ex_a, ex_b):
        if a and b:
            n11 += 1
        elif a and not b:
            n10 += 1
        elif not a and b:
            n01 += 1
        else:
            n00 += 1
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n01, n10)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) / (2 ** n_disc))
    return {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "n_discordant": n_disc,
        "mcnemar_p": float(p_val),
    }


def paired_bootstrap_ci(
    ex_a: Sequence[bool],
    ex_b: Sequence[bool],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for delta_ex = (EX_B - EX_A) in percentage points."""
    if len(ex_a) != len(ex_b):
        raise ValueError("Paired sequences must have the same length")
    n = len(ex_a)
    if n == 0:
        raise ValueError("Cannot bootstrap empty sequence")
    a_arr = np.asarray([1.0 if x else 0.0 for x in ex_a], dtype=np.float64)
    b_arr = np.asarray([1.0 if x else 0.0 for x in ex_b], dtype=np.float64)
    diff = (b_arr - a_arr) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_deltas = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "delta_ex": float(diff.mean()),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
    }


# --------------------------------------------------------------------------- VES (BIRD evaluation_ves.py)

def load_bird_ves_module(ves_script_path: Path):
    """Load the official BIRD ``evaluation_ves.py`` module from disk."""
    if not ves_script_path.exists():
        raise FileNotFoundError(f"BIRD evaluation_ves.py not found at {ves_script_path}")
    spec = importlib.util.spec_from_file_location("bird_evaluation_ves", str(ves_script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {ves_script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_abnormal_bird(values: Sequence[float]) -> List[float]:
    """Official BIRD clean_abnormal: keep values within mean +/- 3 * std."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return []
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    return [float(x) for x in arr if (mean - 3.0 * std) < x < (mean + 3.0 * std)] or [mean]


def _execute_timed_sqlite(sql: str, db_path: Path, timeout_s: float) -> Tuple[bool, Any, float]:
    """Execute SQLite query read-only with progress-handler timeout; return (ok, rows, elapsed_s)."""
    if not isinstance(sql, str) or not sql.strip():
        return False, None, 0.0
    conn = None
    try:
        conn = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True, timeout=timeout_s)
        conn.execute("PRAGMA query_only = ON")
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        t0 = time.perf_counter()
        cur = conn.execute(sql.strip())
        if cur.description is None:
            return False, None, 0.0
        rows = cur.fetchall()
        elapsed = time.perf_counter() - t0
        return True, rows, elapsed
    except Exception:
        return False, None, 0.0
    finally:
        if conn is not None:
            conn.close()


def make_ves_scorer(
    ves_script_path: Optional[Path] = None,
    iterate_num: int = DEFAULT_ITERATE_NUM,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Callable[[str, str, Path], float]:
    """Return ``score_query(pred_sql, gold_sql, db_path) -> ves_score`` (0..100+ scale).

    When ``ves_script_path`` is provided, uses ``clean_abnormal`` and ``execute_sql``
    (or ``iterated_execute_sql``) from the official BIRD ``evaluation_ves.py`` module.
    """
    bird_mod = load_bird_ves_module(ves_script_path) if ves_script_path is not None else None
    clean_fn = getattr(bird_mod, "clean_abnormal", _clean_abnormal_bird) if bird_mod is not None else _clean_abnormal_bird

    def score_query(pred_sql: str, gold_sql: str, db_path: Path) -> float:
        if not isinstance(pred_sql, str) or not pred_sql.strip():
            return 0.0
        if bird_mod is not None and hasattr(bird_mod, "iterated_execute_sql"):
            # Official BIRD evaluation_ves.py signature:
            # iterated_execute_sql(predicted_sql, ground_truth, db_path, iterate_num) -> float (time_ratio)
            # BIRD's execute_model wraps this in func_timeout + try/except so invalid SQL or timeouts return 0.
            try:
                try:
                    from func_timeout import func_timeout  # type: ignore
                    time_ratio = float(
                        func_timeout(
                            timeout_s,
                            bird_mod.iterated_execute_sql,
                            args=(pred_sql, gold_sql, str(db_path), iterate_num),
                        )
                    )
                except ImportError:
                    time_ratio = float(bird_mod.iterated_execute_sql(pred_sql, gold_sql, str(db_path), iterate_num))
            except Exception:
                return 0.0
            return math.sqrt(time_ratio) * 100.0 if time_ratio > 0 else 0.0

        # Fallback / direct implementation matching BIRD evaluation_ves.py formula with 30s timeout.
        p_ok, p_rows, _ = _execute_timed_sqlite(pred_sql, db_path, timeout_s)
        g_ok, g_rows, _ = _execute_timed_sqlite(gold_sql, db_path, timeout_s)
        if not (p_ok and g_ok and set(p_rows or []) == set(g_rows or [])):
            return 0.0

        pred_times: List[float] = []
        gold_times: List[float] = []
        for _ in range(iterate_num):
            ok_p, _, dt_p = _execute_timed_sqlite(pred_sql, db_path, timeout_s)
            ok_g, _, dt_g = _execute_timed_sqlite(gold_sql, db_path, timeout_s)
            if not (ok_p and ok_g):
                return 0.0
            pred_times.append(dt_p)
            gold_times.append(dt_g)

        pred_clean = clean_fn(pred_times)
        gold_clean = clean_fn(gold_times)
        mean_pred = float(np.mean(pred_clean)) if pred_clean else 0.0
        mean_gold = float(np.mean(gold_clean)) if gold_clean else 0.0
        if mean_pred <= 0.0:
            return 0.0
        time_ratio = mean_gold / mean_pred
        return math.sqrt(time_ratio) * 100.0 if time_ratio > 0 else 0.0

    return score_query


def compute_run_ves(
    predictions: List[Dict[str, Any]],
    gold_map: Dict[str, Dict[str, str]],
    db_dir: Path,
    score_query_fn: Callable[[str, str, Path], float],
) -> float:
    """Compute mean VES across all questions in a single run (called ONCE per run)."""
    if not predictions:
        raise ValueError("Cannot compute VES on empty predictions")
    scores: List[float] = []
    for row in predictions:
        qid = row["question_id"]
        if qid not in gold_map:
            raise KeyError(f"question_id {qid!r} not found in gold data")
        gold_info = gold_map[qid]
        db_path = resolve_db_path(db_dir, row.get("db_id", gold_info["db_id"]))
        scores.append(float(score_query_fn(row.get("pred_sql", ""), gold_info["gold_sql"], db_path)))
    return float(sum(scores) / len(scores))


def run_s53_stats(
    runs_dir: Path,
    data_path: Path,
    db_dir: Path,
    out_dir: Path,
    ves_script_path: Optional[Path] = None,
    ves_commit: Optional[str] = None,
    ves_date: Optional[str] = None,
    iterate_num: int = DEFAULT_ITERATE_NUM,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    expected_n: int = EXPECTED_N,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    compute_ves: bool = True,
) -> Dict[str, Any]:
    """Execute S5.3 VES (once per run) and pairwise ablation statistics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_map = load_gold_map(data_path) if compute_ves else {}
    score_query_fn = make_ves_scorer(ves_script_path, iterate_num=iterate_num, timeout_s=timeout_s) if compute_ves else None

    loaded_preds: Dict[str, List[Dict[str, Any]]] = {}
    missing_reasons: Dict[str, str] = {}
    ves_entries: Dict[str, Dict[str, Any]] = {}

    # 1. Load each run once and compute VES once per run.
    for run_key in RUN_SPECS:
        pred_path = prediction_path_for(runs_dir, run_key)
        if not pred_path.exists():
            reason = f"Missing predictions.jsonl at {pred_path}"
            missing_reasons[run_key] = reason
            ves_entries[run_key] = {"status": "missing_data", "reason": reason, "ves": None, "ex": None, "n": 0}
            continue
        preds = read_jsonl_lf(pred_path)
        if len(preds) != expected_n:
            raise ValueError(f"{pred_path}: expected {expected_n} rows, got {len(preds)}")
        loaded_preds[run_key] = preds
        ex_pct = 100.0 * sum(bool(r["ex"]) for r in preds) / len(preds)
        ves_val: Optional[float] = None
        if compute_ves and score_query_fn is not None:
            ves_val = compute_run_ves(preds, gold_map, db_dir, score_query_fn)
        ves_entries[run_key] = {
            "status": "ok",
            "predictions_path": str(pred_path),
            "n": len(preds),
            "ex": ex_pct,
            "ves": ves_val,
        }

    ves_payload = {
        "split": "cal_a300",
        "expected_n": expected_n,
        "iterate_num": iterate_num,
        "timeout_s": timeout_s,
        "ves_script": str(ves_script_path) if ves_script_path else None,
        "ves_commit": ves_commit,
        "ves_date": ves_date,
        "machine": {
            "node": platform.node(),
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "runs": ves_entries,
    }
    (out_dir / "ves_per_run.json").write_text(json.dumps(ves_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Compute each ablation pair reusing the single-pass VES values.
    pair_results: Dict[str, Dict[str, Any]] = {}
    for pair_name, key_a, key_b, description in ABLATION_PAIRS:
        if key_a in missing_reasons or key_b in missing_reasons:
            reasons = [missing_reasons[k] for k in (key_a, key_b) if k in missing_reasons]
            payload = {
                "pair": pair_name,
                "a": key_a,
                "b": key_b,
                "description": description,
                "status": "missing_data",
                "reason": "; ".join(reasons),
            }
            (out_dir / f"{pair_name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            pair_results[pair_name] = payload
            continue

        preds_a = loaded_preds[key_a]
        preds_b = loaded_preds[key_b]
        validate_predictions(preds_a, preds_b, expected_n=expected_n)

        ex_seq_a = [bool(r["ex"]) for r in preds_a]
        ex_seq_b = [bool(r["ex"]) for r in preds_b]
        mcnemar = mcnemar_exact_binomial(ex_seq_a, ex_seq_b)
        boot = paired_bootstrap_ci(ex_seq_a, ex_seq_b, n_resamples=n_resamples, seed=seed)

        ves_a = ves_entries[key_a]["ves"]
        ves_b = ves_entries[key_b]["ves"]
        delta_ves = (ves_b - ves_a) if (ves_a is not None and ves_b is not None) else None

        payload = {
            "pair": pair_name,
            "a": key_a,
            "b": key_b,
            "description": description,
            "status": "ok",
            "n": expected_n,
            "ex_a": ves_entries[key_a]["ex"],
            "ex_b": ves_entries[key_b]["ex"],
            "delta_ex": boot["delta_ex"],
            "ci95_low": boot["ci95_low"],
            "ci95_high": boot["ci95_high"],
            "n_resamples": n_resamples,
            "bootstrap_seed": seed,
            "mcnemar_method": "exact_binomial",
            "mcnemar_p": mcnemar["mcnemar_p"],
            "p_value_unadjusted": True,
            "contingency": {
                "n00": mcnemar["n00"],
                "n01": mcnemar["n01"],
                "n10": mcnemar["n10"],
                "n11": mcnemar["n11"],
                "n_discordant": mcnemar["n_discordant"],
            },
            "ves_a": ves_a,
            "ves_b": ves_b,
            "delta_ves": delta_ves,
        }
        (out_dir / f"{pair_name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        pair_results[pair_name] = payload

    # 3. Multi-seed summary (seeds 42, 43, 44) for B3 vs B4 and full vs S'.
    seed_groups = {
        "b3_vs_b4_full": ["b3_vs_b4_full_seed42", "b3_vs_b4_full_seed43", "b3_vs_b4_full_seed44"],
        "b3_vs_b4_sprime": ["b3_vs_b4_sprime_seed42", "b3_vs_b4_sprime_seed43", "b3_vs_b4_sprime_seed44"],
        "b3_full_vs_sprime": ["b3_full_vs_sprime_seed42", "b3_full_vs_sprime_seed43", "b3_full_vs_sprime_seed44"],
        "b4_full_vs_sprime": ["b4_full_vs_sprime_seed42", "b4_full_vs_sprime_seed43", "b4_full_vs_sprime_seed44"],
    }
    multi_seed: Dict[str, Any] = {}
    for group_name, pair_keys in seed_groups.items():
        ok_items = [pair_results[k] for k in pair_keys if pair_results[k]["status"] == "ok"]
        if len(ok_items) >= 2:
            deltas = [x["delta_ex"] for x in ok_items]
            multi_seed[group_name] = {
                "n_seeds": len(ok_items),
                "mean_delta_ex": statistics.fmean(deltas),
                "std_delta_ex": statistics.stdev(deltas),
            }
        else:
            multi_seed[group_name] = {"n_seeds": len(ok_items), "mean_delta_ex": None, "std_delta_ex": None}

    return {"ves_per_run": ves_payload, "pairs": pair_results, "multi_seed": multi_seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", required=True, help="Team Drive runs/ directory")
    parser.add_argument("--data-path", required=True, help="Path to retrieval_dev.jsonl")
    parser.add_argument("--db-dir", required=True, help="Path to BIRD SQLite databases directory")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: <runs-dir>/m5-stats-s53-seed42/cal_a300)")
    parser.add_argument("--ves-script", default=None, help="Path to official BIRD evaluation_ves.py")
    parser.add_argument("--ves-commit", default=None, help="Git commit hash of official BIRD evaluation_ves.py")
    parser.add_argument("--ves-date", default=None, help="Date (YYYY-MM-DD) evaluation_ves.py was fetched")
    parser.add_argument("--iterate-num", type=int, default=DEFAULT_ITERATE_NUM, help="VES iterations (5, or 3 if slow)")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="SQLite query timeout in seconds")
    parser.add_argument("--expected-n", type=int, default=EXPECTED_N)
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--skip-ves", action="store_true", help="Skip VES computation (stats only)")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (runs_dir / DEFAULT_RUNS_SUBDIR)
    ves_script = Path(args.ves_script) if args.ves_script else None

    result = run_s53_stats(
        runs_dir=runs_dir,
        data_path=Path(args.data_path),
        db_dir=Path(args.db_dir),
        out_dir=out_dir,
        ves_script_path=ves_script,
        ves_commit=args.ves_commit,
        ves_date=args.ves_date,
        iterate_num=args.iterate_num,
        timeout_s=args.timeout_s,
        expected_n=args.expected_n,
        n_resamples=args.n_resamples,
        seed=args.seed,
        compute_ves=not args.skip_ves,
    )
    ok_pairs = sum(1 for v in result["pairs"].values() if v["status"] == "ok")
    missing_pairs = len(result["pairs"]) - ok_pairs
    print(json.dumps({"out_dir": str(out_dir), "ok_pairs": ok_pairs, "missing_pairs": missing_pairs,
                      "multi_seed": result["multi_seed"]}, indent=2))


if __name__ == "__main__":
    main()
