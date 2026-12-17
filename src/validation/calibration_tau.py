"""S6.4 (QUC §8): Temperature scaling, risk-coverage curve, frozen tau selection on cal-A, and cal-B reporting."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.evaluation.metrics import compute_ece
from src.training.runtime import resolve_db
from src.training.train_decision_model import calibrate_probabilities, fit_temperature
from src.validation.majority_vote import execute_readonly_sqlite

TAU_GRID: Tuple[float, ...] = tuple(round(i / 100.0, 2) for i in range(1, 100))


def _require_db_dir(db_dir: Optional[str]) -> str:
    if not db_dir or not os.path.isdir(db_dir):
        raise ValueError(f"db_dir is required and must be an existing directory, got {db_dir!r}")
    return db_dir


def _require_split(records: Sequence[Dict[str, Any]], expected_split: str, caller: str) -> None:
    for idx, row in enumerate(records):
        actual = row.get("split")
        if actual != expected_split:
            raise ValueError(
                f"{caller} requires split={expected_split!r} for all records; row {idx} has split={actual!r}"
            )


def _validate_finite_floats(values: Sequence[float], name: str) -> List[float]:
    out: List[float] = []
    for idx, val in enumerate(values):
        if val is None or isinstance(val, bool):
            raise ValueError(f"{name}[{idx}] must be a finite float, got {val!r}")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}[{idx}] must be a finite float, got {val!r}") from exc
        if not math.isfinite(fval):
            raise ValueError(f"{name}[{idx}] must be finite (NaN/Inf forbidden), got {val!r}")
        out.append(fval)
    return out


def _parse_binary_flag(val: Any, field_name: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    raise ValueError(f"Field {field_name!r} must be a boolean or 0/1 integer, got {val!r}")


def _is_correct(row: Dict[str, Any]) -> bool:
    """QA-T62-04: require at least one of 'label' or 'exec_match'; raise ValueError if neither exists."""
    has_label = "label" in row and row["label"] is not None
    has_exec_match = "exec_match" in row and row["exec_match"] is not None
    if not has_label and not has_exec_match:
        raise ValueError("Record must contain either 'label' or 'exec_match'")
    if has_label and has_exec_match:
        lbl_b = _parse_binary_flag(row["label"], "label")
        em_b = _parse_binary_flag(row["exec_match"], "exec_match")
        if lbl_b != em_b:
            raise ValueError(f"Conflicting 'label' ({row['label']!r}) and 'exec_match' ({row['exec_match']!r})")
        return lbl_b
    if has_label:
        return _parse_binary_flag(row["label"], "label")
    return _parse_binary_flag(row["exec_match"], "exec_match")


def _question_key(row: Dict[str, Any]) -> str:
    if row.get("question_id") is not None:
        return str(row["question_id"])
    return f"{row.get('db_id', '')}::{row.get('question', '')}"


def _sample_idx(row: Dict[str, Any], fallback: int) -> int:
    val = row.get("sample_idx", row.get("candidate_id", fallback))
    return int(val)


def compute_v1_majority_ex(
    candidate_records: Sequence[Dict[str, Any]],
    db_dir: str,
    total_questions: Optional[int] = None,
    timeout_s: float = 30.0,
) -> float:
    """
    Compute V1 majority-vote Execution Accuracy (QUC U6 & §8.3) over all K candidates in candidates_*.jsonl
    (QA-T62-02: preserves duplicate SQL votes instead of using deduplicated decision_*.jsonl).
    Requires a valid db_dir (QA-T59-04: no string-matching fallback).
    Questions with no valid candidates count as incorrect under denominator n = total_questions (QUC §7 & R48-1).
    """
    if not candidate_records:
        raise ValueError("candidate_records must be nonempty")
    valid_db_dir = _require_db_dir(db_dir)

    by_q: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for i, row in enumerate(candidate_records):
        # Validate label/exec_match upfront on every candidate row (QA-T62-04)
        _is_correct(row)
        qkey = _question_key(row)
        by_q.setdefault(qkey, []).append((_sample_idx(row, i), row))

    n = int(total_questions) if total_questions is not None else len(by_q)
    if n <= 0:
        raise ValueError("total_questions must be positive")
    if n < len(by_q):
        raise ValueError(f"total_questions ({n}) cannot be smaller than distinct questions in records ({len(by_q)})")

    correct_questions = 0
    for qkey, items in by_q.items():
        ordered = sorted(items, key=lambda x: x[0])
        db_id = ordered[0][1].get("db_id")
        if not db_id:
            raise ValueError(f"Missing db_id for question {qkey!r}")
        try:
            db_path = resolve_db(valid_db_dir, str(db_id))
        except FileNotFoundError as exc:
            raise ValueError(f"SQLite database missing for db_id={db_id!r} under db_dir={valid_db_dir!r}") from exc

        groups: Dict[Any, List[Tuple[int, Dict[str, Any]]]] = {}
        for s_idx, row in ordered:
            sql = str(row.get("sql", "")).strip()
            if not sql:
                continue
            ok, rows, _ = execute_readonly_sqlite(sql, db_path, timeout_s=timeout_s)
            if ok and rows is not None:
                sig = frozenset(rows)
                groups.setdefault(sig, []).append((s_idx, row))

        if not groups:
            continue

        best_group = min(
            (sorted(members, key=lambda x: x[0]) for members in groups.values()),
            key=lambda members: (-len(members), members[0][0]),
        )
        winner_row = best_group[0][1]
        if _is_correct(winner_row):
            correct_questions += 1

    return correct_questions / float(n)


def compute_k1_greedy_ex_from_predictions(
    greedy_predictions: Sequence[Dict[str, Any]],
    total_questions: Optional[int] = None,
    required_question_ids: Optional[Sequence[str]] = None,
) -> float:
    """
    QA-T62-03: Compute V0 K=1 greedy EX from a dedicated greedy predictions.jsonl file on cal-B
    (requiring 'question_id' and 'ex' fields). Raises ValueError if missing or malformed.
    """
    if not greedy_predictions:
        raise ValueError("cal_b_greedy_predictions is required and must be nonempty")

    seen: Dict[str, bool] = {}
    for idx, row in enumerate(greedy_predictions):
        if "question_id" not in row or row["question_id"] is None or not str(row["question_id"]).strip():
            raise ValueError(f"cal_b_greedy_predictions row {idx} is missing required field 'question_id'")
        if "ex" not in row or row["ex"] is None:
            raise ValueError(f"cal_b_greedy_predictions row {idx} is missing required field 'ex'")
        qid = str(row["question_id"])
        if qid in seen:
            raise ValueError(f"Duplicate question_id {qid!r} in cal_b_greedy_predictions")
        seen[qid] = _parse_binary_flag(row["ex"], "ex")

    if required_question_ids is not None:
        missing_qids = [qid for qid in required_question_ids if str(qid) not in seen]
        if missing_qids:
            raise ValueError(
                f"cal_b_greedy_predictions is missing {len(missing_qids)} question_ids from cal-B (e.g. {missing_qids[0]!r})"
            )

    n = int(total_questions) if total_questions is not None else len(seen)
    if n <= 0:
        raise ValueError("total_questions must be positive")
    if n < len(seen):
        raise ValueError(f"total_questions ({n}) cannot be smaller than greedy prediction count ({len(seen)})")

    correct_questions = sum(1 for ex_flag in seen.values() if ex_flag)
    return correct_questions / float(n)


def select_top_candidate_per_question(
    records: Sequence[Dict[str, Any]],
    scores: Sequence[float],
) -> Dict[str, Dict[str, Any]]:
    """
    QUC §8.2 / U34: For each question, select the candidate with the highest calibrated score;
    break score ties by smallest sample_idx.
    """
    if len(records) != len(scores):
        raise ValueError("records and scores must have the same length")
    clean_scores = _validate_finite_floats(scores, "scores")

    best_by_q: Dict[str, Dict[str, Any]] = {}
    for i, (row, sc) in enumerate(zip(records, clean_scores)):
        qkey = _question_key(row)
        s_idx = _sample_idx(row, i)
        correct = _is_correct(row)
        prev = best_by_q.get(qkey)
        if prev is None or (-sc, s_idx) < (-prev["score"], prev["sample_idx"]):
            best_by_q[qkey] = {
                "question_id": qkey,
                "sample_idx": s_idx,
                "score": sc,
                "correct": correct,
                "sql": str(row.get("sql", "")),
            }
    return best_by_q


def compute_risk_coverage_curve(
    records: Sequence[Dict[str, Any]],
    scores: Sequence[float],
    total_questions: Optional[int] = None,
    taus: Sequence[float] = TAU_GRID,
) -> List[Dict[str, Any]]:
    """
    Compute per-question risk-coverage points across tau grid (QUC §7 & §8.2).
    - coverage = answered_questions / n
    - risk = incorrect_among_answered / answered_questions (None when answered_questions == 0)
    - system1_ex = correct_among_answered / n (unanswered/abstained questions count as wrong)
    """
    best_by_q = select_top_candidate_per_question(records, scores)
    n = int(total_questions) if total_questions is not None else len(best_by_q)
    if n <= 0:
        raise ValueError("total_questions must be positive")
    if n < len(best_by_q):
        raise ValueError(f"total_questions ({n}) cannot be smaller than distinct questions in records ({len(best_by_q)})")

    top_items = list(best_by_q.values())
    curve: List[Dict[str, Any]] = []
    for tau in taus:
        t_val = float(tau)
        accepted = [item for item in top_items if item["score"] >= t_val]
        n_acc = len(accepted)
        n_corr = sum(1 for item in accepted if item["correct"])
        coverage = n_acc / float(n)
        risk = ((n_acc - n_corr) / float(n_acc)) if n_acc > 0 else None
        system1_ex = n_corr / float(n)
        curve.append({
            "tau": round(t_val, 2),
            "coverage": coverage,
            "risk": risk,
            "n_accepted": n_acc,
            "n_correct": n_corr,
            "n": n,
            "system1_ex": system1_ex,
        })
    return curve


def select_tau_from_cal_a(
    cal_a_records: Sequence[Dict[str, Any]],
    cal_a_logits: Sequence[float],
    cal_a_candidates: Sequence[Dict[str, Any]],
    db_dir: str,
    total_cal_a_questions: Optional[int] = None,
    min_coverage: float = 0.50,
    risk_factor: float = 0.80,
) -> Dict[str, Any]:
    """
    Fit temperature and select frozen threshold tau strictly on cal-A (QUC §8.2-8.5):
      - cal_a_records (decision_cal_a.jsonl) + cal_a_logits -> ECE, temperature scaling, risk-coverage curve.
      - cal_a_candidates (candidates_cal_a.jsonl) -> V1 majority vote EX over all K candidates (QA-T62-02).
    """
    if len(cal_a_records) != len(cal_a_logits):
        raise ValueError("cal_a_records and cal_a_logits must have the same length")
    if not cal_a_records:
        raise ValueError("cal_a_records must be nonempty")
    if not cal_a_candidates:
        raise ValueError("cal_a_candidates must be nonempty")
    _require_split(cal_a_records, "cal_a", "select_tau_from_cal_a(cal_a_records)")
    _require_split(cal_a_candidates, "cal_a", "select_tau_from_cal_a(cal_a_candidates)")
    valid_db_dir = _require_db_dir(db_dir)

    logits = _validate_finite_floats(cal_a_logits, "cal_a_logits")
    labels = [1 if _is_correct(r) else 0 for r in cal_a_records]

    # QUC §8.2: use compute_ece from src/evaluation/metrics.py (QA-T59-06) and fit_temperature
    ece_before = compute_ece(calibrate_probabilities(logits, 1.0), labels, 10)
    temperature, _ = fit_temperature(logits, labels)
    cal_a_probs = calibrate_probabilities(logits, temperature)
    ece_after = compute_ece(cal_a_probs, labels, 10)

    distinct_q = len({_question_key(r) for r in cal_a_records} | {_question_key(r) for r in cal_a_candidates})
    n_cal_a = int(total_cal_a_questions) if total_cal_a_questions is not None else distinct_q

    v1_ex_cal_a = compute_v1_majority_ex(cal_a_candidates, db_dir=valid_db_dir, total_questions=n_cal_a)
    risk_v1_cal_a = 1.0 - v1_ex_cal_a
    target_risk = risk_factor * risk_v1_cal_a

    curve_cal_a = compute_risk_coverage_curve(
        cal_a_records, cal_a_probs, total_questions=n_cal_a, taus=TAU_GRID
    )

    chosen_tau = None
    for pt in curve_cal_a:
        if pt["risk"] is not None and pt["risk"] <= target_risk + 1e-12 and pt["coverage"] >= min_coverage - 1e-12:
            chosen_tau = float(pt["tau"])
            break

    if chosen_tau is None:
        chosen_tau = 0.5
        note = "no feasible tau"
    else:
        note = "feasible"

    pt_085 = next(pt for pt in curve_cal_a if pt["tau"] == 0.85)

    calibration_json = {
        "temperature": float(temperature),
        "ece_before": float(ece_before),
        "ece_after": float(ece_after),
        "n_cal_a": int(n_cal_a),
        "n_bins": 10,
    }
    tau_json = {
        "tau": float(chosen_tau),
        "target_risk": float(target_risk),
        "tau_085_risk": pt_085["risk"],
        "tau_085_coverage": float(pt_085["coverage"]),
        "note": note,
    }
    return {
        "calibration": calibration_json,
        "tau_info": tau_json,
        "risk_coverage_cal_a": curve_cal_a,
        "v1_ex_cal_a": float(v1_ex_cal_a),
        "risk_v1_cal_a": float(risk_v1_cal_a),
    }


def evaluate_cal_b_with_frozen_tau(
    cal_b_records: Sequence[Dict[str, Any]],
    cal_b_logits: Sequence[float],
    cal_b_candidates: Sequence[Dict[str, Any]],
    cal_b_greedy_predictions: Sequence[Dict[str, Any]],
    temperature: float,
    tau: float,
    db_dir: str,
    total_cal_b_questions: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate frozen (temperature, tau) on cal-B for reporting only; never alters tau (QUC §8.5 & R48-1):
      - cal_b_records (decision_cal_b.jsonl) + cal_b_logits -> System-1 risk-coverage & system1_ex.
      - cal_b_candidates (candidates_cal_b.jsonl) -> V1 majority_vote_ex over all K candidates (QA-T62-02).
      - cal_b_greedy_predictions (V0 greedy predictions.jsonl) -> k1_greedy_ex (QA-T62-03).
    """
    if len(cal_b_records) != len(cal_b_logits):
        raise ValueError("cal_b_records and cal_b_logits must have the same length")
    if not cal_b_records:
        raise ValueError("cal_b_records must be nonempty")
    if not cal_b_candidates:
        raise ValueError("cal_b_candidates must be nonempty")
    _require_split(cal_b_records, "cal_b", "evaluate_cal_b_with_frozen_tau(cal_b_records)")
    _require_split(cal_b_candidates, "cal_b", "evaluate_cal_b_with_frozen_tau(cal_b_candidates)")
    valid_db_dir = _require_db_dir(db_dir)

    logits = _validate_finite_floats(cal_b_logits, "cal_b_logits")
    temp_val = _validate_finite_floats([temperature], "temperature")[0]
    tau_val = _validate_finite_floats([tau], "tau")[0]

    all_qids = sorted({_question_key(r) for r in cal_b_records} | {_question_key(r) for r in cal_b_candidates})
    n_cal_b = int(total_cal_b_questions) if total_cal_b_questions is not None else max(len(all_qids), len(cal_b_greedy_predictions))

    cal_b_probs = calibrate_probabilities(logits, temp_val)
    curve_cal_b = compute_risk_coverage_curve(
        cal_b_records, cal_b_probs, total_questions=n_cal_b, taus=TAU_GRID
    )
    eval_pt = compute_risk_coverage_curve(
        cal_b_records, cal_b_probs, total_questions=n_cal_b, taus=[tau_val]
    )[0]

    k1_ex = compute_k1_greedy_ex_from_predictions(
        cal_b_greedy_predictions,
        total_questions=n_cal_b,
        required_question_ids=all_qids,
    )
    v1_ex = compute_v1_majority_ex(cal_b_candidates, db_dir=valid_db_dir, total_questions=n_cal_b)

    validator_baselines = {
        "k1_greedy_ex": float(k1_ex),
        "majority_vote_ex": float(v1_ex),
        "system1_ex": float(eval_pt["system1_ex"]),
        "n": int(n_cal_b),
        "split": "cal_b",
    }
    return {
        "validator_baselines": validator_baselines,
        "risk_coverage_cal_b": curve_cal_b,
        "cal_b_at_tau": eval_pt,
    }


def _write_risk_coverage_csv(path: Path, curve: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tau", "coverage", "risk"])
        for pt in curve:
            risk_str = "" if pt["risk"] is None else f"{pt['risk']:.6f}"
            writer.writerow([f"{pt['tau']:.2f}", f"{pt['coverage']:.6f}", risk_str])


def run_s6_calibration_and_tau(
    cal_a_records: Sequence[Dict[str, Any]],
    cal_a_logits: Sequence[float],
    cal_a_candidates: Sequence[Dict[str, Any]],
    cal_b_records: Sequence[Dict[str, Any]],
    cal_b_logits: Sequence[float],
    cal_b_candidates: Sequence[Dict[str, Any]],
    cal_b_greedy_predictions: Sequence[Dict[str, Any]],
    output_dir: str,
    db_dir: str,
    total_cal_a_questions: Optional[int] = None,
    total_cal_b_questions: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run full S6.4 calibration & tau selection on cal-A, report on cal-B, and write artifacts:
      - calibration.json
      - risk_coverage_cal_a.csv
      - risk_coverage_cal_b.csv
      - tau.json (+ tau.json.sha256)
      - validator_baselines.json
    """
    valid_db_dir = _require_db_dir(db_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cal_a_res = select_tau_from_cal_a(
        cal_a_records=cal_a_records,
        cal_a_logits=cal_a_logits,
        cal_a_candidates=cal_a_candidates,
        db_dir=valid_db_dir,
        total_cal_a_questions=total_cal_a_questions,
    )
    cal_b_res = evaluate_cal_b_with_frozen_tau(
        cal_b_records=cal_b_records,
        cal_b_logits=cal_b_logits,
        cal_b_candidates=cal_b_candidates,
        cal_b_greedy_predictions=cal_b_greedy_predictions,
        temperature=cal_a_res["calibration"]["temperature"],
        tau=cal_a_res["tau_info"]["tau"],
        db_dir=valid_db_dir,
        total_cal_b_questions=total_cal_b_questions,
    )

    tau_path = out / "tau.json"
    tau_bytes = (json.dumps(cal_a_res["tau_info"], indent=2) + "\n").encode("utf-8")
    tau_path.write_bytes(tau_bytes)
    tau_sha256 = hashlib.sha256(tau_bytes).hexdigest()
    (out / "tau.json.sha256").write_text(f"{tau_sha256}  tau.json\n", encoding="utf-8")

    (out / "calibration.json").write_text(
        json.dumps(cal_a_res["calibration"], indent=2) + "\n", encoding="utf-8"
    )
    (out / "validator_baselines.json").write_text(
        json.dumps(cal_b_res["validator_baselines"], indent=2) + "\n", encoding="utf-8"
    )
    _write_risk_coverage_csv(out / "risk_coverage_cal_a.csv", cal_a_res["risk_coverage_cal_a"])
    _write_risk_coverage_csv(out / "risk_coverage_cal_b.csv", cal_b_res["risk_coverage_cal_b"])

    return {
        "calibration": cal_a_res["calibration"],
        "tau": cal_a_res["tau_info"],
        "tau_json_sha256": tau_sha256,
        "validator_baselines": cal_b_res["validator_baselines"],
        "output_dir": str(out),
    }
