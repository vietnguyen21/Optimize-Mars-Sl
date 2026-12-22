"""SQL candidates for System-1 (S2.2 script; real runs are S2.3, after U10, 14/12).

Spec: members/m2/PHIEU_W2.md section 4 (30/11/2026) and QUC 30/11/2026. Nothing new is decided here.
  * K = 4 samples per question, one CandidateGenerator.generate(..., num_candidates=1) call each,
    temperature 0.7, top_p 0.9, top_k 50 (repetition_penalty 1.0 inside the generator)   QUC s5, U5
  * seed_fn(42 + 1000*line + sample_idx) before every call; line = i of question_id
    <stem>:<i>, the 0-based line of the ORIGINAL file (train: of train.jsonl)              QUC s4, U5
  * prompt v2, built by CandidateGenerator from question, schema, evidence only; gold SQL is
    read only after every sample is written                                                QUC s11, s14 item 2
  * exec_ok = the SQL runs; exec_match = ok and gold ok and set(pred) == set(gold); 30 s     QUC s7
  * candidates_<split>.jsonl: exactly the 9 fields of QUC s11, in order                   QUC s11
  * no <answer>: sql "" (row kept, exec_ok false); prompt too long: no rows for that
    question, listed in too_long_<split>.jsonl                                              PHIEU_W2 4.2, 9 (c), (i)
  * decision_<split>.jsonl is built later by build_decision (S2.3)                          PHIEU_W2 4.5

  python scripts/generate_candidates.py --split cal_b --input <Drive>/data/cal_b.jsonl \\
      --checkpoint runs/<run_id>/train/sft_jepa_3b/checkpoint-<N> --schema-mode full \\
      --k 4 --out-dir <Drive>/runs/<run_id> --max-prompt-length <n>
  CPU mode (no model, no GPU; check numbers only):
  python scripts/generate_candidates.py --split cal_b --input <tmp>/cal_b.jsonl --checkpoint fake \\
      --schema-mode full --k 4 --out-dir /content/cands_cpu --max-prompt-length 2048 --db-dir data/mini --cpu-mode

BIRD-dev (--split bird_dev, ids test:<i>) runs only from the S5.4 cell of notebooks/05_end_to_end_evaluation.ipynb:
all 1,534 questions, --train-data required, no --limit, --ids-file or --cpu-mode, and never a decision file.

Rerunning the same command resumes from candidates_<split>.partial.jsonl. Finished files are never overwritten.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.evaluation.generator_only import _load_partial, read_jsonl_lf, sha256_file  # noqa: E402
from src.evaluation.metrics import compare_sql_results, execute_query_safely  # noqa: E402
from src.training.runtime import resolve_db, seed_everything  # noqa: E402

SEED = 42
K = 4
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.0}
TIMEOUT_S = 30.0
PROMPT_FORMAT = "v2"
DRIVE_ROOT = "/content/drive/MyDrive/Text2SQL_Colab"
SPLIT_FILE = {"train": "train", "cal_a": "retrieval_dev", "cal_b": "cal_b", "bird_dev": "test"}
CANDIDATE_FIELDS = ("question_id", "db_id", "split", "generator_checkpoint", "sample_idx", "sql",
                    "exec_ok", "exec_match", "seed")
PARTIAL_FIELDS = ("question_id", "db_id", "split", "generator_checkpoint", "sample_idx", "sql", "seed")
DECISION_FIELDS = ("question_id", "db_id", "split", "question", "schema", "sql", "label",
                   "generator_checkpoint", "sample_idx", "seed")
GOLD_KEYS = ("SQL", "gold_sql")
REQUIRED_META = ("checkpoint", "commit", "schema_mode", "max_prompt_length", "prompt_format",
                 "input_sha256", "ids_sha256", "db_dir", "cpu_mode")
CPU_MODE_SQL = ("SELECT COUNT(*) FROM sqlite_master", "SELECT nope FROM missing_table", "")


# --------------------------------------------------------------------------- QUC s6 item 8 (verbatim)

def nested_lines(n):
    p = list(range(n)); random.Random(42).shuffle(p); return p  # noqa: E702


def n_system1(t):  # U20: K=4 mỗi câu train; 4060 = 4 x (662 + 353) lần sinh cal-A và cal-B
    return max(300, min(1500, math.floor((14 * 3600 / t - 4060) / 4)))


def sample_seed(line: int, sample_idx: int) -> int:
    """QUC s4 / U5: set before every sample."""
    return SEED + 1000 * line + sample_idx


# --------------------------------------------------------------------------- input

def row_line(question_id, stem: str) -> int:
    """i of '<stem>:<i>'; any other stem or form stops the run (QUC s3.4)."""
    head, _, idx = str(question_id).rpartition(":")
    if head != stem or not idx.isdigit() or (len(idx) > 1 and idx[0] == "0"):
        raise ValueError(f"question_id {question_id!r} is not {stem}:<line> (QUC s3.4)")
    return int(idx)


def load_input(split: str, path, ids: Optional[List[str]] = None, limit: Optional[int] = None) -> List[Dict]:
    """Rows of one split with question_id = row id of the ORIGINAL file.

    train  the Arctic-filtered file; its question_id must already be train:<i>.
    cal_a  retrieval_dev.jsonl, cal_b cal_b.jsonl: id = <stem>:<line> (generator_only.py:292).
    bird_dev  test.jsonl, same id rule, whole file only, behind the NB05 S5.4 gate.
    ids    keep these question_ids, in this order (--ids-file); limit: the first N (--limit)."""
    if split not in SPLIT_FILE:
        raise ValueError(f"split must be one of {sorted(SPLIT_FILE)}")
    stem = SPLIT_FILE[split]
    if split == "bird_dev":
        from scripts.eval_generator_only import check_nb05_s54_gate, verified_bird_dev
        check_nb05_s54_gate()
        if ids is not None or limit is not None:
            raise SystemExit("--limit and --ids-file are forbidden for --split bird_dev (no partial runs on test.jsonl)")
        rows = verified_bird_dev(Path(path))[0]
    else:
        rows = read_jsonl_lf(path)
    if split == "train":
        if any("question_id" not in r for r in rows):
            raise ValueError(f"{path}: train rows must carry question_id train:<i> (Arctic-filtered file)")
        for r in rows:
            row_line(r["question_id"], stem)
    else:
        if Path(path).stem != stem:
            raise ValueError(f"split {split} reads {stem}.jsonl, not {Path(path).name}")
        rows = [dict(r, question_id=f"{stem}:{i}") for i, r in enumerate(rows)]
    by_id = {r["question_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"{path}: repeated question_id")
    if ids is not None:
        if len(set(ids)) != len(ids):
            raise ValueError("ids file repeats a question_id")
        missing = [q for q in ids if q not in by_id]
        if missing:
            raise ValueError(f"ids not in {path}: {missing[:3]}")
        rows = [by_id[q] for q in ids]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be >= 1")
        rows = rows[:limit]
    if not rows:
        raise ValueError("no questions")
    return rows


def triggered_rows(rows: List[Dict], v0_path) -> List[Dict]:
    """The rows V0-F regenerates, in input order: same trigger as the scorer, on a V0 file that holds
    exactly these questions."""
    from scripts.eval_validator_baselines import v0f_triggers
    questions = [{"question_id": r["question_id"], "db_id": r["db_id"], "sample_idx": None, "ex": False} for r in rows]
    matched = v0f_triggers(questions, read_jsonl_lf(v0_path), expected_n=len(rows))
    keep = {m["question_id"] for m in matched if m["triggered"]}
    return [r for r in rows if r["question_id"] in keep]


def read_ids_file(path) -> List[str]:
    """One question_id per line, LF only (QUC s3.4)."""
    parts = Path(path).read_bytes().split(b"\n")
    if parts and parts[-1] == b"":
        parts.pop()
    ids = [p.decode("utf-8") for p in parts]
    if any(not q.strip() or q != q.strip() for q in ids):
        raise ValueError(f"{path}: blank line or spaces around an id")
    return ids


def train_subset_ids(filtered_path, n_questions: int) -> List[str]:
    """QUC s6 item 8: p = nested_lines(n) on the lines of the filtered file, p[0..N-1] -> question_id."""
    rows = read_jsonl_lf(filtered_path)
    if not 1 <= n_questions <= len(rows):
        raise ValueError(f"N = {n_questions} outside 1..{len(rows)}")
    ids = [r["question_id"] for r in rows]
    for q in ids:
        row_line(q, "train")
    return [ids[j] for j in nested_lines(len(rows))[:n_questions]]


def ids_sha256(ids: List[str]) -> str:
    return hashlib.sha256("".join(f"{q}\n" for q in ids).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- contract check (CONTRACTS s5)

FIELDS = {
    "arctic_filter": {"question_id": "id", "db_id": "str", "reason": "str", "gold_runtime_s": "num",
                      "n_rows": "int?", "gold_runtime_rerun_s": "num?"},
    "leakage_report": {"pairs_checked": "int", "exact_question_dup": "int", "exact_sql_dup": "int",
                       "near_dup_threshold": "num", "near_dups": "list", "gold_in_prompt_hits": "int"},
    "s_prime": {"question_id": "id", "db_id": "str", "tables": "list", "columns": "list", "join_edges": "list",
                "retriever_checkpoint": "str", "commit": "str"},
    "candidates": dict(zip(CANDIDATE_FIELDS, ("id", "str", "str", "str", "int", "str", "bool", "bool", "int"))),
    "decision": dict(zip(DECISION_FIELDS, ("id", "str", "str", "str", "str", "str", "int", "str", "int", "int"))),
}
EXACT = {"candidates": CANDIDATE_FIELDS, "decision": DECISION_FIELDS}  # no other key, this order
UNIQUE = {"arctic_filter": ("question_id",), "s_prime": ("question_id",),
          "candidates": ("question_id", "sample_idx"), "decision": ("question_id", "sql")}
ID = re.compile(r"^([a-z_]+):(0|[1-9][0-9]*)$")


def _type_ok(v, t: str) -> bool:
    is_int = isinstance(v, int) and not isinstance(v, bool)
    return {"str": isinstance(v, str), "int": is_int, "num": is_int or isinstance(v, float),
            "bool": isinstance(v, bool), "list": isinstance(v, list), "int?": v is None or is_int,
            "num?": v is None or is_int or isinstance(v, float),
            "id": isinstance(v, str) and bool(ID.match(v))}[t]


def check_rows(kind: str, rows: List[Dict], sources: Optional[Dict[str, List[str]]] = None,
               k: Optional[int] = None) -> None:
    """Raises ValueError listing every row that breaks CONTRACTS (fields, types, unique keys,
    split <-> row id, k samples per question, exec_match => exec_ok, labels 0 and 1).
    sources: {stem: [db_id of line 0, 1, ...]} of the original files (read with read_jsonl_lf)."""
    if kind not in FIELDS:
        raise ValueError(f"kind must be one of {sorted(FIELDS)}")
    if not rows:
        raise ValueError(f"{kind}: no rows")
    errs, seen, per_q, labels = [], set(), {}, set()
    for n, r in enumerate(rows):
        bad = [f for f, t in FIELDS[kind].items() if f not in r or not _type_ok(r[f], t)]
        if bad:
            errs.append(f"row {n}: missing or wrong type {bad}")
            continue
        if kind in EXACT and tuple(r) != EXACT[kind]:
            errs.append(f"row {n}: keys {list(r)} are not exactly {list(EXACT[kind])}")
        if kind == "leakage_report":
            continue
        if kind in UNIQUE:
            key = tuple(r[f] for f in UNIQUE[kind])
            if key in seen:
                errs.append(f"row {n}: repeated {UNIQUE[kind]}")
            seen.add(key)
        q = r["question_id"]
        stem, i = ID.match(q).group(1), int(ID.match(q).group(2))
        if kind == "arctic_filter" and stem != "train":
            errs.append(f"row {n}: {q} is not a train row")
        if "split" in r and SPLIT_FILE.get(r["split"]) != stem:
            errs.append(f"row {n}: split {r['split']} does not match {q}")
        if sources is not None and (stem not in sources or i >= len(sources[stem]) or sources[stem][i] != r["db_id"]):
            errs.append(f"row {n}: {q} is not in the original file or has another db_id")
        if kind == "arctic_filter":
            if r["reason"] not in ("empty", "slow", "error"):
                errs.append(f"row {n}: reason {r['reason']}")
            if r["reason"] == "slow" and r["gold_runtime_rerun_s"] is None:
                errs.append(f"row {n}: slow without a rerun (U33)")
            if r["reason"] == "empty" and r["n_rows"] != 0:
                errs.append(f"row {n}: empty with n_rows != 0")
        if kind == "s_prime":
            edges_ok = all(isinstance(e, list) and len(e) == 2 for e in r["join_edges"])
            names = r["columns"] + ([c for e in r["join_edges"] for c in e] if edges_ok else [])
            if not edges_ok or not r["tables"]:
                errs.append(f"row {n}: empty tables or malformed join_edges")
            elif any(not isinstance(c, str) or not any(c.startswith(f"{t}.") for t in r["tables"]) for c in names):
                errs.append(f"row {n}: column or edge outside tables (prefix match, never split('.'))")
            if len(r["commit"]) != 40:
                errs.append(f"row {n}: commit is not 40 characters")
        if kind == "candidates":
            per_q[q] = per_q.get(q, 0) + 1
            if r["sample_idx"] < 0 or (k is not None and r["sample_idx"] >= k):
                errs.append(f"row {n}: sample_idx {r['sample_idx']} outside 0..k-1")
            if r["exec_match"] and not r["exec_ok"]:
                errs.append(f"row {n}: exec_match without exec_ok")
        if kind == "decision":
            labels.add(r["label"])
            if r["label"] not in (0, 1) or not r["sql"].strip() or not r["schema"].strip():
                errs.append(f"row {n}: label, sql or schema not valid")
    if kind == "candidates":
        counts = set(per_q.values())
        if (k is not None and counts - {k}) or len(counts) > 1:
            errs.append(f"samples per question {sorted(counts)}, expected {k if k is not None else 'equal'}")
    if kind == "decision" and not {0, 1} <= labels:
        errs.append(f"decision needs both labels 0 and 1, found {sorted(labels)}")
    if errs:
        raise ValueError(f"{kind}: {len(errs)} contract errors: " + "; ".join(errs[:10]))


# --------------------------------------------------------------------------- generation and scoring

def _names(split: str) -> Dict[str, str]:
    return {"partial": f"candidates_{split}.partial.jsonl", "candidates": f"candidates_{split}.jsonl",
            "too_long": f"too_long_{split}.jsonl", "gold_error": f"gold_error_{split}.jsonl",
            "summary": f"summary_{split}.json", "meta": f"meta_{split}.json"}


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def _append(sink, row: Dict) -> None:
    sink.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    sink.flush()
    os.fsync(sink.fileno())


def _safe_row(row: Dict) -> Dict:
    """What schema_fn may see: never the gold SQL."""
    return {key: row[key] for key in ("question_id", "db_id", "question", "evidence") if key in row}


def generate_candidates(rows, split, generator, schema_fn, out_dir, meta, k=K, seed_fn=seed_everything) -> dict:
    """For every question and sample_idx 0..k-1: seed_fn(42 + 1000*line + sample_idx), then exactly one
    generator.generate(GenerationInput(...), num_candidates=1). The gold SQL is not read until every
    sample is written; then every SQL is run once (30 s) and candidates_<split>.jsonl is written once.

    rows       from load_input (question_id <stem>:<i>, question, evidence, db_id, SQL).
    generator  CandidateGenerator (prompt v2) or the CPU-mode stand-in.
    schema_fn  (row without SQL) -> schema text given to the generator (full or S').
    meta       checkpoint, commit, schema_mode, max_prompt_length, prompt_format, input_sha256,
               ids_sha256, db_dir, cpu_mode. A rerun with a different meta stops.
    Returns the summary (also written to summary_<split>.json)."""
    from src.common.schemas import CompactSubSchema, GenerationInput
    from src.evaluation.candidate_generator import PromptTooLongError
    started = time.perf_counter()
    if split not in SPLIT_FILE:
        raise ValueError(f"split must be one of {sorted(SPLIT_FILE)}")
    missing = [key for key in REQUIRED_META if key not in meta]
    if missing:
        raise ValueError(f"meta lacks {missing}")
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if not rows and "v0_predictions_sha256" not in meta:  # V0-F may have nothing to regenerate
        raise ValueError("no questions")
    stem = SPLIT_FILE[split]
    qids = [r["question_id"] for r in rows]
    if len(set(qids)) != len(qids):
        raise ValueError("repeated question_id")
    lines = {r["question_id"]: row_line(r["question_id"], stem) for r in rows}
    # resolve_db raises FileNotFoundError for a missing database; a hand-built path would make
    # execute_query_safely answer "Database not found" and silently label everything false.
    dbs = {r["question_id"]: resolve_db(meta["db_dir"], r["db_id"]) for r in rows}
    checkpoint = meta["checkpoint"]

    out, names = Path(out_dir), _names(split)
    out.mkdir(parents=True, exist_ok=True)
    for key in ("candidates", "gold_error", "summary"):
        if (out / names[key]).exists():
            raise FileExistsError(f"{out / names[key]} exists: this split is finished; use a new --out-dir")
    meta = dict(meta, split=split, k=k, sampling=SAMPLING, timeout_s=TIMEOUT_S, n_questions=len(rows))
    meta_path = out / names["meta"]
    if meta_path.exists():
        if _canon(json.loads(meta_path.read_text("utf-8"))) != _canon(meta):
            raise ValueError(f"{meta_path} differs from this run; restore the settings or use a new --out-dir")
    else:
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ---- generation: question, evidence and schema only
    partial_path, too_long_path = out / names["partial"], out / names["too_long"]
    done = {}
    for p in _load_partial(partial_path):
        if tuple(p) != PARTIAL_FIELDS or p["question_id"] not in lines or p["split"] != split:
            raise ValueError(f"{partial_path} holds a row from another run: {p}")
        done[(p["question_id"], p["sample_idx"])] = p
    too_long = {}
    for p in _load_partial(too_long_path):
        if p["question_id"] not in lines:
            raise ValueError(f"{too_long_path} holds a question outside this run: {p}")
        too_long[p["question_id"]] = p
    n_calls, gen_s = 0, 0.0
    with open(partial_path, "ab") as sink, open(too_long_path, "ab") as long_sink:
        for row in rows:
            qid = row["question_id"]
            if qid in too_long or all((qid, i) in done for i in range(k)):
                continue
            safe = _safe_row(row)
            schema = schema_fn(safe)
            inp = GenerationInput(question=safe["question"], evidence=safe.get("evidence") or "",
                                  sub_schema=CompactSubSchema(db_id=safe["db_id"], selected_tables=[],
                                                              selected_columns={}, ddl_statements=schema),
                                  temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"],
                                  top_k=SAMPLING["top_k"])
            for idx in range(k):
                if (qid, idx) in done:
                    continue
                seed = sample_seed(lines[qid], idx)
                seed_fn(seed)
                t0 = time.perf_counter()
                try:
                    cands = generator.generate(inp, num_candidates=1)
                except PromptTooLongError:
                    too_long[qid] = {"question_id": qid, "db_id": row["db_id"], "split": split}
                    _append(long_sink, too_long[qid])
                    break
                gen_s += time.perf_counter() - t0
                n_calls += 1
                if len(cands) != 1:
                    raise ValueError(f"generate(num_candidates=1) returned {len(cands)} candidates")
                rec = {"question_id": qid, "db_id": row["db_id"], "split": split, "generator_checkpoint": checkpoint,
                       "sample_idx": idx, "sql": str(cands[0].sql or ""), "seed": seed}
                _append(sink, rec)
                done[(qid, idx)] = rec

    # ---- scoring: the only place the gold SQL is read
    candidates, gold_errors = [], []
    for row in rows:
        qid = row["question_id"]
        if qid in too_long:
            continue
        gold = row.get("SQL")
        if not gold:
            raise ValueError(f"{qid} has no gold SQL for scoring")
        gold_ok, gold_res = execute_query_safely(gold, dbs[qid], TIMEOUT_S)
        if not gold_ok:
            gold_errors.append({"question_id": qid, "db_id": row["db_id"], "split": split, "error": str(gold_res)[:300]})
        for idx in range(k):
            s = done[(qid, idx)]
            ok, res = execute_query_safely(s["sql"], dbs[qid], TIMEOUT_S)
            match = bool(ok and gold_ok and compare_sql_results(res, gold_res))
            candidates.append({"question_id": qid, "db_id": row["db_id"], "split": split,
                               "generator_checkpoint": checkpoint, "sample_idx": idx, "sql": s["sql"],
                               "exec_ok": bool(ok), "exec_match": match, "seed": s["seed"]})
    if candidates:
        check_rows("candidates", candidates, k=k)
    n_c = len(candidates)
    summary = {"split": split, "n_questions": len(rows), "k": k, "n_candidates": n_c,
               "pct_exec_ok": 100.0 * sum(c["exec_ok"] for c in candidates) / n_c if n_c else None,
               "pct_exec_match": 100.0 * sum(c["exec_match"] for c in candidates) / n_c if n_c else None,
               "n_too_long": len(too_long), "n_empty_sql": sum(not c["sql"].strip() for c in candidates),
               "n_gold_error": len(gold_errors), "checkpoint": checkpoint, "commit": meta["commit"],
               "seed": SEED, "wall_s": round(time.perf_counter() - started, 3), "cpu_mode": bool(meta["cpu_mode"]),
               "n_generate_calls": n_calls, "gen_s_per_call": round(gen_s / n_calls, 4) if n_calls else None,
               "schema_mode": meta["schema_mode"], "max_prompt_length": meta["max_prompt_length"]}
    # Exclusive creation: a finished file is never replaced.
    with open(out / names["candidates"], "x", encoding="utf-8", newline="\n") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(out / names["gold_error"], "x", encoding="utf-8", newline="\n") as f:
        for g in gold_errors:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    summary["candidates_sha256"] = sha256_file(out / names["candidates"])
    with open(out / names["summary"], "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


# --------------------------------------------------------------------------- decision (S2.3)

def build_decision(candidates_path, input_path, schema_fn, out_path) -> dict:
    """decision_<split>.jsonl for S6 from a finished candidates file.

    label = int(exec_match); rows with empty sql or empty schema are dropped (counted); an identical SQL
    repeated within a question is kept once (smallest sample_idx); questions whose gold SQL failed
    (gold_error_<split>.jsonl next to the candidates) are left out and counted; no gold SQL is added;
    the file needs both labels. schema = schema_fn(row without SQL), the text the generator was given."""
    cands = read_jsonl_lf(candidates_path)
    check_rows("candidates", cands)
    splits = {c["split"] for c in cands}
    if len(splits) != 1:
        raise ValueError(f"{candidates_path}: mixed splits {sorted(splits)}")
    split = splits.pop()
    if split == "bird_dev":
        raise ValueError("decision files are never built from bird_dev (System-1 does not see the test split)")
    gold_error_path = Path(candidates_path).parent / _names(split)["gold_error"]
    if not gold_error_path.exists():
        raise FileNotFoundError(f"{gold_error_path} is missing: the candidates run did not finish")
    gold_errors = {g["question_id"] for g in read_jsonl_lf(gold_error_path)}
    rows = {r["question_id"]: r for r in load_input(split, input_path)}
    order = {q: n for n, q in enumerate(rows)}
    unknown = {c["question_id"] for c in cands} - set(rows)
    if unknown:
        raise ValueError(f"candidates not in {input_path}: {sorted(unknown)[:3]}")
    cands.sort(key=lambda c: (order[c["question_id"]], c["sample_idx"]))
    out, seen, schemas = [], set(), {}
    counts = {"n_candidates": len(cands), "n_empty_sql_dropped": 0, "n_empty_schema_dropped": 0,
              "n_duplicate_dropped": 0, "n_gold_error_dropped": 0}
    dropped_q = set()
    for c in cands:
        qid = c["question_id"]
        if qid in gold_errors:
            dropped_q.add(qid)
            continue
        if not c["sql"].strip():
            counts["n_empty_sql_dropped"] += 1
            continue
        if (qid, c["sql"]) in seen:
            counts["n_duplicate_dropped"] += 1
            continue
        if qid not in schemas:
            schemas[qid] = schema_fn(_safe_row(rows[qid]))
        if not schemas[qid].strip():
            counts["n_empty_schema_dropped"] += 1
            continue
        seen.add((qid, c["sql"]))
        out.append({"question_id": qid, "db_id": c["db_id"], "split": split, "question": rows[qid]["question"],
                    "schema": schemas[qid], "sql": c["sql"], "label": int(c["exec_match"]),
                    "generator_checkpoint": c["generator_checkpoint"], "sample_idx": c["sample_idx"],
                    "seed": c["seed"]})
    counts["n_gold_error_dropped"] = len(dropped_q)
    check_rows("decision", out)
    with open(out_path, "x", encoding="utf-8", newline="\n") as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    labels = [d["label"] for d in out]
    counts.update(n_decision=len(out), n_label_1=sum(labels), n_label_0=len(labels) - sum(labels),
                  decision_sha256=sha256_file(out_path))
    return counts


# --------------------------------------------------------------------------- CPU mode

class CpuModeGenerator:
    """--cpu-mode stand-in for the model: fixed SQL in turn (runs, fails, empty), never the gold.
    Only to check the pipeline; its numbers are not results (QUC s14 item 3)."""

    def __init__(self):
        self.n = 0

    def generate(self, prompt_or_input, gold_sql=None, num_candidates=None, **kw):
        from src.common.schemas import SQLCandidate
        if gold_sql is not None:
            raise ValueError("Gold SQL is forbidden during candidate generation")
        sql = CPU_MODE_SQL[self.n % len(CPU_MODE_SQL)]
        self.n += 1
        return [SQLCandidate(candidate_id=0, sql=sql)]


# --------------------------------------------------------------------------- command line

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, choices=sorted(SPLIT_FILE))
    p.add_argument("--input", required=True, help="train_filtered.jsonl, retrieval_dev.jsonl, cal_b.jsonl or test.jsonl")
    p.add_argument("--checkpoint", required=True,
                   help="runs/<run_id>/train/sft_jepa_3b/checkpoint-<N>, relative to MyDrive/Text2SQL_Colab/")
    p.add_argument("--schema-mode", required=True, choices=["full", "sprime"])
    p.add_argument("--sprime-file", help="s_prime_<split>.jsonl from S1 (schema-mode sprime)")
    p.add_argument("--k", type=int, default=K)
    p.add_argument("--out-dir", required=True, help="<Drive>/runs/<run_id>")
    p.add_argument("--max-prompt-length", type=int, required=True)
    p.add_argument("--ids-file", help="one question_id per line, in this order")
    p.add_argument("--limit", type=int, help="first N ids; written to <out-dir>/limit_<N>/")
    p.add_argument("--train-data", nargs="+", help="train JSONL path(s) for the overlap check (bird_dev only, required)")
    p.add_argument("--triggered-by", help="V0 predictions.jsonl (bird_dev only): only the questions whose V0 SQL "
                                          "did not run (V0-F); written to <out-dir>/triggered/")
    p.add_argument("--db-dir", default="/content/bird_db")
    p.add_argument("--device", help="default cuda:0 if available, else cpu")
    p.add_argument("--cpu-mode", action="store_true", help="fake generator, no model; check numbers only")
    a = p.parse_args(argv)
    if a.schema_mode == "sprime" and not a.sprime_file:
        raise SystemExit("--sprime-file is required for --schema-mode sprime")
    if a.schema_mode == "full" and a.sprime_file:
        raise SystemExit("--sprime-file is only read with --schema-mode sprime; drop it or use sprime")
    if Path(a.checkpoint).is_absolute():
        raise SystemExit("--checkpoint is relative to MyDrive/Text2SQL_Colab/ (CHECKPOINTS column 'checkpoint path')")

    if a.split == "bird_dev" and a.cpu_mode:
        raise SystemExit("--cpu-mode is forbidden for --split bird_dev (no check runs on test.jsonl)")
    if (a.split == "bird_dev") != bool(a.train_data):
        raise SystemExit("--train-data is required for --split bird_dev and only read there")
    if a.triggered_by and a.split != "bird_dev":
        raise SystemExit("--triggered-by is only allowed with --split bird_dev")

    from scripts.colab.run_stage import LOCAL_DB_DIR, code_provenance, ensure_databases
    from src.evaluation.generator_only import full_schema, load_sprime, make_sprime_schema_fn
    ids = read_ids_file(a.ids_file) if a.ids_file else None
    rows = load_input(a.split, a.input, ids, a.limit)
    if a.split == "bird_dev":  # same checks as the K=1 run, before anything is written
        from scripts.eval_generator_only import (BIRD_DEV_NUM_DBS, check_sprime_coverage,
                                                 check_train_eval_no_overlap, load_sprime_entries)
        check_train_eval_no_overlap([Path(t) for t in a.train_data], rows)
        if a.schema_mode == "sprime":
            check_sprime_coverage(load_sprime_entries(a.sprime_file), rows, expected_dbs=BIRD_DEV_NUM_DBS)
    if a.triggered_by:  # after the checks above, which need the full split
        rows = triggered_rows(rows, a.triggered_by)

    out_dir = Path(a.out_dir)
    if a.cpu_mode:
        out_dir = out_dir / "cpu_mode"
    if a.limit:
        out_dir = out_dir / f"limit_{a.limit}"
    if a.triggered_by:  # never shares a folder with a full run
        out_dir = out_dir / "triggered"
    provenance = code_provenance()
    launches = sorted(out_dir.glob(f"launch-{a.split}-*.json"))
    if (out_dir / _names(a.split)["partial"]).exists() and launches:
        previous = json.loads(launches[-1].read_text()).get("code_hash")
        if previous != provenance["code_hash"]:
            raise SystemExit(f"Refusing to resume {out_dir}: code_hash {previous} != {provenance['code_hash']}. "
                             "Restore that code or use a new --out-dir.")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"launch-{a.split}-{stamp}.json").write_text(json.dumps(
        {"stage": "candidates", "argv": sys.argv[1:] if argv is None else list(argv), **provenance,
         "started": stamp}, indent=2))

    if not a.cpu_mode and Path(a.db_dir).resolve() == Path(LOCAL_DB_DIR).resolve():
        ensure_databases(DRIVE_ROOT)  # rebuilds /content/bird_db from the BIRD zips on Drive
    if a.schema_mode == "sprime":
        sprime = make_sprime_schema_fn(load_sprime(a.sprime_file), a.db_dir)
        schema_fn = lambda row: sprime(row, row["question_id"])  # noqa: E731
    else:
        schema_fn = lambda row: full_schema(row, a.db_dir)  # noqa: E731

    if a.cpu_mode:
        generator = CpuModeGenerator()
    else:
        # Never falls back to CPU mode: a missing or wrong checkpoint stops here (QUC s14 item 2).
        import torch
        from src.evaluation.candidate_generator import CandidateGenerator
        from src.training.runtime import check_prompt_format, load_causal_model
        path = str(Path(DRIVE_ROOT) / a.checkpoint)
        check_prompt_format(path, PROMPT_FORMAT)
        device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        model, tokenizer = load_causal_model(path, training=False, device=device)
        generator = CandidateGenerator(model, tokenizer, max_prompt_length=a.max_prompt_length,
                                       prompt_format=PROMPT_FORMAT)
    meta = {"checkpoint": a.checkpoint, "commit": provenance["commit"], "schema_mode": a.schema_mode,
            "sprime_file": a.sprime_file, "max_prompt_length": a.max_prompt_length, "prompt_format": PROMPT_FORMAT,
            "input_sha256": sha256_file(a.input), "ids_sha256": ids_sha256([r["question_id"] for r in rows]),
            "ids_file": a.ids_file, "limit": a.limit, "db_dir": a.db_dir, "cpu_mode": a.cpu_mode}
    if a.triggered_by:  # part of the resume check
        meta["v0_predictions_sha256"] = sha256_file(a.triggered_by)
    summary = generate_candidates(rows, a.split, generator, schema_fn, str(out_dir), meta, k=a.k)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if a.cpu_mode or a.limit or provenance["dirty"]:
        print("NOTE: CPU mode, --limit or a dirty tree: check numbers only, not results (QUC s2.4, s14).")
    return summary


if __name__ == "__main__":
    main()
