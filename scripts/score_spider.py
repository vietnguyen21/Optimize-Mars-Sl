"""Score stored Spider predictions, one prediction per question, under three rules (T105).

  ex         the pipeline's own EX: set(pred rows) == set(gold rows)
  exec_eval  the default rule of the official Spider exec_eval on the one released database: DISTINCT removed from both
             queries, rows as a multiset, any column order, row order only if the gold has ORDER BY, undecodable bytes
             ignored. This is not test-suite accuracy.
  mars_row   the row rule of the public MARS-SQL script: equal number of distinct rows, and every predicted row is
             contained in a gold row of its own (any column order, a subset of the columns is enough)

Every query gets 30 s. An empty or failing prediction is wrong under all rules; a failing gold stops the script.

Usage:
  python scripts/score_spider.py --data <dir>/spider_test.jsonl --db-dir <dir> --arm b4=<predictions.jsonl> \\
      --arm b1=<predictions.jsonl> --out scores.json
"""
import argparse
import json
import re
import sqlite3
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.eval_s53_stats import (mcnemar_exact_binomial, read_jsonl_lf, resolve_db_path,  # noqa: E402
                                    validate_predictions)
from scripts.prepare_spider import sha256_file, verified_rows  # noqa: E402

try:
    import resource  # noqa: F401
except ImportError:  # Windows: src.evaluation.metrics imports it for memory figures only.
    sys.modules["resource"] = types.ModuleType("resource")
    from src.evaluation.metrics import compare_sql_results, execute_query_safely
    del sys.modules["resource"]
else:
    from src.evaluation.metrics import compare_sql_results, execute_query_safely

TIMEOUT_S = 30.0
RULES = ("ex", "exec_eval", "mars_row")
Rows = List[Tuple[Any, ...]]

# Literals, quoted names and comments are matched whole, so DISTINCT and ";" inside them stay.
_SQL_TOKEN = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*.*?\*/|\w+|;|.", re.S)


# --------------------------------------------------------------------------- exec_eval

def exec_eval_sql(sql: str) -> str:
    """The query as exec_eval runs it: split operators joined, first statement only, DISTINCT removed."""
    sql = sql.replace("> =", ">=").replace("< =", "<=").replace("! =", "!=")
    kept = []
    for token in _SQL_TOKEN.findall(sql):
        if token.lower() != "distinct":
            kept.append(token)
        if token == ";":
            break
    return re.sub(r"YEAR\s*\(\s*CURDATE\s*\(\s*\)\s*\)\s*", "2020", "".join(kept), flags=re.IGNORECASE)


def execute_lenient(sql: str, db_path: Path) -> Tuple[bool, Any]:
    """execute_query_safely with undecodable bytes ignored, which that function cannot do."""
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=TIMEOUT_S)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.text_factory = lambda raw: raw.decode(errors="ignore")
        deadline = time.monotonic() + TIMEOUT_S
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        cursor = conn.execute(sql)
        return (False, "no result set") if cursor.description is None else (True, cursor.fetchall())
    except Exception as err:
        return False, str(err)
    finally:
        conn.close()


def _unordered(row: Tuple[Any, ...]) -> Tuple[Any, ...]:
    return tuple(sorted(row, key=lambda value: str(value) + str(type(value))))


def exec_eval_match(gold: Rows, pred: Rows, order_matters: bool) -> bool:
    """result_eq of exec_eval. Columns are matched one at a time, so the sampled pruning there is not needed."""
    if not gold and not pred:
        return True
    if len(gold) != len(pred) or len(gold[0]) != len(pred[0]):
        return False
    left, right = [_unordered(row) for row in gold], [_unordered(row) for row in pred]
    if (left != right) if order_matters else (set(left) != set(right)):
        return False
    gold_columns, pred_columns = list(zip(*gold)), list(zip(*pred))

    def extend(order: List[int]) -> bool:
        size = len(order)
        if size:
            left_rows, right_rows = list(zip(*gold_columns[:size])), list(zip(*(pred_columns[i] for i in order)))
            if (left_rows != right_rows) if order_matters else (Counter(left_rows) != Counter(right_rows)):
                return False
        return size == len(gold_columns) or any(
            extend(order + [i]) for i in range(len(pred_columns)) if i not in order)

    return extend([])


# --------------------------------------------------------------------------- mars_row

def mars_row_match(gold: Rows, pred: Rows) -> bool:
    """advanced_result_compare of the MARS-SQL script. Its greedy pairing follows set order, which changes between
    runs; here both sides are sorted, so the result is fixed."""
    if set(gold) == set(pred):
        return True
    pred_rows, free = sorted(set(pred), key=repr), sorted(set(gold), key=repr)
    if len(pred_rows) != len(free):
        return False
    free_counts = [Counter(row) for row in free]
    for row in pred_rows:
        wanted = Counter(row)
        index = next((i for i, have in enumerate(free_counts)
                      if all(have[value] >= count for value, count in wanted.items())), None)
        if index is None:
            return False
        del free_counts[index]
    return True


# --------------------------------------------------------------------------- scoring

def run_gold(sql: str, db_path: Path) -> Tuple[Rows, Rows]:
    """Gold rows as stored and as exec_eval runs them."""
    results = execute_query_safely(sql, str(db_path), TIMEOUT_S), execute_lenient(exec_eval_sql(sql), db_path)
    for ok, rows in results:
        if not ok:
            raise ValueError(f"Gold SQL fails on {db_path.name}: {rows}: {sql}")
    return results[0][1], results[1][1]


def score_prediction(sql: str, gold_sql: str, gold: Tuple[Rows, Rows], db_path: Path) -> Dict[str, bool]:
    if not sql.strip():
        return dict.fromkeys(RULES, False)
    ok, rows = execute_query_safely(sql, str(db_path), TIMEOUT_S)
    lenient_ok, lenient_rows = execute_lenient(exec_eval_sql(sql), db_path)
    return {"ex": ok and compare_sql_results(rows, gold[0]),
            "exec_eval": lenient_ok and exec_eval_match(gold[1], lenient_rows, "order by" in exec_eval_sql(gold_sql).lower()),
            "mars_row": ok and mars_row_match(gold[0], rows)}


def score(data_path: Path, db_dir: Path, arms: Dict[str, Path]) -> Dict[str, Any]:
    questions, data_sha = verified_rows(data_path, data_path.stem)
    n = len(questions)
    expected = [{"question_id": f"{data_path.stem}:{i}", "db_id": row["db_id"]} for i, row in enumerate(questions)]
    predictions = {name: read_jsonl_lf(path) for name, path in arms.items()}
    for name, rows in predictions.items():
        validate_predictions(expected, rows, expected_n=n)
        if [row["db_id"] for row in rows] != [row["db_id"] for row in expected]:
            raise ValueError(f"{name}: db_id differs from {data_path}")

    correct: Dict[str, Dict[str, List[bool]]] = {name: {rule: [] for rule in RULES} for name in arms}
    for index, question in enumerate(questions):
        db_path = resolve_db_path(db_dir, question["db_id"])
        gold = run_gold(question["SQL"], db_path)
        for name, rows in predictions.items():
            for rule, value in score_prediction(rows[index]["pred_sql"], question["SQL"], gold, db_path).items():
                correct[name][rule].append(value)

    result: Dict[str, Any] = {"data": data_path.name, "data_sha256": data_sha, "n": n, "timeout_s": TIMEOUT_S,
                              "sqlite": sqlite3.sqlite_version, "note": "exec_eval is not test-suite accuracy", "arms": {}}
    for name, rows in predictions.items():
        differs = [row["question_id"] for row, value in zip(rows, correct[name]["ex"]) if row["ex"] != value]
        result["arms"][name] = {
            "predictions_sha256": sha256_file(arms[name]),
            "correct": {rule: sum(correct[name][rule]) for rule in RULES},
            "pct": {rule: 100.0 * sum(correct[name][rule]) / n for rule in RULES},
            "n_ex_differs_from_stored": len(differs), "ex_differs_from_stored": differs}
    if len(arms) == 2:
        first, second = arms
        result["mcnemar"] = {"a": first, "b": second, **{
            rule: mcnemar_exact_binomial(correct[first][rule], correct[second][rule]) for rule in RULES}}
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="spider_test.jsonl or spider_smoke.jsonl")
    parser.add_argument("--db-dir", required=True, type=Path)
    parser.add_argument("--arm", required=True, action="append", metavar="NAME=PREDICTIONS", help="once or twice")
    parser.add_argument("--out", required=True, type=Path, help="new JSON file")
    args = parser.parse_args(argv)
    arms = {name: Path(path) for name, _, path in (arm.partition("=") for arm in args.arm)}
    if len(arms) != len(args.arm) or len(arms) > 2:
        raise SystemExit("--arm takes one or two arms with different names")
    text = json.dumps(score(args.data, args.db_dir, arms), indent=2) + "\n"
    with open(args.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
