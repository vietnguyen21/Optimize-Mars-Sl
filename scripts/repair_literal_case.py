"""Literal case repair on stored SQL (T90, M26 option D): one deterministic rule, no model, tested once on CPU.

Rule: a string literal compared directly with a column by = == != <> IN or NOT IN is replaced when
  (a) the column resolves to exactly one table of its own SELECT, by alias or by the database schema,
  (b) the literal is not a stored value of that column, and
  (c) exactly one distinct stored text value equals it under str.casefold().
Everything else stays unchanged with a recorded reason: LIKE, functions, columns of a subquery, CTE, view or outer
query, "double-quoted" names, a parse error, a lookup over 30 s. If the new SQL does not execute, the original is kept.
Only the literal is replaced, at its position in the text; the other characters of the SQL are never touched.

  cal_a  decision, V1 answers of the 362 cal-A questions outside cal-A 300. GO only at a net gain >= 4 with a net gain
         in at least 2 databases, one of them not movie_3.
  cal_b  one confirmation on V0-F; needs report_cal_a.json with GO of the same clean code in --out-dir. PASS at >= 1.

Order: sha256 and gate -> repaired_<split>.jsonl written -> score(), the first step that parses the gold data file.
The stored V1 and V0-F files hold no SQL, so it is joined from the candidates (and V0 predictions) they were made from.
There is no path for BIRD-dev.

  python scripts/repair_literal_case.py cal_a --data <Drive>/data/retrieval_dev.jsonl \\
      --candidates <Drive>/runs/m2-candidates-sft-seed42/candidates_cal_a.jsonl \\
      --v1-predictions <Drive>/runs/m6-validator-baselines-seed42/v1_cal_a_predictions.jsonl \\
      --out-dir <Drive>/runs/m7-caserepair-cala-seed42
"""
import argparse
import functools
import importlib.metadata
import json
import platform
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.colab.run_stage import LOCAL_DB_DIR, code_provenance, ensure_databases  # noqa: E402
from scripts.eval_validator_baselines import validate_and_group_candidates  # noqa: E402
from scripts.generate_candidates import SPLIT_FILE, TIMEOUT_S, load_input  # noqa: E402
from scripts.run_e2e_profile import write_new  # noqa: E402
from src.evaluation.generator_only import (cal_a_300_ids_text, cal_a_300_indices,  # noqa: E402
                                           check_cal_a_300_reference, read_jsonl_lf, sha256_file)
from src.evaluation.metrics import compare_sql_results, execute_query_safely  # noqa: E402
from src.training.runtime import resolve_db  # noqa: E402

# Full sha256, or the (start, end) of the records; for those the full value is a required argument.
INPUT_SHA256 = {
    "cal_a": {"data": "32554b81d4b650975e8e83ee41eb88c1850d3e5ffe0d2b0620f143c3008e48fe",
              "candidates": "f14c3e8feff9de2fe251eb7f633f0fe01f65d712957ab89d291150c5e8427269",
              "v1_predictions": "1f6aa93aaa6e3c6534706eec83aea331e5f7e093e2f5130148cbee39f543cd64"},
    "cal_b": {"data": ("8c2a1755", "67d6"), "candidates": ("8a361148", "b3ee"),
              "v0_predictions": ("1eab69ea", "db80"),
              "v0f": "5224da55fdab1d9a98995154e0e2af228225edfed9b2487956a9c51677098a4f"},
}
GATE = {"cal_a": (662, 401), "cal_b": (353, 256)}  # questions, stored right answers
TEST_QUESTIONS = 362  # cal-A outside cal-A 300
MIN_NET = {"cal_a": 4, "cal_b": 1}
MIN_GAIN_DBS, DESIGN_DB = 2, "movie_3"  # the rule was designed on the case errors of movie_3


# --------------------------------------------------------------------------- the rule: no gold, no stored correctness

def quote(text, mark="'") -> str:
    return mark + text.replace(mark, mark * 2) + mark


@functools.lru_cache(maxsize=None)
def db_columns(db_path) -> dict:
    """{table: {column: (table, column)}}; keys in lower case, values as the database spells them."""
    ok, rows = execute_query_safely("SELECT m.name, c.name FROM sqlite_master m, pragma_table_info(m.name) c "
                                    "WHERE m.type = 'table'", db_path, TIMEOUT_S)
    if not ok:
        raise SystemExit(f"{db_path}: schema not readable: {rows}")
    schema = {}
    for table, column in rows:
        schema.setdefault(table.lower(), {})[column.lower()] = (table, column)
    return schema


@functools.lru_cache(maxsize=None)
def stored_text(db_path, table, column) -> tuple:
    """(True, {casefolded value: [distinct stored text values]}) or (False, error)."""
    name = quote(column, '"')
    ok, rows = execute_query_safely(f"SELECT DISTINCT {name} COLLATE BINARY FROM {quote(table, chr(34))} "
                                    f"WHERE typeof({name}) = 'text'", db_path, TIMEOUT_S)
    if not ok:
        return False, rows
    folded = {}
    for value, in rows:
        folded.setdefault(value.casefold(), []).append(value)
    return True, folded


def choose_value(literal, folded) -> tuple:
    """(stored value to use, None) or (None, reason to leave the literal unchanged)."""
    same = folded.get(literal.casefold(), [])
    if literal in same:
        return None, "already stored"
    if len(same) != 1:
        return None, "several stored values differ only in case" if same else "no stored value matches"
    return same[0], None


def resolve_column(column, schema, cte_names):
    """(table, column) of the database for a sqlglot Column, or None when it is unresolved or ambiguous."""
    from sqlglot import exp
    select = column.find_ancestor(exp.Select)
    if select is None or not select.args.get("from"):
        return None
    qualifier, name, owners = column.table.lower(), column.name.lower(), []
    for source in [select.args["from"].this] + [j.this for j in select.args.get("joins") or []]:
        table = source.name.lower() if isinstance(source, exp.Table) and not source.args.get("joins") else None
        known = schema.get(table) if table not in cte_names else None  # None: subquery, CTE, view, function
        if qualifier:
            match = source.alias_or_name.lower() == qualifier
        else:
            match = known is None or name in known  # an unknown source may own any unqualified name
        if match:
            owners.append(known)
    return owners[0].get(name) if len(owners) == 1 and owners[0] else None


def find_literals(sql, schema) -> list:
    """[(start, end, text, (table, column) or None, reason or None)] of every string literal, in text order.
    Raises ValueError when the SQL cannot be read with certainty."""
    from sqlglot import exp
    from sqlglot.dialects.sqlite import SQLite
    from sqlglot.tokens import TokenType

    class PositionParser(SQLite.Parser):  # sqlglot keeps positions of identifiers, not of literals
        PRIMARY_PARSERS = {**SQLite.Parser.PRIMARY_PARSERS, TokenType.STRING: lambda self, token: self.expression(
            exp.Literal, this=token.text, is_string=True).update_positions(token)}

    try:
        tokens = SQLite().tokenize(sql)
        trees = PositionParser(dialect=SQLite()).parse(tokens, sql)
        if len(trees) != 1 or trees[0] is None:
            raise ValueError(f"{len(trees)} statements")
        tree, columns = trees[0], {}
        cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
        for node in tree.find_all(exp.EQ, exp.NEQ, exp.In):
            left, right = node.this, node.args.get("expression")
            pairs = ([(left, e) for e in node.expressions] if isinstance(node, exp.In)
                     else [(left, right), (right, left)])
            for column, literal in pairs:
                if isinstance(column, exp.Column) and isinstance(literal, exp.Literal) and "start" in literal.meta:
                    columns[literal.meta["start"]] = resolve_column(column, schema, cte_names)
    except Exception as exc:  # sqlglot also fails with e.g. AttributeError on truncated SQL
        raise ValueError(f"{type(exc).__name__}: {str(exc).partition(chr(10))[0]}") from exc
    found = []
    for token in tokens:
        if token.token_type != TokenType.STRING:
            continue
        if sql[token.start:token.end + 1] != quote(token.text):
            raise ValueError(f"literal at {token.start} not found in the text")
        column = columns.get(token.start)
        reason = None if column else ("column unresolved or ambiguous" if token.start in columns
                                      else "not compared directly with a column by =, != or IN")
        found.append((token.start, token.end + 1, token.text, column, reason))
    return found


def repair_sql(sql, db_path) -> dict:
    """The SQL to use, whether it changed, why the query stayed as it was, and one record per string literal."""
    out = {"sql": sql, "changed": False, "reason": None, "literals": []}
    if not sql.strip():
        return dict(out, reason="no SQL")
    try:
        literals = find_literals(sql, db_columns(db_path))
    except ValueError as exc:
        return dict(out, reason="parse error", error=str(exc))
    new_sql = sql
    for start, end, text, column, reason in reversed(literals):  # from the end, so earlier positions stay valid
        value = None
        if column:
            ok, folded = stored_text(db_path, *column)
            value, reason = choose_value(text, folded) if ok else (None, f"lookup failed: {folded}")
        if value is not None:
            new_sql = new_sql[:start] + quote(value) + new_sql[end:]
        out["literals"].insert(0, {"literal": text, "column": column and ".".join(column), "new": value,
                                   "reason": reason})
    if new_sql == sql:
        return out
    ok, error = execute_query_safely(new_sql, db_path, TIMEOUT_S)
    if not ok:
        return dict(out, reason="repaired SQL does not execute", error=str(error), rejected_sql=new_sql)
    return dict(out, sql=new_sql, changed=True)


def repair_all(items, db_dir) -> list:
    """items: only question_id, db_id and sql; anything else, above all a gold-derived value, is refused."""
    rows = []
    for item in items:
        if set(item) != {"question_id", "db_id", "sql"}:
            raise ValueError(f"the repair step takes question_id, db_id and sql only, got {sorted(item)}")
        rows.append({"question_id": item["question_id"], "db_id": item["db_id"], "old_sql": item["sql"],
                     **repair_sql(item["sql"], resolve_db(db_dir, item["db_id"]))})
    return rows


# --------------------------------------------------------------------------- inputs and gate

def check_inputs(split, paths, given) -> dict:
    """sha256 of every input; given: full values from the command line for inputs without a full record."""
    if Path(paths["data"]).stem != SPLIT_FILE[split]:  # refused before the file is opened
        raise SystemExit(f"{split} reads {SPLIT_FILE[split]}.jsonl, not {Path(paths['data']).name}")
    checked = {}
    for name, expected in INPUT_SHA256[split].items():
        if isinstance(expected, tuple):
            start, end = expected
            if not re.fullmatch(f"{start}[0-9a-f]{{52}}{end}", given[name]):
                raise SystemExit(f"--{name.replace('_', '-')}-sha256 must be the full sha256 {start}...{end}")
            expected = given[name]
        checked[name] = sha256_file(paths[name])
        if checked[name] != expected:
            raise SystemExit(f"{paths[name]}: sha256 {checked[name]}, expected {expected}")
    return checked


def load_answers(split, paths) -> tuple:
    """(items for repair_all, {question_id: stored correctness}) after the gate; the data file is not read here."""
    grouped = validate_and_group_candidates(read_jsonl_lf(paths["candidates"]), split)

    def v1_sql(row, field):  # no vote winner: no SQL, stored as wrong
        return "" if row[field] is None else {c["sample_idx"]: c["sql"]
                                              for c in grouped[row["question_id"]][1]}[row[field]]

    if split == "cal_a":
        rows, field = read_jsonl_lf(paths["v1_predictions"]), "ex"
        items = [{"question_id": r["question_id"], "db_id": r["db_id"], "sql": v1_sql(r, "sample_idx")} for r in rows]
    else:
        rows, field = read_jsonl_lf(paths["v0f"]), "v0f_ex"
        v0_sql = {r["question_id"]: r["pred_sql"] for r in read_jsonl_lf(paths["v0_predictions"])}
        items = [{"question_id": r["question_id"], "db_id": r["db_id"],
                  "sql": v1_sql(r, "v1_sample_idx") if r["triggered"] else v0_sql[r["question_id"]]} for r in rows]
    right = {r["question_id"]: r[field] for r in rows}
    n, n_right = GATE[split]
    ids = {f"{SPLIT_FILE[split]}:{i}" for i in range(n)}
    if (len(rows), sum(right.values())) != (n, n_right) or set(right) != ids:
        raise SystemExit(f"Gate: {len(rows)} rows, {sum(right.values())} right, expected {n} and {n_right}. Stop.")
    if split == "cal_a":
        # The checks of verified_cal_a_300 without parsing the data file, which holds the gold SQL.
        indices = cal_a_300_indices()
        text = cal_a_300_ids_text(indices)
        check_cal_a_300_reference(indices, text)
        design = set(text.split())
        items = [i for i in items if i["question_id"] not in design]
        if len(items) != TEST_QUESTIONS:
            raise SystemExit(f"Gate: {len(items)} questions outside cal-A 300, expected {TEST_QUESTIONS}. Stop.")
    return items, right


def check_go_report(path, provenance) -> None:
    if not path.exists():
        raise SystemExit(f"cal_b needs the cal-A report {path}")
    report = json.loads(path.read_text("utf-8"))
    if report["decision"] != "GO":
        raise SystemExit(f"cal_b is refused: the cal-A decision is {report['decision']}")
    if report["meta"]["dirty"] or any(report["meta"][k] != v for k, v in provenance.items()):
        raise SystemExit("cal_b is refused: the GO report is from another commit or a dirty tree")


# --------------------------------------------------------------------------- scoring: the only place gold is read

def score(split, repaired, stored_right, data_path, db_dir) -> list:
    """One row per question, EX = BIRD rule, 30 s. Stops when gold fails or a stored answer scores differently."""
    data = {r["question_id"]: r for r in load_input(split, data_path)}
    rows, problems = [], []
    for item in repaired:
        qid = item["question_id"]
        if data[qid]["db_id"] != item["db_id"]:
            raise SystemExit(f"{qid}: database {item['db_id']}, the data file says {data[qid]['db_id']}")
        db_path = resolve_db(db_dir, item["db_id"])
        gold_ok, gold = execute_query_safely(data[qid]["SQL"], db_path, TIMEOUT_S)
        if not gold_ok:
            problems.append(f"{qid}: gold SQL does not execute: {gold}")
            continue

        def right(sql):
            ok, result = execute_query_safely(sql, db_path, TIMEOUT_S)
            return bool(ok and compare_sql_results(result, gold))

        before = right(item["old_sql"])
        if before != stored_right[qid]:
            problems.append(f"{qid}: the stored answer scores {before}, stored {stored_right[qid]}")
        rows.append(dict(item, before=before, after=right(item["sql"]) if item["changed"] else before))
    if problems:
        raise SystemExit("No report is written:\n" + "\n".join(problems))
    return rows


def summarize(rows) -> dict:
    gained = [r["question_id"] for r in rows if r["after"] and not r["before"]]
    lost = [r["question_id"] for r in rows if r["before"] and not r["after"]]
    return {"n": len(rows), "changed_sql": sum(r["changed"] for r in rows), "before": sum(r["before"] for r in rows),
            "after": sum(r["after"] for r in rows), "gained": gained, "lost": lost, "net": len(gained) - len(lost)}


def decide(split, net, net_by_db) -> dict:
    """The M26 rule. A database counts as a gain only when its own net gain is positive."""
    gain_dbs = sorted(db for db, value in net_by_db.items() if value > 0)
    conditions = [{"condition": f"net gain >= {MIN_NET[split]}", "value": net, "met": net >= MIN_NET[split]}]
    if split == "cal_a":
        conditions.append({"condition": f"net gain in >= {MIN_GAIN_DBS} databases, one of them not {DESIGN_DB}",
                           "value": gain_dbs,
                           "met": len(gain_dbs) >= MIN_GAIN_DBS and any(db != DESIGN_DB for db in gain_dbs)})
    yes, no = ("GO", "NO-GO") if split == "cal_a" else ("PASS", "FAIL")
    return {"decision": yes if all(c["met"] for c in conditions) else no, "conditions": conditions}


# --------------------------------------------------------------------------- command line

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="split", required=True)
    for split, inputs in INPUT_SHA256.items():
        c = commands.add_parser(split)
        for name, expected in inputs.items():
            option = "--" + name.replace("_", "-")
            c.add_argument(option, required=True)
            if isinstance(expected, tuple):
                c.add_argument(f"{option}-sha256", required=True, help=f"full sha256, {expected[0]}...{expected[1]}")
        c.add_argument("--out-dir", required=True, help="<Drive>/runs/m7-caserepair-cala-seed42, for both commands")
        c.add_argument("--db-dir", default=LOCAL_DB_DIR)
    a = p.parse_args(argv)
    split, out = a.split, Path(a.out_dir)
    provenance, report_path = code_provenance(), out / f"report_{split}.json"
    if provenance["dirty"]:
        raise SystemExit(f"{split} is refused: a dirty tree; commit or clean it first")
    sqlglot_version = importlib.metadata.version("sqlglot")  # missing: stop here, not in the middle of the run
    if report_path.exists():
        raise SystemExit(f"{report_path} exists: this run is finished and is not repeated")
    if split == "cal_b":
        check_go_report(out / "report_cal_a.json", provenance)

    paths = {name: getattr(a, name) for name in INPUT_SHA256[split]}
    checked = check_inputs(split, paths, {name: getattr(a, f"{name}_sha256", None) for name in paths})
    items, stored_right = load_answers(split, paths)
    if Path(a.db_dir).resolve() == Path(LOCAL_DB_DIR).resolve():  # rebuild from the BIRD zips on Drive
        ensure_databases(str(Path(a.data).resolve().parents[1]))

    repaired = repair_all(items, a.db_dir)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in repaired)
    repaired_path = out / f"repaired_{split}.jsonl"
    if not repaired_path.exists():
        write_new(repaired_path, text)
    elif repaired_path.read_bytes() != text.encode("utf-8"):  # left from a run that stopped during scoring
        raise SystemExit(f"{repaired_path} differs from this run; stop and report to the Leader")

    rows = score(split, repaired, stored_right, a.data, a.db_dir)
    per_db = {db: summarize([r for r in rows if r["db_id"] == db]) for db in sorted({r["db_id"] for r in rows})}
    total = summarize(rows)
    report = {"task": "T90", "split": split, **total,
              **decide(split, total["net"], {db: d["net"] for db, d in per_db.items()}), "per_db": per_db,
              "unchanged_literals": Counter(x["reason"] for r in rows for x in r["literals"] if x["reason"]),
              "unchanged_queries": Counter(r["reason"] for r in rows if r["reason"]),
              "meta": {**provenance, "input_sha256": checked, "repaired_sha256": sha256_file(repaired_path),
                       "timeout_s": TIMEOUT_S, "sqlglot": sqlglot_version,
                       "sqlite": sqlite3.sqlite_version, "python": platform.python_version(),
                       "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, "rows": rows}
    write_new(report_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
