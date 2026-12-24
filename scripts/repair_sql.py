"""Kill test of SQL repair on cal-A 662 (T87, M24 lever L1): does one model retry beat the V1 fallback?

Questions: the 101 whose first stored sample (candidates_cal_a.jsonl, B4, S', K=4) does not execute. Every arm is
scored the same way: the new SQL if it executes, otherwise the V1 answer.
  repair      one greedy retry; the prompt also has the failed SQL and its error text (REPAIR_PROMPT)
  control     one extra plain sample: original prompt, frozen sampling, seed 42 + 1000*line + 4 (stored: 0..3)
  column_fix  no model (lever L2), for information only, never part of the decision
GO only if repair >= 48 of 101 right AND repair is above V1 in at least 3 databases AND repair > control.

Order: sha256 and gate (101 questions, V1 right on 34) -> column_fix and prompts -> model -> generation -> scoring.
Gold SQL is read from the data file only by score(), after every generation is stored.
An overlength prompt is not truncated: it is counted, and the question keeps the V1 answer.
Only cal-A is accepted; there is no path for cal-B or BIRD-dev.

  python scripts/repair_sql.py --data <Drive>/data/retrieval_dev.jsonl \\
      --candidates <Drive>/runs/m2-candidates-sft-seed42/candidates_cal_a.jsonl \\
      --v1-predictions <Drive>/runs/m6-validator-baselines-seed42/v1_cal_a_predictions.jsonl \\
      --sprime-file <Drive>/runs/m1-grounding-seed42-r2/export/s_prime_cal_a.jsonl \\
      --checkpoint <Drive>/runs/m3-sft-jepa-seed42/train/sft_jepa_3b/checkpoint-838 \\
      --out-dir <Drive>/runs/m7-repair-cala-seed42
--cpu-mode runs the same steps with a fake generator (check numbers only), in <out-dir>/cpu_mode.
Rerunning the same command resumes; another code or setting stops; a finished report is never overwritten.
"""
import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.colab.run_stage import LOCAL_DB_DIR, code_provenance, ensure_databases  # noqa: E402
from scripts.eval_validator_baselines import validate_and_group_candidates  # noqa: E402
from scripts.generate_candidates import (K, PROMPT_FORMAT, SAMPLING, SEED, TIMEOUT_S, CpuModeGenerator,  # noqa: E402
                                         _append, _canon, _safe_row, load_input, row_line, sample_seed)
from scripts.run_e2e_profile import library_versions, weight_hashes, write_new  # noqa: E402
from src.common.schemas import CompactSubSchema, GenerationInput  # noqa: E402
from src.evaluation.candidate_generator import CandidateGenerator, PromptTooLongError  # noqa: E402
from src.evaluation.generator_only import (_load_partial, _torch_cuda, load_sprime, make_sprime_schema_fn,  # noqa: E402
                                           read_jsonl_lf, sha256_file)
from src.evaluation.metrics import compare_sql_results, execute_query_safely  # noqa: E402
from src.grounding.graph_builder import SchemaGraphBuilder  # noqa: E402
from src.training.runtime import resolve_db, seed_everything  # noqa: E402

STEM = "retrieval_dev"  # cal-A
INPUT_SHA256 = {
    "data": "32554b81d4b650975e8e83ee41eb88c1850d3e5ffe0d2b0620f143c3008e48fe",
    "candidates": "f14c3e8feff9de2fe251eb7f633f0fe01f65d712957ab89d291150c5e8427269",
    "v1_predictions": "1f6aa93aaa6e3c6534706eec83aea331e5f7e093e2f5130148cbee39f543cd64",
    "sprime_file": "3a42211bf614eb1f4b99a3c64c165fb76ad2c33307a34e69cab167dce42eaa65",
}
GATE_QUESTIONS, GATE_V1_RIGHT = 101, 34
MIN_RIGHT, MIN_GAIN_DBS = 48, 3
MAX_PROMPT_LENGTH, MAX_NEW_TOKENS = 2048, 256  # as in the frozen run m2-candidates-sft-seed42
MODEL_ARMS = ("repair", "control")
ARMS = MODEL_ARMS + ("column_fix",)
MAX_COLUMN_FIXES = 5  # SQLite names one unknown column per execution

# Goes into the question field of prompt v2; schema and evidence stay where the adapter was trained to read them.
REPAIR_PROMPT = (
    "{question}\n\n"
    "The following SQLite query was written for this question, but it does not run.\n"
    "Query: {failed_sql}\n"
    "Error: {error}\n"
    "Write a corrected query. Use only tables and columns of the schema, take each column from the table that has it, "
    "and join the tables that are needed.")


# --------------------------------------------------------------------------- inputs and gate

def load_failed(paths) -> tuple:
    """The gated questions: (items without any gold-derived value, V1 answers by question_id, checkpoint)."""
    if Path(paths["data"]).stem != STEM:  # refused before the file is opened
        raise SystemExit(f"Only cal-A ({STEM}.jsonl) is accepted, not {Path(paths['data']).name}")
    for name, expected in INPUT_SHA256.items():
        found = sha256_file(paths[name])
        if found != expected:
            raise SystemExit(f"{paths[name]}: sha256 {found}, expected {expected}")
    grouped = validate_and_group_candidates(read_jsonl_lf(paths["candidates"]), "cal_a")
    v1_rows = {r["question_id"]: r for r in read_jsonl_lf(paths["v1_predictions"])}
    checkpoints = {c["generator_checkpoint"] for _, cands in grouped.values() for c in cands}
    if len(checkpoints) != 1:
        raise SystemExit(f"candidates come from several checkpoints: {sorted(checkpoints)}")
    items, v1 = [], {}
    for row in load_input("cal_a", paths["data"]):
        qid = row["question_id"]
        cands = grouped[qid][1]
        if [c["sample_idx"] for c in cands] != list(range(K)):
            raise SystemExit(f"{qid}: stored samples are not 0..{K - 1}")
        if cands[0]["exec_ok"]:
            continue
        seed = sample_seed(row_line(qid, STEM), K)
        if seed in {c["seed"] for c in cands}:
            raise SystemExit(f"{qid}: control seed {seed} was already used")
        items.append(dict(_safe_row(row), failed_sql=cands[0]["sql"], control_seed=seed))
        chosen = v1_rows[qid]["sample_idx"]
        v1[qid] = {"sql": "" if chosen is None else cands[chosen]["sql"], "right": bool(v1_rows[qid]["ex"])}
    n_right = sum(a["right"] for a in v1.values())
    if (len(items), n_right) != (GATE_QUESTIONS, GATE_V1_RIGHT):
        raise SystemExit(f"Gate: {len(items)} questions with a failed first sample and V1 right on {n_right}, expected "
                         f"{GATE_QUESTIONS} and {GATE_V1_RIGHT}. Stop.")
    return items, v1, checkpoints.pop()


def add_errors(items, db_dir) -> None:
    """Error text of every failed SQL; a query that runs here means other databases than the frozen run."""
    for item in items:
        ok, error = execute_query_safely(item["failed_sql"], resolve_db(db_dir, item["db_id"]), TIMEOUT_S)
        if ok:
            raise SystemExit(f"Gate: the first sample of {item['question_id']} executes with {db_dir}. Stop.")
        item["error"] = str(error)


# --------------------------------------------------------------------------- column fix (L2, information only)

def plan_column_fix(graph, tables, scope, qualifier, column):
    """Where an unknown column comes from: (alias, [(table to join, left alias, left column, right column)]) or None.

    scope   [(alias, table)] of the SELECT, FROM table first; the join starts at the table the column was written
            for, or at the FROM table for an unqualified column.
    None    the column is in no or in several other S' tables, or no single PK-FK path leads to its table.
    shortcut: of several equally short paths the graph's own choice is taken; compare all if L2 ever counts."""
    names = {t.lower(): t for t in graph.get_nodes()}
    scope = [(alias, names.get(table.lower())) for alias, table in scope]
    start = [(a, t) for a, t in scope if t and (not qualifier or a.lower() == qualifier.lower())][:1]
    if not start:
        return None
    (start_alias, start_table), = start
    owners = [t for t in tables if t in graph and t != start_table
              and column.lower() in (c.lower() for c in graph.nodes[t]["columns"])]
    if len(owners) != 1 or [t for _, t in scope].count(owners[0]) > 1:
        return None
    alias_of = {t: a for a, t in reversed(scope) if t}
    alias_of[start_table] = start_alias
    joins = []
    if owners[0] not in alias_of:
        path = graph.get_shortest_path(start_table, owners[0]) or []
        for left, right in zip(path, path[1:]):
            if right in alias_of:
                continue
            keys = graph.get_edge_data(left, right)["fk_list"]
            if len(keys) != 1:
                return None
            from_table, from_col, _, to_col = keys[0]
            left_col, right_col = (from_col, to_col) if from_table == left else (to_col, from_col)
            joins.append((right, alias_of[left], left_col, right_col))
            alias_of[right] = right
    return (alias_of[owners[0]], joins) if owners[0] in alias_of else None


def rewrite_unknown_column(sql, name, graph, tables):
    """sql with every reference to the unknown column `name` moved to its table, or None."""
    import sqlglot
    from sqlglot import exp
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    hits = [c for c in tree.find_all(exp.Column)
            if (f"{c.table}.{c.name}" if c.table else c.name).lower() == name.lower()]
    for col in hits:
        select = col.find_ancestor(exp.Select)
        if select is None or not select.args.get("from"):
            return None
        sources = [select.args["from"].this] + [j.this for j in select.args.get("joins") or []]
        scope = [(s.alias_or_name, s.name) for s in sources if isinstance(s, exp.Table)]
        plan = plan_column_fix(graph, tables, scope, col.table, col.name)
        if plan is None:
            return None
        alias, joins = plan
        for table, left_alias, left_col, right_col in joins:
            select.join(exp.table_(table, quoted=True), copy=False,
                        on=exp.EQ(this=exp.column(left_col, table=left_alias, quoted=True),
                                  expression=exp.column(right_col, table=table, quoted=True)))
        col.set("table", exp.to_identifier(alias, quoted=True))
    return tree.sql(dialect="sqlite") if hits else None


def column_fix(sql, db_path, tables) -> str:
    """The SQL once it executes, or "" when an unknown column cannot be placed."""
    graph = SchemaGraphBuilder.build_from_sqlite(db_path)
    for _ in range(MAX_COLUMN_FIXES + 1):
        ok, error = execute_query_safely(sql, db_path, TIMEOUT_S)
        if ok:
            return sql
        unknown = re.fullmatch(r"no such column: (.+)", str(error))
        sql = rewrite_unknown_column(sql, unknown.group(1), graph, tables) if unknown else None
        if sql is None:
            return ""
    return ""


# --------------------------------------------------------------------------- generation

def generation_input(item, arm, schema) -> GenerationInput:
    question = REPAIR_PROMPT.format(**item) if arm == "repair" else item["question"]
    return GenerationInput(question=question, evidence=item.get("evidence") or "",
                           sub_schema=CompactSubSchema(db_id=item["db_id"], selected_tables=[], selected_columns={},
                                                       ddl_statements=schema),
                           temperature=0.0 if arm == "repair" else SAMPLING["temperature"],
                           top_p=SAMPLING["top_p"], top_k=SAMPLING["top_k"])


def generate(items, make_generator, schema_fn, out, meta, seed_fn) -> dict:
    """{(question_id, arm): row}; one append-only line per generation, so a rerun continues after the last one.
    The generator is built only when something is left to generate."""
    out.mkdir(parents=True, exist_ok=True)
    meta_path, partial_path = out / "meta.json", out / "generations.partial.jsonl"
    if meta_path.exists():
        if _canon(json.loads(meta_path.read_text("utf-8"))) != _canon(meta):
            raise SystemExit(f"{meta_path} differs from this run; restore the code and settings or use a new --out-dir")
    elif partial_path.exists():
        raise SystemExit(f"{partial_path} has no meta.json; use a new --out-dir")
    else:
        write_new(meta_path, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    wanted = {(item["question_id"], arm) for item in items for arm in MODEL_ARMS}
    done = {(r["question_id"], r["arm"]): r for r in _load_partial(partial_path)}
    if not set(done) <= wanted:
        raise SystemExit(f"{partial_path} holds rows of another run: {sorted(set(done) - wanted)[:3]}")
    if len(done) == len(wanted):
        return done
    generator = make_generator()
    with open(partial_path, "ab") as sink:
        for item in items:
            schema = schema_fn(_safe_row(item))
            for arm in MODEL_ARMS:
                key = (item["question_id"], arm)
                if key in done:
                    continue
                seed = SEED if arm == "repair" else item["control_seed"]  # the greedy retry does not draw
                seed_fn(seed)
                started, sql, overlength = time.perf_counter(), "", False
                try:
                    candidate, = generator.generate(generation_input(item, arm, schema), num_candidates=1)
                    sql = str(candidate.sql or "")
                except PromptTooLongError:
                    overlength = True
                done[key] = {"question_id": key[0], "db_id": item["db_id"], "arm": arm, "sql": sql, "seed": seed,
                             "overlength": overlength, "gen_s": round(time.perf_counter() - started, 3)}
                _append(sink, done[key])
    return done


# --------------------------------------------------------------------------- scoring: the only place gold is read

def score(items, v1, new_sql, data_path, db_dir) -> list:
    """One row per question; new_sql = {(question_id, arm): SQL}. EX = BIRD rule, 30 s."""
    gold_sql = {r["question_id"]: r["SQL"] for r in load_input("cal_a", data_path)}
    gold = {i["question_id"]: execute_query_safely(gold_sql[i["question_id"]], resolve_db(db_dir, i["db_id"]),
                                                   TIMEOUT_S) for i in items}
    failed = [f"{qid}: {result}" for qid, (ok, result) in gold.items() if not ok]
    if failed:  # otherwise every new SQL of these questions would silently count as wrong
        raise SystemExit("Gold SQL does not execute; no report is written:\n" + "\n".join(failed))
    rows = []
    for item in items:
        qid, db_path = item["question_id"], resolve_db(db_dir, item["db_id"])

        def run(sql):
            ok, result = execute_query_safely(sql, db_path, TIMEOUT_S)
            return bool(ok), bool(ok and compare_sql_results(result, gold[qid][1]))

        v1_right = v1[qid]["right"]
        if run(v1[qid]["sql"])[1] != v1_right:
            raise SystemExit(f"{qid}: V1 scores differently here than in the stored V1 file; no report is written")
        row = {"question_id": qid, "db_id": item["db_id"], "error": item["error"], "v1_right": v1_right}
        for arm in ARMS:
            executes, new_right = run(new_sql[qid, arm])
            row[arm] = {"sql": new_sql[qid, arm], "executes": executes, "new_right": new_right,
                        "right": new_right if executes else v1_right}
        rows.append(row)
    return rows


def summarize_arm(rows, arm) -> dict:
    def counts(part):
        return {"n": len(part), "v1_right": sum(r["v1_right"] for r in part),
                "right": sum(r[arm]["right"] for r in part),
                "executes": sum(r[arm]["executes"] for r in part),
                "right_of_executing": sum(r[arm]["new_right"] for r in part),
                "gained": sum(r[arm]["right"] and not r["v1_right"] for r in part),
                "lost": sum(r["v1_right"] and not r[arm]["right"] for r in part)}
    by_db = {db: counts([r for r in rows if r["db_id"] == db]) for db in sorted({r["db_id"] for r in rows})}
    return dict(counts(rows), per_db=by_db)


def decide(repair_right, gain_dbs, control_right) -> dict:
    """The M24 rule; all three conditions are needed. gain_dbs: databases with more right answers than V1."""
    conditions = [
        {"condition": f"repair right >= {MIN_RIGHT}", "value": repair_right, "met": repair_right >= MIN_RIGHT},
        {"condition": f"databases with a net gain over V1 >= {MIN_GAIN_DBS}", "value": gain_dbs,
         "met": gain_dbs >= MIN_GAIN_DBS},
        {"condition": f"repair right > control right ({control_right})", "value": repair_right,
         "met": repair_right > control_right}]
    return {"decision": "GO" if all(c["met"] for c in conditions) else "NO-GO", "conditions": conditions}


def report_text(report) -> str:
    n = report["n"]
    lines = [f"T87 SQL repair kill test, cal-A, {n} questions whose first sample does not execute",
             f"commit {report['meta']['commit']} dirty {report['meta']['dirty']} seed {SEED}",
             f"V1 alone: {report['v1_right']} / {n}"]
    if report["meta"]["cpu_mode"]:
        lines.insert(0, "CPU MODE, FAKE GENERATOR: check numbers only, not results")
    for arm, a in report["arms"].items():
        note = " (information only)" if arm == "column_fix" else f", overlength {report['overlength'][arm]}"
        lines.append(f"{arm}: right {a['right']} / {n}, executes {a['executes']}, right of these "
                     f"{a['right_of_executing']}, gained {a['gained']}, lost {a['lost']}{note}")
        lines += [f"  {db}: right {d['right']} / {d['n']}, V1 {d['v1_right']}, executes {d['executes']}, "
                  f"gained {d['gained']}, lost {d['lost']}" for db, d in a["per_db"].items()]
    lines += [f"[{'met' if c['met'] else 'NOT met'}] {c['condition']}: {c['value']}" for c in report["conditions"]]
    return "\n".join(lines + [f"Decision: {report['decision']}"]) + "\n"


# --------------------------------------------------------------------------- command line

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="retrieval_dev.jsonl (cal-A)")
    p.add_argument("--candidates", required=True, help="frozen candidates_cal_a.jsonl")
    p.add_argument("--v1-predictions", required=True, help="v1_cal_a_predictions.jsonl")
    p.add_argument("--sprime-file", required=True, help="frozen s_prime_cal_a.jsonl")
    p.add_argument("--checkpoint", help="B4 adapter folder (required without --cpu-mode)")
    p.add_argument("--out-dir", required=True, help="<Drive>/runs/m7-repair-cala-seed42")
    p.add_argument("--db-dir", default=LOCAL_DB_DIR)
    p.add_argument("--cpu-mode", action="store_true", help="fake generator, no model; check numbers only")
    a = p.parse_args(argv)
    out = Path(a.out_dir) / "cpu_mode" if a.cpu_mode else Path(a.out_dir)
    report_path = out / "report_repair.json"
    if report_path.exists():
        raise SystemExit(f"{report_path} exists: this run is finished; use a new --out-dir")

    items, v1, trained = load_failed({name: getattr(a, name) for name in INPUT_SHA256})
    adapter = None
    if not a.cpu_mode:
        from src.training.runtime import check_prompt_format
        if not a.checkpoint or not Path(a.checkpoint).as_posix().endswith(trained):
            raise SystemExit(f"--checkpoint must be the adapter of the stored candidates: <Drive>/{trained}")
        check_prompt_format(a.checkpoint, PROMPT_FORMAT)
        adapter = weight_hashes(a.checkpoint)
        if Path(a.db_dir).resolve() == Path(LOCAL_DB_DIR).resolve():  # rebuild from the BIRD zips on Drive
            ensure_databases(str(Path(a.data).resolve().parents[1]))
    add_errors(items, a.db_dir)
    tables = load_sprime(a.sprime_file)
    fixed = {(i["question_id"], "column_fix"): column_fix(i["failed_sql"], resolve_db(a.db_dir, i["db_id"]),
                                                         tables[i["question_id"]]) for i in items}

    provenance = code_provenance()
    meta = {"task": "T87", "split": "cal_a", "n": len(items), "checkpoint": trained, "adapter_sha256": adapter,
            **provenance, "input_sha256": INPUT_SHA256, "repair_prompt": REPAIR_PROMPT,
            "repair_prompt_sha256": hashlib.sha256(REPAIR_PROMPT.encode("utf-8")).hexdigest(),
            "seed": SEED, "seed_rule": f"repair: greedy, {SEED}; control: {SEED} + 1000*line + {K}",
            "sampling": {"repair": "greedy", "control": SAMPLING}, "prompt_format": PROMPT_FORMAT,
            "max_prompt_length": MAX_PROMPT_LENGTH, "max_new_tokens": MAX_NEW_TOKENS, "timeout_s": TIMEOUT_S,
            "sqlite": sqlite3.sqlite_version, "db_dir": a.db_dir, "cpu_mode": a.cpu_mode}
    cuda = None if a.cpu_mode else _torch_cuda()
    write_new(out / f"launch-repair-{time.time_ns()}.json", json.dumps(
        {"argv": sys.argv[1:] if argv is None else list(argv), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         **provenance, "gpu": cuda.cuda.get_device_name(0) if cuda else "cpu",
         "versions": library_versions()}, indent=2) + "\n")

    def make_generator():
        if a.cpu_mode:
            return CpuModeGenerator()
        from src.training.runtime import load_causal_model
        model, tokenizer = load_causal_model(a.checkpoint, training=False, device="cuda:0" if cuda else "cpu")
        return CandidateGenerator(model, tokenizer, max_prompt_length=MAX_PROMPT_LENGTH,
                                  max_new_tokens=MAX_NEW_TOKENS, prompt_format=PROMPT_FORMAT)

    sprime = make_sprime_schema_fn(tables, a.db_dir)
    generations = generate(items, make_generator, lambda row: sprime(row, row["question_id"]), out, meta,
                           (lambda seed: None) if a.cpu_mode else seed_everything)

    new_sql = {**{key: g["sql"] for key, g in generations.items()}, **fixed}
    rows = score(items, v1, new_sql, a.data, a.db_dir)
    arms = {arm: summarize_arm(rows, arm) for arm in ARMS}
    gain_dbs = sum(d["right"] > d["v1_right"] for d in arms["repair"]["per_db"].values())
    report = {"n": len(rows), "v1_right": sum(r["v1_right"] for r in rows),
              **decide(arms["repair"]["right"], gain_dbs, arms["control"]["right"]), "arms": arms,
              "overlength": {arm: sum(g["overlength"] for g in generations.values() if g["arm"] == arm)
                             for arm in MODEL_ARMS},
              "gen_s": round(sum(g["gen_s"] for g in generations.values()), 1), "meta": meta, "rows": rows}
    text = report_text(report)
    # The JSON marks the run as finished, so it comes last; a text file without it is left from a stopped run.
    (out / "report_repair.txt").write_text(text, encoding="utf-8", newline="\n")
    write_new(report_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(text)
    if provenance["dirty"]:
        print("NOTE: dirty tree: check numbers only, not results.")
    return report


if __name__ == "__main__":
    main()
