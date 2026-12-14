"""
Ablation study comparing Node-Weighted Steiner Tree vs. Top-K retrieval alone on cal-A,
and counting training examples that remain overlength (> max_length) when using S'.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.eval_retrieval import (
    extract_gold_tables_and_columns,
    is_join_connected,
    read_lf_jsonl,
)
from scripts.export_s_prime import get_or_create_db_cache, load_embedding_model
from src.evaluation.generator_only import load_sprime, make_sprime_schema_fn
from src.grounding.steiner_tree import NodeWeightedSteinerTree
from src.training.runtime import dataset_fingerprint
from src.training.train_sft_generator import CompletionOnlyDataCollator


DEFAULT_TOKENIZER_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
DRIVE_PREFIX = "/content/drive/MyDrive/Text2SQL_Colab/"

CSV_FIELDNAMES = [
    "method",
    "k",
    "n",
    "table_recall",
    "table_precision",
    "column_recall",
    "column_precision",
    "tpr_at_25",
    "join_connected_rate",
    "mean_s_prime_cols",
]


def _normalize_checkpoint_label(checkpoint_label: str) -> str:
    label = str(checkpoint_label)
    if label.startswith(DRIVE_PREFIX):
        return label[len(DRIVE_PREFIX) :]
    return label


def _detect_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return ""


def _ensure_not_exists(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")


def resolve_tokenizer_revision(tokenizer_id: str, revision: str = "") -> str:
    """Resolve a branch/tag (e.g. 'main') to an immutable 40-char Hub commit SHA."""
    rev = (revision or os.environ.get("MODEL_REVISION") or "main").strip()
    if len(rev) == 40 and all(ch in "0123456789abcdefABCDEF" for ch in rev):
        return rev.lower()
    from huggingface_hub import HfApi

    info = HfApi().model_info(tokenizer_id, revision=rev)
    if not info.sha:
        raise RuntimeError(f"Unable to resolve immutable Hub revision for {tokenizer_id}@{rev}")
    return str(info.sha)


def _init_accumulator():
    return {
        "table_recalls": [],
        "table_precisions": [],
        "col_recalls": [],
        "col_precisions": [],
        "tpr_hits": 0,
        "tpr_total": 0,
        "connected_count": 0,
        "total_cols": 0,
        "n": 0,
    }


def _update_accumulator(
    acc: dict,
    gold_tables: set,
    gold_cols: set,
    pred_tables: list,
    pred_cols: list,
    join_edges: list,
    top_25_cols: set,
) -> None:
    pred_tables_lower = {t.lower() for t in pred_tables}
    pred_cols_lower = {c.lower() for c in pred_cols}

    if gold_tables:
        t_hit = len(gold_tables & pred_tables_lower)
        acc["table_recalls"].append(t_hit / len(gold_tables))
        acc["table_precisions"].append(t_hit / len(pred_tables_lower) if pred_tables_lower else 0.0)

    if gold_cols:
        c_hit = len(gold_cols & pred_cols_lower)
        acc["col_recalls"].append(c_hit / len(gold_cols))
        acc["col_precisions"].append(c_hit / len(pred_cols_lower) if pred_cols_lower else 0.0)
        acc["tpr_hits"] += len(gold_cols & top_25_cols)
        acc["tpr_total"] += len(gold_cols)

    if is_join_connected(pred_tables, join_edges):
        acc["connected_count"] += 1

    acc["total_cols"] += len(pred_cols)
    acc["n"] += 1


def _finalize_row(method: str, k: int, acc: dict) -> dict:
    n = acc["n"]
    return {
        "method": method,
        "k": k,
        "n": n,
        "table_recall": round(sum(acc["table_recalls"]) / len(acc["table_recalls"]), 6)
        if acc["table_recalls"]
        else 0.0,
        "table_precision": round(sum(acc["table_precisions"]) / len(acc["table_precisions"]), 6)
        if acc["table_precisions"]
        else 0.0,
        "column_recall": round(sum(acc["col_recalls"]) / len(acc["col_recalls"]), 6)
        if acc["col_recalls"]
        else 0.0,
        "column_precision": round(sum(acc["col_precisions"]) / len(acc["col_precisions"]), 6)
        if acc["col_precisions"]
        else 0.0,
        "tpr_at_25": round(acc["tpr_hits"] / acc["tpr_total"], 6)
        if acc["tpr_total"]
        else 0.0,
        "join_connected_rate": round(acc["connected_count"] / n, 6) if n else 0.0,
        "mean_s_prime_cols": round(acc["total_cols"] / n, 4) if n else 0.0,
    }


def run_ablation_steiner_topk(
    data_path,
    db_dir,
    out_csv_path,
    retriever_checkpoint=None,
    top_ks=(25,),
    limit=None,
    allow_lexical=False,
    commit="",
) -> list:
    """
    Compare Steiner tree vs. Top-K retrieval alone using the same retriever and the same questions.
    Refuses to overwrite existing CSV or sidecar metadata files. Writes LF-terminated CSV and
    a sidecar .meta.json recording commit, checkpoint, and input sha256.
    """
    top_ks = tuple(int(k) for k in top_ks)
    if not top_ks:
        raise ValueError("top_ks must not be empty")

    out_file = Path(out_csv_path)
    meta_file = out_file.with_suffix(".meta.json")
    _ensure_not_exists(out_file)
    _ensure_not_exists(meta_file)

    embedding_model, checkpoint_label = load_embedding_model(retriever_checkpoint, allow_lexical)
    data_file = Path(data_path)
    input_sha256 = dataset_fingerprint(data_file)
    gold_rows = read_lf_jsonl(data_file)
    if limit is not None:
        gold_rows = gold_rows[:limit]

    max_k = max(max(top_ks), 25)
    db_cache = {}
    schema_lookup = {}

    accumulators = {}
    for k in top_ks:
        accumulators[("steiner_tree", k)] = _init_accumulator()
        accumulators[("top_k", k)] = _init_accumulator()

    for gold_row in gold_rows:
        db_id = gold_row["db_id"]
        db_path, graph, retriever = get_or_create_db_cache(
            db_id, db_dir, embedding_model, max_k, db_cache
        )

        if db_id not in schema_lookup:
            db_tables_lower = {c.table_name.lower() for c in retriever.cards}
            db_cols_lower = {f"{c.table_name}.{c.column_name}".lower() for c in retriever.cards}
            schema_lookup[db_id] = (db_tables_lower, db_cols_lower)
        db_tables_lower, db_cols_lower = schema_lookup[db_id]

        gold_tables, gold_cols = extract_gold_tables_and_columns(
            gold_row, db_tables_lower, db_cols_lower
        )

        # Compute TPR@25 once per question using the same retriever
        top_25_cards, top_25_by_table, _ = retriever.retrieve(
            question=gold_row["question"],
            evidence=gold_row.get("evidence", ""),
            top_k=25,
        )
        top_25_cols = {f"{c.table_name}.{c.column_name}".lower() for c in top_25_cards}

        for k in top_ks:
            if k == 25:
                selected_cols_by_table = top_25_by_table
            else:
                _, selected_cols_by_table, _ = retriever.retrieve(
                    question=gold_row["question"],
                    evidence=gold_row.get("evidence", ""),
                    top_k=k,
                )

            # Variant A: Top-K retrieval alone (no Steiner bridge tables or added FK/PK columns)
            tables_topk = sorted(selected_cols_by_table.keys())
            cols_topk = []
            for table_name in tables_topk:
                for col_name in selected_cols_by_table[table_name]:
                    full_col = f"{table_name}.{col_name}"
                    if full_col not in cols_topk:
                        cols_topk.append(full_col)
            table_set_lower = {t.lower() for t in tables_topk}
            join_edges_topk = sorted(
                [f"{fk.from_table}.{fk.from_column}", f"{fk.to_table}.{fk.to_column}"]
                for fk in graph.foreign_keys
                if fk.from_table.lower() in table_set_lower
                and fk.to_table.lower() in table_set_lower
            )
            _update_accumulator(
                accumulators[("top_k", k)],
                gold_tables,
                gold_cols,
                tables_topk,
                cols_topk,
                join_edges_topk,
                top_25_cols,
            )

            # Variant B: Retriever + Node-Weighted Steiner Tree
            sub_schema = NodeWeightedSteinerTree(graph).build_compact_subschema(
                db_id, selected_cols_by_table, db_path
            )
            tables_st = list(sub_schema.selected_tables)
            cols_st = []
            for table_name in tables_st:
                for col_name in sub_schema.selected_columns.get(table_name, []):
                    full_col = f"{table_name}.{col_name}"
                    if full_col not in cols_st:
                        cols_st.append(full_col)
            join_edges_st = sorted(
                [f"{t1}.{c1}", f"{t2}.{c2}"]
                for t1, c1, t2, c2 in sub_schema.foreign_keys
            )
            _update_accumulator(
                accumulators[("steiner_tree", k)],
                gold_tables,
                gold_cols,
                tables_st,
                cols_st,
                join_edges_st,
                top_25_cols,
            )

    rows = []
    for k in top_ks:
        rows.append(_finalize_row("steiner_tree", k, accumulators[("steiner_tree", k)]))
        rows.append(_finalize_row("top_k", k, accumulators[("top_k", k)]))

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    resolved_commit = str(commit).strip() or _detect_git_commit()
    meta = {
        "commit": resolved_commit,
        "retriever_checkpoint": _normalize_checkpoint_label(checkpoint_label),
        "input_path": _normalize_checkpoint_label(str(data_file)),
        "input_sha256": input_sha256,
        "output_csv": out_file.name,
        "output_csv_sha256": dataset_fingerprint(out_file),
        "top_ks": list(top_ks),
        "n": len(gold_rows),
        "limit": limit,
        "allow_lexical": bool(allow_lexical),
    }
    with meta_file.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return rows


def count_s_prime_overlength(
    data_path,
    s_prime_path,
    db_dir,
    tokenizer,
    max_length=2048,
    limit=None,
) -> dict:
    """
    Count how many training examples still exceed max_length tokens when using S'
    instead of the full database schema (with prompt_format="v2").
    """
    sprime_tables = load_sprime(s_prime_path)
    schema_fn = make_sprime_schema_fn(sprime_tables, str(db_dir))
    collator = CompletionOnlyDataCollator(
        tokenizer, max_length=max_length, prompt_format="v2"
    )

    rows = read_lf_jsonl(data_path)
    if limit is not None:
        rows = rows[:limit]

    stem = Path(data_path).stem
    kept = 0
    dropped = 0
    for idx, row in enumerate(rows):
        raw_qid = row.get("question_id")
        if isinstance(raw_qid, str) and raw_qid.startswith(f"{stem}:"):
            row_id = raw_qid
        else:
            row_id = f"{stem}:{idx}"
        sprime_row = dict(row, schema=schema_fn(row, row_id))
        try:
            collator.encode_example(sprime_row)
        except ValueError as err:
            if "max_length=" not in str(err):
                raise
            dropped += 1
        else:
            kept += 1

    total = kept + dropped
    return {
        "n": total,
        "n_kept": kept,
        "n_dropped_overlength": dropped,
        "max_length": max_length,
        "prompt_format": "v2",
        "overlength_rate": round(dropped / total, 6) if total else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run S1.3 Steiner tree vs. Top-K ablation and optional S' overlength count."
    )
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--db_dir", required=True)
    parser.add_argument("--out_csv_path", default=None)
    parser.add_argument("--retriever_checkpoint", default=None)
    parser.add_argument("--commit", default="")
    parser.add_argument("--top_ks", default="25", help="Comma-separated k values, e.g. 25 or 10,15,25")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow_lexical", action="store_true")
    parser.add_argument("--train_data_path", default=None)
    parser.add_argument("--s_prime_train_path", default=None)
    parser.add_argument("--out_overlength_json", default=None)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--tokenizer_id", default=DEFAULT_TOKENIZER_ID)
    parser.add_argument("--tokenizer_revision", default="")
    args = parser.parse_args()

    output = {}

    if args.data_path and args.out_csv_path:
        top_ks = tuple(int(x.strip()) for x in args.top_ks.split(",") if x.strip())
        ablation_rows = run_ablation_steiner_topk(
            data_path=args.data_path,
            db_dir=args.db_dir,
            out_csv_path=args.out_csv_path,
            retriever_checkpoint=args.retriever_checkpoint,
            top_ks=top_ks,
            limit=args.limit,
            allow_lexical=args.allow_lexical,
            commit=args.commit,
        )
        output["ablation"] = ablation_rows

    if args.train_data_path and args.s_prime_train_path:
        if args.out_overlength_json:
            _ensure_not_exists(Path(args.out_overlength_json))

        from transformers import AutoTokenizer

        pinned_revision = resolve_tokenizer_revision(args.tokenizer_id, args.tokenizer_revision)
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_id,
            revision=pinned_revision,
        )
        overlength_stats = count_s_prime_overlength(
            data_path=args.train_data_path,
            s_prime_path=args.s_prime_train_path,
            db_dir=args.db_dir,
            tokenizer=tokenizer,
            max_length=args.max_length,
            limit=args.limit,
        )
        overlength_stats.update(
            {
                "tokenizer_id": args.tokenizer_id,
                "tokenizer_revision": pinned_revision,
                "train_data_path": _normalize_checkpoint_label(str(args.train_data_path)),
                "train_data_sha256": dataset_fingerprint(Path(args.train_data_path)),
                "s_prime_train_path": _normalize_checkpoint_label(str(args.s_prime_train_path)),
                "s_prime_train_sha256": dataset_fingerprint(Path(args.s_prime_train_path)),
                "commit": str(args.commit).strip() or _detect_git_commit(),
                "command": "python " + " ".join(shlex.quote(a) for a in sys.argv),
            }
        )
        output["overlength"] = overlength_stats
        if args.out_overlength_json:
            out_json = Path(args.out_overlength_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            with out_json.open("w", encoding="utf-8", newline="\n") as f:
                json.dump(overlength_stats, f, indent=2, ensure_ascii=False)
                f.write("\n")

    if not output:
        parser.error("Provide (--data_path and --out_csv_path) and/or (--train_data_path and --s_prime_train_path).")

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
