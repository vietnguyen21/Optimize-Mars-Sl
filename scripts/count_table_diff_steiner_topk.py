"""
Count how many questions have a different selected table set between Top-K retrieval
alone and Node-Weighted Steiner Tree (same retriever, same k).
Optionally exports Top-K S' to a NEW file outside any export/ directory (never overwrites).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.eval_retrieval import read_lf_jsonl
from scripts.export_s_prime import get_or_create_db_cache, load_embedding_model
from src.grounding.steiner_tree import NodeWeightedSteinerTree
from src.training.runtime import dataset_fingerprint


DRIVE_PREFIX = "/content/drive/MyDrive/Text2SQL_Colab/"
STEM_TO_SPLIT = {
    "train": "train",
    "retrieval_dev": "cal_a",
    "cal_b": "cal_b",
    "test": "test",
}


def _rel_path(path_str: str) -> str:
    s = str(path_str)
    if s.startswith(DRIVE_PREFIX):
        return s[len(DRIVE_PREFIX) :]
    return s


def _ensure_not_exists(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")


def _refuse_frozen_export_dir(path: Path) -> None:
    """Reject any path resolving into or named 'export/' (handles relative paths and '..')."""
    resolved = path.resolve()
    if any(part.lower() == "export" for part in resolved.parts):
        raise ValueError(
            f"Refusing to write inside an export/ directory ({resolved}); use members/m1/work/ instead."
        )


def _infer_split(data_file: Path, rows: list) -> str:
    if rows:
        first_split = rows[0].get("split")
        if isinstance(first_split, str) and first_split.strip():
            return first_split.strip()
    stem = data_file.stem
    return STEM_TO_SPLIT.get(stem, stem)


def count_table_diff_steiner_topk(
    data_path,
    db_dir,
    out_json_path,
    retriever_checkpoint=None,
    commit="",
    top_k=25,
    limit=None,
    allow_lexical=False,
    out_topk_sprime_path=None,
) -> dict:
    """
    Compare table sets produced by Top-K alone vs. Steiner Tree on every question.
    Writes summary JSON (LF-only) and optional Top-K S' JSONL without overwriting
    and refuses any output path resolving inside an export/ directory.
    """
    out_json = Path(out_json_path)
    _refuse_frozen_export_dir(out_json)
    _ensure_not_exists(out_json)

    out_topk_file = None
    if out_topk_sprime_path:
        out_topk_file = Path(out_topk_sprime_path)
        _refuse_frozen_export_dir(out_topk_file)
        _ensure_not_exists(out_topk_file)

    embedding_model, checkpoint_label = load_embedding_model(retriever_checkpoint, allow_lexical)
    data_file = Path(data_path)
    rows = read_lf_jsonl(data_file)
    if limit is not None:
        rows = rows[:limit]

    split_name = _infer_split(data_file, rows)
    file_stem = data_file.stem
    db_cache = {}
    diff_examples = []
    diff_by_db = Counter()
    topk_sprime_rows = []
    rel_ckpt = _rel_path(checkpoint_label)

    for idx, row in enumerate(rows):
        db_id = row["db_id"]
        db_path, graph, retriever = get_or_create_db_cache(
            db_id, db_dir, embedding_model, top_k, db_cache
        )

        _, selected_cols_by_table, _ = retriever.retrieve(
            question=row["question"],
            evidence=row.get("evidence", ""),
            top_k=top_k,
        )

        tables_topk = sorted(selected_cols_by_table.keys())
        sub_schema = NodeWeightedSteinerTree(graph).build_compact_subschema(
            db_id, selected_cols_by_table, db_path
        )
        tables_steiner = sorted(sub_schema.selected_tables)

        set_topk = {t.lower() for t in tables_topk}
        set_steiner = {t.lower() for t in tables_steiner}

        if set_topk != set_steiner:
            qid = f"{file_stem}:{idx}"
            added = sorted(set_steiner - set_topk)
            removed = sorted(set_topk - set_steiner)
            diff_by_db[db_id] += 1
            diff_examples.append(
                {
                    "question_id": qid,
                    "db_id": db_id,
                    "n_tables_topk": len(set_topk),
                    "n_tables_steiner": len(set_steiner),
                    "added_by_steiner": added,
                    "removed_by_steiner": removed,
                }
            )

        if out_topk_file is not None:
            cols_topk = []
            for tbl in tables_topk:
                for col in selected_cols_by_table[tbl]:
                    full_col = f"{tbl}.{col}"
                    if full_col not in cols_topk:
                        cols_topk.append(full_col)
            join_edges_topk = sorted(
                [f"{fk.from_table}.{fk.from_column}", f"{fk.to_table}.{fk.to_column}"]
                for fk in graph.foreign_keys
                if fk.from_table.lower() in set_topk and fk.to_table.lower() in set_topk
            )
            topk_sprime_rows.append(
                {
                    "question_id": f"{file_stem}:{idx}",
                    "db_id": db_id,
                    "tables": tables_topk,
                    "columns": cols_topk,
                    "join_edges": join_edges_topk,
                    "retriever_checkpoint": rel_ckpt,
                    "commit": str(commit).strip(),
                }
            )

    n_total = len(rows)
    n_diff = len(diff_examples)
    pct_diff = round((n_diff / n_total) * 100.0, 4) if n_total else 0.0

    topk_sha256 = None
    if out_topk_file is not None:
        out_topk_file.parent.mkdir(parents=True, exist_ok=True)
        with out_topk_file.open("w", encoding="utf-8", newline="\n") as f:
            for item in topk_sprime_rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        topk_sha256 = dataset_fingerprint(out_topk_file)

    summary = {
        "split": split_name,
        "n": n_total,
        "k": int(top_k),
        "n_table_set_diff": n_diff,
        "pct_table_set_diff": pct_diff,
        "exceeds_10_percent": pct_diff > 10.0,
        "diff_count_by_db": dict(sorted(diff_by_db.items(), key=lambda kv: (-kv[1], kv[0]))),
        "retriever_checkpoint": rel_ckpt,
        "commit": str(commit).strip(),
        "input_path": _rel_path(str(data_file)),
        "input_sha256": dataset_fingerprint(data_file),
        "topk_sprime_path": _rel_path(str(out_topk_file)) if out_topk_file else None,
        "topk_sprime_sha256": topk_sha256,
        "diff_examples": diff_examples,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Count questions whose table set differs between Top-K and Steiner Tree."
    )
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--db_dir", required=True)
    parser.add_argument("--out_json_path", required=True)
    parser.add_argument("--retriever_checkpoint", default=None)
    parser.add_argument("--commit", default="")
    parser.add_argument("--top_k", type=int, default=25)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow_lexical", action="store_true")
    parser.add_argument("--out_topk_sprime_path", default=None)
    args = parser.parse_args()

    res = count_table_diff_steiner_topk(**vars(args))
    compact = {k: v for k, v in res.items() if k != "diff_examples"}
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
