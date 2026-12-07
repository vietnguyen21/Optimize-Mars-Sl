"""
Export the reduced tables and columns (S') for each question to a .jsonl file.
"""

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.grounding.column_card import ColumnCardExtractor
from src.grounding.embedding_retriever import LitESQLEmbeddingRetriever
from src.grounding.graph_builder import SchemaGraphBuilder
from src.grounding.steiner_tree import NodeWeightedSteinerTree
from src.training.runtime import dataset_fingerprint, resolve_db
from src.training.train_embedding import format_column_card_text


def load_embedding_model(retriever_checkpoint, allow_lexical=False):
    # Load the embedding model; without a model, only continue when the allow_lexical test mode is on
    if retriever_checkpoint:
        from sentence_transformers import SentenceTransformer

        device = os.environ.get("GROUNDING_DEVICE", "cpu")
        return SentenceTransformer(str(retriever_checkpoint), device=device), str(retriever_checkpoint)

    if not allow_lexical:
        raise ValueError("retriever_checkpoint is required")

    return None, "lexical_ablation"


def get_or_create_db_cache(db_id, db_dir, embedding_model, top_k, db_cache):
    # Read each database schema and embed its columns once, cache in db_cache for later questions
    if db_id in db_cache:
        return db_cache[db_id]

    db_path = resolve_db(db_dir, db_id)
    cards = ColumnCardExtractor().extract_from_sqlite(db_path)
    graph = SchemaGraphBuilder.build_from_sqlite(db_path, db_id=db_id)
    retriever = LitESQLEmbeddingRetriever(cards=cards, top_k=top_k)

    if embedding_model is not None:
        retriever.model = embedding_model
        retriever.model_loaded = True  # Must be set so retriever.retrieve() uses vectors instead of keyword search
        card_texts = [format_column_card_text(card.model_dump()) for card in cards]
        retriever.card_vectors = embedding_model.encode(
            card_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    db_cache[db_id] = (db_path, graph, retriever)
    return db_cache[db_id]


def export_s_prime(
    data_path,
    db_dir,
    out_path,
    retriever_checkpoint,
    commit,
    top_k=25,
    limit=None,
    allow_lexical=False,
) -> dict:
    """Read the question file, filter tables/columns via Retriever + Steiner Tree, and write a .jsonl file."""
    if not commit:
        raise ValueError("commit is required")

    embedding_model, checkpoint_label = load_embedding_model(retriever_checkpoint, allow_lexical)

    # Split lines strictly on LF (\n) so a stray \r inside a question does not split it
    raw_text = Path(data_path).read_bytes().decode("utf-8")
    raw_lines = raw_text.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()
    raw_lines = [line.rstrip("\r") for line in raw_lines]

    if limit is not None:
        raw_lines = raw_lines[:limit]

    file_stem = Path(data_path).stem
    db_cache = {}
    output_rows = []
    n_disconnected = 0

    for row_index, raw_line in enumerate(raw_lines):
        row = json.loads(raw_line)
        db_id = row["db_id"]

        db_path, graph, retriever = get_or_create_db_cache(
            db_id, db_dir, embedding_model, top_k, db_cache
        )

        # Step 1: score columns and keep the top_k closest to the question
        _, selected_cols_by_table, _ = retriever.retrieve(
            question=row["question"],
            evidence=row.get("evidence", ""),
            top_k=top_k,
        )

        # Step 2: the Steiner tree adds bridge tables and the foreign-key columns needed for JOINs
        sub_schema = NodeWeightedSteinerTree(graph).build_compact_subschema(
            db_id, selected_cols_by_table, db_path
        )

        if not sub_schema.graph_connectivity_verified:
            n_disconnected += 1

        tables = list(sub_schema.selected_tables)
        columns = []
        for table_name in tables:
            for col_name in sub_schema.selected_columns.get(table_name, []):
                full_col = f"{table_name}.{col_name}"
                if full_col not in columns:
                    columns.append(full_col)

        join_edges = sorted(
            [f"{t1}.{c1}", f"{t2}.{c2}"]
            for t1, c1, t2, c2 in sub_schema.foreign_keys
        )

        output_rows.append(
            {
                "question_id": f"{file_stem}:{row_index}",
                "db_id": db_id,
                "tables": tables,
                "columns": columns,
                "join_edges": join_edges,
                "retriever_checkpoint": checkpoint_label,
                "commit": str(commit).strip(),
            }
        )

    output_file = Path(out_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as f:
        for item in output_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "n": len(output_rows),
        "sha256": dataset_fingerprint(output_file),
        "n_disconnected": n_disconnected,
    }


def main():
    parser = argparse.ArgumentParser(description="Export compact sub-schema (S') to JSONL.")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--db_dir", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--retriever_checkpoint", default=None)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--top_k", type=int, default=25)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow_lexical", action="store_true")
    args = parser.parse_args()

    summary = export_s_prime(**vars(args))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
