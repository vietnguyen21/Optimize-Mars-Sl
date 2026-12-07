"""
Đánh giá chất lượng lược đồ rút gọn S' (recall/precision bảng & cột, TPR@25, tỉ lệ JOIN liên thông, số cột trung bình).
"""

import argparse
from collections import deque
import json
from pathlib import Path
import sys

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.export_s_prime import get_or_create_db_cache, load_embedding_model


def read_lf_jsonl(path) -> list:
    # Tách dòng chuẩn theo ký tự LF (\n), giống hệt cách đọc trong export_s_prime.py
    raw_text = Path(path).read_bytes().decode("utf-8")
    lines = raw_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [json.loads(line.rstrip("\r")) for line in lines]


def extract_gold_tables_and_columns(row: dict, db_tables_lower: set, db_cols_lower: set):
    """
    Lấy danh sách bảng đúng và cột đúng từ câu SQL đáp án gốc.
    Hỗ trợ sẵn trường positive_tables / positive_columns nếu chạy unit test không có sqlglot.
    """
    if "positive_columns" in row or "positive_tables" in row:
        cols = {c.lower() for c in row.get("positive_columns", []) if c.lower() in db_cols_lower}
        if "positive_tables" in row:
            tbls = {t.lower() for t in row["positive_tables"] if t.lower() in db_tables_lower}
        else:
            tbls = {c.rsplit(".", 1)[0] for c in cols}
        return tbls, cols

    try:
        import sqlglot
        from sqlglot import exp
        from sqlglot.optimizer.scope import traverse_scope
    except ImportError as exc:
        raise ImportError("sqlglot is required to parse gold SQL") from exc

    sql = row.get("SQL", row.get("answer", ""))
    tree = sqlglot.parse_one(sql, read="sqlite")

    gold_tables = set()
    gold_columns = set()

    for scope in traverse_scope(tree):
        aliases = {
            alias.lower(): source.name.lower()
            for alias, source in scope.sources.items()
            if isinstance(source, exp.Table) and source.name.lower() in db_tables_lower
        }
        gold_tables.update(aliases.values())

        for column in scope.columns:
            if column.name == "*":
                continue
            col_lower = column.name.lower()
            if column.table:
                tbl = aliases.get(column.table.lower())
                if tbl and f"{tbl}.{col_lower}" in db_cols_lower:
                    gold_columns.add(f"{tbl}.{col_lower}")
            else:
                for tbl in aliases.values():
                    candidate = f"{tbl}.{col_lower}"
                    if candidate in db_cols_lower:
                        gold_columns.add(candidate)

        # Xử lý SELECT * hoặc SELECT T1.* (không tính COUNT(*) là lấy toàn bộ cột)
        for projection in getattr(scope.expression, "selects", []):
            if isinstance(projection, exp.Star):
                gold_columns.update(c for c in db_cols_lower if c.rsplit(".", 1)[0] in aliases.values())
            elif isinstance(projection, exp.Column) and projection.is_star:
                tbl = aliases.get(projection.table.lower())
                if tbl:
                    gold_columns.update(c for c in db_cols_lower if c.rsplit(".", 1)[0] == tbl)

    return gold_tables, gold_columns


def is_join_connected(tables: list, join_edges: list) -> bool:
    """
    Kiểm tra các bảng trong S' có nối liền thành một cụm duy nhất qua join_edges hay không.
    Nếu chỉ có 0 hoặc 1 bảng thì mặc nhiên là liên thông.
    """
    table_set = {t.lower() for t in tables}
    if len(table_set) <= 1:
        return True

    adjacency = {t: set() for t in table_set}
    for edge in join_edges:
        if len(edge) != 2:
            continue
        t1 = edge[0].rsplit(".", 1)[0].lower()
        t2 = edge[1].rsplit(".", 1)[0].lower()
        if t1 in table_set and t2 in table_set and t1 != t2:
            adjacency[t1].add(t2)
            adjacency[t2].add(t1)

    start = next(iter(table_set))
    visited = {start}
    queue = deque([start])
    while queue:
        curr = queue.popleft()
        for nxt in adjacency[curr]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    return len(visited) == len(table_set)


def evaluate_s_prime(
    data_path,
    s_prime_path,
    db_dir,
    out_path,
    retriever_checkpoint=None,
    split="cal_a",
    temperature=0.05,
    seed=42,
    commit="",
    top_k=25,
    allow_lexical=False,
) -> dict:
    """
    So sánh file s_prime_*.jsonl với câu hỏi/SQL gốc và ghi ra file retrieval_metrics.json.
    """
    if not commit or not str(commit).strip():
        raise ValueError("commit is required")

    embedding_model, _ = load_embedding_model(retriever_checkpoint, allow_lexical)

    gold_rows = read_lf_jsonl(data_path)
    pred_rows = read_lf_jsonl(s_prime_path)

    if len(gold_rows) != len(pred_rows):
        raise ValueError(
            f"Row count mismatch: {len(gold_rows)} in {data_path} vs {len(pred_rows)} in {s_prime_path}"
        )

    file_stem = Path(data_path).stem
    db_cache = {}
    schema_lookup = {}

    table_recalls = []
    table_precisions = []
    col_recalls = []
    col_precisions = []
    tpr_hits = 0
    tpr_total = 0
    connected_count = 0
    total_s_prime_cols = 0

    for idx, (gold_row, pred_row) in enumerate(zip(gold_rows, pred_rows)):
        expected_qid = f"{file_stem}:{idx}"
        if pred_row.get("question_id") != expected_qid:
            raise ValueError(
                f"question_id mismatch at line {idx}: expected {expected_qid}, got {pred_row.get('question_id')}"
            )
        db_id = gold_row["db_id"]
        if pred_row.get("db_id") != db_id:
            raise ValueError(f"db_id mismatch at line {idx}")

        _, _, retriever = get_or_create_db_cache(db_id, db_dir, embedding_model, top_k, db_cache)
        if db_id not in schema_lookup:
            db_tables_lower = {c.table_name.lower() for c in retriever.cards}
            db_cols_lower = {f"{c.table_name}.{c.column_name}".lower() for c in retriever.cards}
            schema_lookup[db_id] = (db_tables_lower, db_cols_lower)
        db_tables_lower, db_cols_lower = schema_lookup[db_id]

        gold_tables, gold_cols = extract_gold_tables_and_columns(
            gold_row, db_tables_lower, db_cols_lower
        )

        pred_tables = {t.lower() for t in pred_row["tables"]}
        pred_cols = {c.lower() for c in pred_row["columns"]}

        if gold_tables:
            t_hit = len(gold_tables & pred_tables)
            table_recalls.append(t_hit / len(gold_tables))
            table_precisions.append(t_hit / len(pred_tables) if pred_tables else 0.0)

        if gold_cols:
            c_hit = len(gold_cols & pred_cols)
            col_recalls.append(c_hit / len(gold_cols))
            col_precisions.append(c_hit / len(pred_cols) if pred_cols else 0.0)

            # TPR@25 của riêng bước Retriever (trước khi cây Steiner bù thêm cột khóa ngoại)
            top_cards, _, _ = retriever.retrieve(
                question=gold_row["question"],
                evidence=gold_row.get("evidence", ""),
                top_k=top_k,
            )
            top_k_cols = {f"{c.table_name}.{c.column_name}".lower() for c in top_cards}
            tpr_hits += len(gold_cols & top_k_cols)
            tpr_total += len(gold_cols)

        if is_join_connected(pred_row["tables"], pred_row["join_edges"]):
            connected_count += 1

        total_s_prime_cols += len(pred_row["columns"])

    n = len(gold_rows)
    metrics = {
        "split": str(split),
        "n": n,
        "table_recall": round(sum(table_recalls) / len(table_recalls), 6) if table_recalls else 0.0,
        "table_precision": round(sum(table_precisions) / len(table_precisions), 6) if table_precisions else 0.0,
        "column_recall": round(sum(col_recalls) / len(col_recalls), 6) if col_recalls else 0.0,
        "column_precision": round(sum(col_precisions) / len(col_precisions), 6) if col_precisions else 0.0,
        "tpr_at_25": round(tpr_hits / tpr_total, 6) if tpr_total else 0.0,
        "join_connected_rate": round(connected_count / n, 6) if n else 0.0,
        "mean_s_prime_cols": round(total_s_prime_cols / n, 4) if n else 0.0,
        "temperature": float(temperature),
        "seed": int(seed),
        "commit": str(commit).strip(),
    }

    output_file = Path(out_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate S' retrieval metrics.")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--s_prime_path", required=True)
    parser.add_argument("--db_dir", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--retriever_checkpoint", default=None)
    parser.add_argument("--split", default="cal_a")
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--top_k", type=int, default=25)
    parser.add_argument("--allow_lexical", action="store_true")
    args = parser.parse_args()

    res = evaluate_s_prime(**vars(args))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
