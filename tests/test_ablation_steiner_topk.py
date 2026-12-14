import csv
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from scripts.ablation_steiner_topk import (
    CSV_FIELDNAMES,
    count_s_prime_overlength,
    run_ablation_steiner_topk,
)
from scripts.export_s_prime import export_s_prime


REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_DATA = REPO_ROOT / "data" / "mini" / "mini_bird.jsonl"
MINI_DB_DIR = REPO_ROOT / "data" / "mini"
COMMIT = "e599095f674678c05b56477f04a5fe27703f15f9"


class _DummyTokenizer:
    """Minimal word-level tokenizer for CPU unit tests without HuggingFace downloads."""

    eos_token_id = 2

    def encode(self, text, add_special_tokens=True):
        tokens = [i + 10 for i, _ in enumerate(str(text).split())]
        if add_special_tokens:
            tokens = [1] + tokens
        return tokens


class TestAblationSteinerTopK(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("sqlglot") is not None,
        "sqlglot is required",
    )
    def test_ablation_csv_schema_and_same_n(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "ablation_steiner_topk.csv"
            rows = run_ablation_steiner_topk(
                data_path=MINI_DATA,
                db_dir=MINI_DB_DIR,
                out_csv_path=out_csv,
                retriever_checkpoint=None,
                top_ks=(25,),
                allow_lexical=True,
                commit=COMMIT,
            )
            self.assertEqual(len(rows), 2)
            self.assertTrue(out_csv.is_file())

            # CSV must use LF-only line endings (no CR bytes)
            raw_bytes = out_csv.read_bytes()
            self.assertNotIn(b"\r", raw_bytes)

            with out_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, CSV_FIELDNAMES)
                csv_rows = list(reader)

            self.assertEqual(len(csv_rows), 2)
            self.assertEqual([r["method"] for r in csv_rows], ["steiner_tree", "top_k"])
            self.assertEqual(csv_rows[0]["n"], csv_rows[1]["n"])
            self.assertEqual(csv_rows[0]["tpr_at_25"], csv_rows[1]["tpr_at_25"])
            self.assertGreater(int(csv_rows[0]["n"]), 0)

            # Sidecar metadata records commit, checkpoint, and input sha256
            meta_file = out_csv.with_suffix(".meta.json")
            self.assertTrue(meta_file.is_file())
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(meta["commit"], COMMIT)
            self.assertEqual(meta["retriever_checkpoint"], "lexical_ablation")
            self.assertEqual(len(meta["input_sha256"]), 64)

    def test_steiner_connects_bridge_table_where_topk_disconnects_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = Path(tmp) / "dbs"
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = db_dir / "shop_bridge.sqlite"

            conn = sqlite3.connect(db_path)
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("CREATE TABLE users (user_id INTEGER PRIMARY KEY, username TEXT);")
            conn.execute(
                "CREATE TABLE products (product_id INTEGER PRIMARY KEY, product_title TEXT);"
            )
            conn.execute(
                "CREATE TABLE orders ("
                "order_id INTEGER PRIMARY KEY, "
                "user_id INTEGER, "
                "product_id INTEGER, "
                "FOREIGN KEY (user_id) REFERENCES users(user_id), "
                "FOREIGN KEY (product_id) REFERENCES products(product_id)"
                ");"
            )
            conn.commit()
            conn.close()

            data_path = Path(tmp) / "bridge_eval.jsonl"
            row = {
                "db_id": "shop_bridge",
                "question": "Find username and product_title",
                "evidence": "",
                "positive_tables": ["users", "orders", "products"],
                "positive_columns": ["users.username", "products.product_title"],
            }
            data_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            out_csv = Path(tmp) / "ablation.csv"
            rows = run_ablation_steiner_topk(
                data_path=data_path,
                db_dir=db_dir,
                out_csv_path=out_csv,
                retriever_checkpoint=None,
                top_ks=(2,),
                allow_lexical=True,
                commit=COMMIT,
            )

            # Verify LF line endings and sidecar metadata without requiring sqlglot
            self.assertNotIn(b"\r", out_csv.read_bytes())
            meta_file = out_csv.with_suffix(".meta.json")
            self.assertTrue(meta_file.is_file())
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(meta["commit"], COMMIT)
            self.assertEqual(len(meta["input_sha256"]), 64)

            by_method = {r["method"]: r for r in rows}
            self.assertEqual(by_method["steiner_tree"]["join_connected_rate"], 1.0)
            self.assertEqual(by_method["top_k"]["join_connected_rate"], 0.0)
            self.assertGreaterEqual(
                by_method["steiner_tree"]["mean_s_prime_cols"],
                by_method["top_k"]["mean_s_prime_cols"],
            )

            # Second write to the same output path must be refused
            with self.assertRaises(FileExistsError):
                run_ablation_steiner_topk(
                    data_path=data_path,
                    db_dir=db_dir,
                    out_csv_path=out_csv,
                    retriever_checkpoint=None,
                    top_ks=(2,),
                    allow_lexical=True,
                    commit=COMMIT,
                )

    def test_count_s_prime_overlength(self):
        with tempfile.TemporaryDirectory() as tmp:
            s_prime_path = Path(tmp) / "s_prime_mini.jsonl"
            export_s_prime(
                data_path=MINI_DATA,
                db_dir=MINI_DB_DIR,
                out_path=s_prime_path,
                retriever_checkpoint=None,
                commit=COMMIT,
                top_k=5,
                allow_lexical=True,
            )

            tok = _DummyTokenizer()
            # Very large max_length keeps all examples
            all_kept = count_s_prime_overlength(
                data_path=MINI_DATA,
                s_prime_path=s_prime_path,
                db_dir=MINI_DB_DIR,
                tokenizer=tok,
                max_length=10000,
            )
            self.assertGreater(all_kept["n"], 0)
            self.assertEqual(all_kept["n_kept"], all_kept["n"])
            self.assertEqual(all_kept["n_dropped_overlength"], 0)
            self.assertEqual(all_kept["prompt_format"], "v2")

            # Tiny max_length drops all examples
            all_dropped = count_s_prime_overlength(
                data_path=MINI_DATA,
                s_prime_path=s_prime_path,
                db_dir=MINI_DB_DIR,
                tokenizer=tok,
                max_length=5,
            )
            self.assertEqual(all_dropped["n"], all_kept["n"])
            self.assertEqual(all_dropped["n_kept"], 0)
            self.assertEqual(all_dropped["n_dropped_overlength"], all_kept["n"])


if __name__ == "__main__":
    unittest.main()
