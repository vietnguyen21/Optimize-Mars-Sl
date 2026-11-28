import json
from pathlib import Path
import re
import tempfile
import unittest

from scripts.export_s_prime import export_s_prime


REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_DATA = REPO_ROOT / "data" / "mini" / "mini_bird.jsonl"
MINI_DB_DIR = REPO_ROOT / "data" / "mini"

EXPECTED_KEYS = {
    "question_id",
    "db_id",
    "tables",
    "columns",
    "join_edges",
    "retriever_checkpoint",
    "commit",
}


class TestExportSPrime(unittest.TestCase):
    def test_missing_checkpoint_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "out.jsonl"
            with self.assertRaises(ValueError):
                export_s_prime(
                    data_path=str(MINI_DATA),
                    db_dir=str(MINI_DB_DIR),
                    out_path=str(out_path),
                    retriever_checkpoint=None,
                    commit="cac2f3e",
                    allow_lexical=False,
                )

    def test_row_count_schema_no_gold_sql_and_question_id_format(self):
        with MINI_DATA.open("r", encoding="utf-8") as f:
            input_lines = [line for line in f if line.strip()]

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "s_prime_mini.jsonl"
            summary = export_s_prime(
                data_path=str(MINI_DATA),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out_path),
                retriever_checkpoint=None,
                commit="cac2f3e",
                top_k=5,
                allow_lexical=True,
            )

            self.assertEqual(summary["n"], len(input_lines))

            with out_path.open("r", encoding="utf-8") as f:
                output_rows = [json.loads(line) for line in f]

            self.assertEqual(len(output_rows), len(input_lines))

            for idx, row in enumerate(output_rows):
                self.assertEqual(set(row.keys()), EXPECTED_KEYS)
                self.assertNotIn("SQL", row)
                self.assertNotIn("sql", row)
                self.assertNotIn("answer", row)
                self.assertEqual(row["question_id"], f"mini_bird:{idx}")
                self.assertRegex(row["question_id"], r"^[^:]+:\d+$")
                self.assertEqual(row["retriever_checkpoint"], "lexical_ablation")
                self.assertEqual(row["commit"], "cac2f3e")

    def test_first_question_spot_check_and_bridge_table_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "s_prime_top3.jsonl"
            export_s_prime(
                data_path=str(MINI_DATA),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out_path),
                retriever_checkpoint=None,
                commit="cac2f3e",
                top_k=3,
                limit=5,
                allow_lexical=True,
            )

            with out_path.open("r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]

            self.assertEqual(len(rows), 5)

            # Câu 1: kiểm tra tables == ['clients', 'districts'] và cạnh nối district_id
            first = rows[0]
            self.assertEqual(first["tables"], ["clients", "districts"])
            self.assertIn(
                ["clients.district_id", "districts.district_id"],
                first["join_edges"],
            )

            # Câu 3: nối clients với cards phải tự thêm bảng cầu nối accounts
            third = rows[2]
            self.assertIn("clients", third["tables"])
            self.assertIn("cards", third["tables"])
            self.assertIn("accounts", third["tables"])

    def test_deterministic_sha256_across_two_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "run1.jsonl"
            out2 = Path(tmp) / "run2.jsonl"

            res1 = export_s_prime(
                data_path=str(MINI_DATA),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out1),
                retriever_checkpoint=None,
                commit="cac2f3e",
                top_k=5,
                allow_lexical=True,
            )
            res2 = export_s_prime(
                data_path=str(MINI_DATA),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out2),
                retriever_checkpoint=None,
                commit="cac2f3e",
                top_k=5,
                allow_lexical=True,
            )

            self.assertEqual(res1["sha256"], res2["sha256"])
            self.assertEqual(out1.read_bytes(), out2.read_bytes())


if __name__ == "__main__":
    unittest.main()
