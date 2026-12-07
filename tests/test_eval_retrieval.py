import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from scripts.eval_retrieval import evaluate_s_prime, is_join_connected
from scripts.export_s_prime import export_s_prime


REPO_ROOT = Path(__file__).resolve().parents[1]
MINI_DATA = REPO_ROOT / "data" / "mini" / "mini_bird.jsonl"
MINI_DB_DIR = REPO_ROOT / "data" / "mini"
COMMIT = "7e63ee00d0c8702f64acf979bdca9c0ff33795a5"

EXPECTED_METRIC_KEYS = {
    "split",
    "n",
    "table_recall",
    "table_precision",
    "column_recall",
    "column_precision",
    "tpr_at_25",
    "join_connected_rate",
    "mean_s_prime_cols",
    "temperature",
    "seed",
    "commit",
}


class TestEvalRetrieval(unittest.TestCase):
    def test_is_join_connected(self):
        self.assertTrue(is_join_connected(["clients"], []))
        self.assertTrue(
            is_join_connected(
                ["clients", "districts"],
                [["clients.district_id", "districts.district_id"]],
            )
        )
        self.assertFalse(is_join_connected(["clients", "cards"], []))

    def test_exact_metric_math_on_known_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "sample.jsonl"
            s_prime_path = Path(tmp) / "s_prime.jsonl"
            out_path = Path(tmp) / "retrieval_metrics.json"

            # Câu 0: cần 2 cột trên 2 bảng; Câu 1: cần 2 cột trên 2 bảng
            gold_rows = [
                {
                    "db_id": "financial_mini",
                    "question": "How many clients are registered in the Bohemia region?",
                    "evidence": "Bohemia region is in districts",
                    "positive_tables": ["clients", "districts"],
                    "positive_columns": ["clients.client_id", "districts.region"],
                },
                {
                    "db_id": "financial_mini",
                    "question": "Client name and card type",
                    "evidence": "",
                    "positive_tables": ["clients", "cards"],
                    "positive_columns": ["clients.name", "cards.card_type"],
                },
            ]
            data_path.write_text(
                "".join(json.dumps(r) + "\n" for r in gold_rows),
                encoding="utf-8",
            )

            # Câu 0 dự đoán đúng 100% và nối liền; Câu 1 chỉ trúng 1/2 cột, chọn 2 bảng nhưng rỗng join_edges
            pred_rows = [
                {
                    "question_id": "sample:0",
                    "db_id": "financial_mini",
                    "tables": ["clients", "districts"],
                    "columns": ["clients.client_id", "districts.region"],
                    "join_edges": [["clients.district_id", "districts.district_id"]],
                    "retriever_checkpoint": "lexical_ablation",
                    "commit": COMMIT,
                },
                {
                    "question_id": "sample:1",
                    "db_id": "financial_mini",
                    "tables": ["clients", "cards"],
                    "columns": ["clients.name", "clients.gender"],
                    "join_edges": [],
                    "retriever_checkpoint": "lexical_ablation",
                    "commit": COMMIT,
                },
            ]
            s_prime_path.write_text(
                "".join(json.dumps(r) + "\n" for r in pred_rows),
                encoding="utf-8",
            )

            metrics = evaluate_s_prime(
                data_path=str(data_path),
                s_prime_path=str(s_prime_path),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out_path),
                retriever_checkpoint=None,
                split="cal_a",
                temperature=0.05,
                seed=42,
                commit=COMMIT,
                top_k=25,
                allow_lexical=True,
            )

            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, metrics)
            self.assertEqual(set(metrics.keys()), EXPECTED_METRIC_KEYS)
            self.assertEqual(metrics["n"], 2)
            # Cả 2 câu đều có đủ 2 bảng đúng -> table_recall = 1.0, table_precision = 1.0
            self.assertAlmostEqual(metrics["table_recall"], 1.0)
            self.assertAlmostEqual(metrics["table_precision"], 1.0)
            # Câu 0 trúng 2/2 cột (1.0), Câu 1 trúng 1/2 cột (0.5) -> trung bình 0.75
            self.assertAlmostEqual(metrics["column_recall"], 0.75)
            self.assertAlmostEqual(metrics["column_precision"], 0.75)
            # Câu 0 liên thông, Câu 1 đứt nối -> 0.5
            self.assertAlmostEqual(metrics["join_connected_rate"], 0.5)
            self.assertAlmostEqual(metrics["mean_s_prime_cols"], 2.0)

    def test_mismatch_and_missing_checkpoint_raise_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "sample.jsonl"
            s_prime_path = Path(tmp) / "s_prime.jsonl"
            out_path = Path(tmp) / "metrics.json"

            data_path.write_text(
                json.dumps(
                    {
                        "db_id": "financial_mini",
                        "question": "Count clients",
                        "positive_columns": ["clients.client_id"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            s_prime_path.write_text(
                json.dumps(
                    {
                        "question_id": "wrong_stem:0",
                        "db_id": "financial_mini",
                        "tables": ["clients"],
                        "columns": ["clients.client_id"],
                        "join_edges": [],
                        "retriever_checkpoint": "lexical_ablation",
                        "commit": COMMIT,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            # Thiếu checkpoint khi allow_lexical=False
            with self.assertRaises(ValueError):
                evaluate_s_prime(
                    data_path=str(data_path),
                    s_prime_path=str(s_prime_path),
                    db_dir=str(MINI_DB_DIR),
                    out_path=str(out_path),
                    retriever_checkpoint=None,
                    commit=COMMIT,
                    allow_lexical=False,
                )

            # Lệch question_id
            with self.assertRaises(ValueError):
                evaluate_s_prime(
                    data_path=str(data_path),
                    s_prime_path=str(s_prime_path),
                    db_dir=str(MINI_DB_DIR),
                    out_path=str(out_path),
                    retriever_checkpoint=None,
                    commit=COMMIT,
                    allow_lexical=True,
                )

    @unittest.skipUnless(importlib.util.find_spec("sqlglot"), "sqlglot unavailable")
    def test_full_mini_bird_sql_ast_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            s_prime_path = Path(tmp) / "s_prime_mini.jsonl"
            out_path = Path(tmp) / "retrieval_metrics.json"

            export_s_prime(
                data_path=str(MINI_DATA),
                db_dir=str(MINI_DB_DIR),
                out_path=str(s_prime_path),
                retriever_checkpoint=None,
                commit=COMMIT,
                top_k=25,
                allow_lexical=True,
            )

            metrics = evaluate_s_prime(
                data_path=str(MINI_DATA),
                s_prime_path=str(s_prime_path),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out_path),
                retriever_checkpoint=None,
                split="mini",
                temperature=0.05,
                seed=42,
                commit=COMMIT,
                top_k=25,
                allow_lexical=True,
            )

            self.assertEqual(set(metrics.keys()), EXPECTED_METRIC_KEYS)
            self.assertEqual(metrics["n"], 24)
            for key in (
                "table_recall",
                "table_precision",
                "column_recall",
                "column_precision",
                "tpr_at_25",
                "join_connected_rate",
            ):
                self.assertGreaterEqual(metrics[key], 0.0)
                self.assertLessEqual(metrics[key], 1.0)
            self.assertGreater(metrics["mean_s_prime_cols"], 0.0)


if __name__ == "__main__":
    unittest.main()
