import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import src.grounding.embedding_retriever as er_mod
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


class _FakeSentenceTransformer:
    """Model giả lập offline dùng để kiểm tra nhánh dense không cần mạng hay GPU."""

    def __init__(self, model_path, device="cpu"):
        self.model_path = model_path
        self.device = device
        self.encode_calls = []

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
        self.encode_calls.append(list(texts))
        vecs = []
        for text in texts:
            t_low = text.lower()
            # Tạo vector 3 chiều ưu tiên chữ 'region', 'district', 'client'
            v = [
                1.0 if "client" in t_low else 0.1,
                1.0 if "district" in t_low else 0.1,
                1.0 if "region" in t_low else 0.1,
            ]
            norm = sum(x * x for x in v) ** 0.5
            vecs.append([x / norm for x in v])
        if importlib.util.find_spec("numpy") is not None:
            import numpy as np

            return np.asarray(vecs, dtype=float)
        return vecs


class _TinyNumpyStub:
    """Hỗ trợ chạy nhánh _retrieve_dense ngay cả trên môi trường bare Python chưa cài numpy."""

    @staticmethod
    def dot(matrix, vec):
        return [sum(a * b for a, b in zip(row, vec)) for row in matrix]

    @staticmethod
    def argsort(scores):
        return sorted(range(len(scores)), key=lambda i: scores[i])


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
                    commit="7e63ee00d0c8702f64acf979bdca9c0ff33795a5",
                    allow_lexical=False,
                )

    def test_row_count_schema_no_gold_sql_and_question_id_format(self):
        input_lines = MINI_DATA.read_bytes().decode("utf-8").split("\n")
        if input_lines and input_lines[-1] == "":
            input_lines.pop()

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "s_prime_mini.jsonl"
            summary = export_s_prime(
                data_path=str(MINI_DATA),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out_path),
                retriever_checkpoint=None,
                commit="7e63ee00d0c8702f64acf979bdca9c0ff33795a5",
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
                self.assertEqual(row["commit"], "7e63ee00d0c8702f64acf979bdca9c0ff33795a5")

    def test_first_question_spot_check_and_bridge_table_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "s_prime_top3.jsonl"
            export_s_prime(
                data_path=str(MINI_DATA),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out_path),
                retriever_checkpoint=None,
                commit="7e63ee00d0c8702f64acf979bdca9c0ff33795a5",
                top_k=3,
                limit=5,
                allow_lexical=True,
            )

            with out_path.open("r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]

            self.assertEqual(len(rows), 5)

            first = rows[0]
            self.assertEqual(first["tables"], ["clients", "districts"])
            self.assertIn(
                ["clients.district_id", "districts.district_id"],
                first["join_edges"],
            )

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
                commit="7e63ee00d0c8702f64acf979bdca9c0ff33795a5",
                top_k=5,
                allow_lexical=True,
            )
            res2 = export_s_prime(
                data_path=str(MINI_DATA),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out2),
                retriever_checkpoint=None,
                commit="7e63ee00d0c8702f64acf979bdca9c0ff33795a5",
                top_k=5,
                allow_lexical=True,
            )

            self.assertEqual(res1["sha256"], res2["sha256"])
            self.assertEqual(out1.read_bytes(), out2.read_bytes())

    def test_lf_line_splitting_does_not_split_embedded_cr(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "cr_sample.jsonl"
            out_path = Path(tmp) / "out.jsonl"
            # JSON hợp lệ chứa byte \r trần bên trong chuỗi (hoặc khoảng trắng JSON), không phải \n
            payload = (
                b'{"db_id": "financial_mini", "question": "How many clients?", '
                b'\r "evidence": "Bohemia region"}\n'
                b'{"db_id": "financial_mini", "question": "Average amount?", "evidence": ""}\n'
            )
            in_path.write_bytes(payload)

            res = export_s_prime(
                data_path=str(in_path),
                db_dir=str(MINI_DB_DIR),
                out_path=str(out_path),
                retriever_checkpoint=None,
                commit="7e63ee00d0c8702f64acf979bdca9c0ff33795a5",
                top_k=3,
                allow_lexical=True,
            )
            self.assertEqual(res["n"], 2)

    def test_dense_branch_loads_checkpoint_and_encodes_cards(self):
        created_models = []

        def make_fake_st(model_path, device="cpu"):
            inst = _FakeSentenceTransformer(model_path, device=device)
            created_models.append(inst)
            return inst

        fake_st_module = types.ModuleType("sentence_transformers")
        fake_st_module.SentenceTransformer = make_fake_st

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "fake_ckpt"
            ckpt_dir.mkdir()
            out_path = Path(tmp) / "dense_out.jsonl"

            patches = [patch.dict(sys.modules, {"sentence_transformers": fake_st_module})]
            if not er_mod.HAS_NUMPY:
                patches.append(patch.object(er_mod, "HAS_NUMPY", True))
                patches.append(patch.object(er_mod, "np", _TinyNumpyStub, create=True))

            with patches[0]:
                if len(patches) > 1:
                    with patches[1], patches[2]:
                        res = export_s_prime(
                            data_path=str(MINI_DATA),
                            db_dir=str(MINI_DB_DIR),
                            out_path=str(out_path),
                            retriever_checkpoint=str(ckpt_dir),
                            commit="7e63ee00d0c8702f64acf979bdca9c0ff33795a5",
                            top_k=3,
                            limit=2,
                            allow_lexical=False,
                        )
                else:
                    res = export_s_prime(
                        data_path=str(MINI_DATA),
                        db_dir=str(MINI_DB_DIR),
                        out_path=str(out_path),
                        retriever_checkpoint=str(ckpt_dir),
                        commit="7e63ee00d0c8702f64acf979bdca9c0ff33795a5",
                        top_k=3,
                        limit=2,
                        allow_lexical=False,
                    )

            self.assertEqual(res["n"], 2)
            self.assertEqual(len(created_models), 1)
            # 1 lần encode thẻ cột của financial_mini + 2 lần encode cho 2 câu hỏi
            self.assertEqual(len(created_models[0].encode_calls), 3)

            rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0]["retriever_checkpoint"], str(ckpt_dir))
            self.assertEqual(set(rows[0].keys()), EXPECTED_KEYS)


if __name__ == "__main__":
    unittest.main()
