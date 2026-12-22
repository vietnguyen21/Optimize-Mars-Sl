"""CPU unit tests for scripts/eval_validator_baselines.py (QA-T62-06, QA-T62-07, U6/U8)."""

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from scripts import eval_validator_baselines as evb

REPO_ROOT = str(Path(__file__).resolve().parents[1])


class TestEvalValidatorBaselines(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_dir = self.tmp.name
        conn = sqlite3.connect(str(Path(self.db_dir) / "db1.sqlite"))
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, v INTEGER);")
        conn.execute("INSERT INTO items VALUES (1, 42);")
        conn.commit()
        conn.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_help_without_pythonpath(self):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [sys.executable, "scripts/eval_validator_baselines.py", "--help"],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--candidates", proc.stdout)
        self.assertIn("--system1-logits", proc.stdout)

    def test_qa_t62_06_rejects_duplicate_question_sample_idx(self):
        rows = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 1, "sql": "SELECT v FROM items", "exec_match": True},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 1, "sql": "SELECT v FROM items", "exec_match": True},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate candidate key"):
            evb.validate_and_group_candidates(rows, expected_split="cal_a")

    def test_distinct_sample_idx_with_same_sql_are_counted_as_votes(self):
        rows = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 0, "sql": "SELECT 0 FROM items", "exec_match": False},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 1, "sql": "SELECT -1 FROM items", "exec_match": False},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 2, "sql": "SELECT v FROM items", "exec_match": True},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 3, "sql": "SELECT v FROM items", "exec_match": True},
        ]
        grouped = evb.validate_and_group_candidates(rows, expected_split="cal_a")
        order, n_total, n_present = evb.resolve_question_order(grouped, total_questions=1)
        self.assertEqual((n_total, n_present), (1, 1))
        v1_rows, first_rows = evb.evaluate_v1_and_first_candidate(grouped, order, self.db_dir, total_questions=1)
        self.assertEqual(v1_rows[0]["sample_idx"], 2)
        self.assertEqual(v1_rows[0]["winning_votes"], 2)
        self.assertTrue(v1_rows[0]["ex"])
        self.assertEqual(first_rows[0]["sample_idx"], 0)
        self.assertFalse(first_rows[0]["ex"])

    def test_reuses_majority_vote_v1_function(self):
        rows = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 0, "sql": "SELECT v FROM items", "exec_match": True},
        ]
        grouped = evb.validate_and_group_candidates(rows, expected_split="cal_a")
        order, _, _ = evb.resolve_question_order(grouped, total_questions=1)
        with mock.patch.object(evb, "majority_vote_v1", wraps=evb.majority_vote_v1) as spy:
            evb.evaluate_v1_and_first_candidate(grouped, order, self.db_dir, total_questions=1)
            self.assertEqual(spy.call_count, 1)

    def test_qa_t62_07_keeps_n_and_reports_n_present_missing_wrong(self):
        split_file = Path(self.db_dir) / "retrieval_dev.jsonl"
        split_file.write_text(
            json.dumps({"db_id": "db1"}) + "\n" + json.dumps({"db_id": "db1"}) + "\n" + json.dumps({"db_id": "db1"}) + "\n",
            encoding="utf-8",
        )
        rows = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 0, "sql": "SELECT v FROM items", "exec_match": True},
        ]
        grouped = evb.validate_and_group_candidates(rows, expected_split="cal_a")
        split_map = evb.load_split_map(str(split_file), "cal_a")
        order, n_total, n_present = evb.resolve_question_order(grouped, total_questions=3, split_map=split_map)
        self.assertEqual((n_total, n_present), (3, 1))
        v1_rows, first_rows = evb.evaluate_v1_and_first_candidate(grouped, order, self.db_dir, total_questions=3)
        self.assertEqual(len(v1_rows), 3)
        self.assertEqual(sum(r["ex"] for r in v1_rows), 1)
        self.assertFalse(v1_rows[1]["present"])
        self.assertIsNone(v1_rows[1]["sample_idx"])
        self.assertFalse(v1_rows[1]["ex"])
        self.assertEqual(sum(r["ex"] for r in first_rows), 1)

        with self.assertRaises(ValueError):
            evb.resolve_question_order(
                evb.validate_and_group_candidates(
                    [
                        {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
                         "sample_idx": 0, "sql": "SELECT 1", "exec_match": True},
                        {"question_id": "retrieval_dev:1", "db_id": "db1", "split": "cal_a",
                         "sample_idx": 0, "sql": "SELECT 1", "exec_match": True},
                    ],
                    expected_split="cal_a",
                ),
                total_questions=1,
            )

    def test_v0_join_checks_db_id_and_rejects_mismatch(self):
        v1_rows = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "sample_idx": 0, "ex": True},
            {"question_id": "retrieval_dev:1", "db_id": "db1", "sample_idx": 1, "ex": False},
        ]
        matched = evb.match_v0_predictions(v1_rows, [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "ex": False},
            {"question_id": "retrieval_dev:1", "db_id": "db1", "ex": True},
        ])
        self.assertEqual(len(matched), 2)
        with self.assertRaisesRegex(ValueError, "db_id mismatch"):
            evb.match_v0_predictions(v1_rows, [{"question_id": "retrieval_dev:0", "db_id": "other", "ex": True}])
        with self.assertRaisesRegex(ValueError, "not found"):
            evb.match_v0_predictions(v1_rows, [{"question_id": "retrieval_dev:99", "db_id": "db1", "ex": True}])

    def test_system1_cal_a_tie_break_and_cal_b_cli_refused(self):
        cands = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 0, "sql": "SELECT 0 FROM items", "exec_match": False},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a",
             "sample_idx": 2, "sql": "SELECT v FROM items", "exec_match": True},
        ]
        grouped = evb.validate_and_group_candidates(cands, expected_split="cal_a")
        order, _, _ = evb.resolve_question_order(grouped, total_questions=1)
        s1_tie = evb.evaluate_system1_from_logits(
            grouped, order,
            [
                {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 2, "label": 1, "raw_logit": 1.0},
                {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "label": 0, "raw_logit": 1.0},
            ],
            total_questions=1,
        )
        self.assertEqual(s1_tie[0]["sample_idx"], 0)
        self.assertFalse(s1_tie[0]["ex"])

        with self.assertRaisesRegex(ValueError, "cal_a"):
            evb.evaluate_system1_from_logits(
                grouped, order,
                [{"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_b", "sample_idx": 0, "raw_logit": 1.0}],
                total_questions=1,
            )

        cands_b_path = Path(self.db_dir) / "cands_b.jsonl"
        cands_b_path.write_text(json.dumps({
            "question_id": "cal_b:0", "db_id": "db1", "split": "cal_b",
            "sample_idx": 0, "sql": "SELECT v FROM items", "exec_match": True,
        }) + "\n", encoding="utf-8")
        logits_path = Path(self.db_dir) / "logits.jsonl"
        logits_path.write_text("{}\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "scripts/eval_validator_baselines.py",
             "--candidates", str(cands_b_path), "--split", "cal_b",
             "--db-dir", self.db_dir, "--out-dir", str(Path(self.db_dir) / "out"),
             "--system1-logits", str(logits_path)],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cal-B", proc.stderr)

    def test_cal_a_cal_b_outputs_unchanged(self):
        """sha256 of the per-question files written at d2c46ee, before bird_dev was added (T78)."""
        for split, stem, n, sha in (
            ("cal_a", "retrieval_dev", 662, "12fa7bd319516af1dd7623b5befb5a1ddd130c05dab0aab846234585b34f0e0c"),
            ("cal_b", "cal_b", 353, "223304a81400245b2412c2ad2c90a1b11cac1e5cdc97859acfc3fc6908b2464b"),
        ):
            with self.subTest(split=split):
                root = Path(self.db_dir) / split
                split_file, cands, v0 = (root / f"{name}.jsonl" for name in (stem, "cands", "v0"))
                evb.write_jsonl_lf(split_file, [{"db_id": "db1"}] * n)
                evb.write_jsonl_lf(cands, [
                    {"question_id": f"{stem}:{q}", "db_id": "db1", "split": split, "sample_idx": s,
                     "sql": sql, "exec_match": sql == "SELECT v FROM items"}
                    for q in range(3) for s, sql in enumerate(("SELECT 0", "SELECT v FROM items", "SELECT v FROM items"))])
                evb.write_jsonl_lf(v0, [{"question_id": f"{stem}:{q}", "db_id": "db1", "ex": q == 0} for q in range(2)])
                argv = ["x", "--candidates", str(cands), "--split", split, "--db-dir", self.db_dir, "--out-dir",
                        str(root / "out"), "--split-file", str(split_file), "--v0-predictions", str(v0)]
                with mock.patch.object(sys, "argv", argv):
                    evb.main()
                names = (f"v1_{split}_predictions", f"first_candidate_{split}_predictions", f"v1_{split}_vs_v0")
                blob = b"".join((root / "out" / f"{name}.jsonl").read_bytes() for name in names)
                self.assertEqual(hashlib.sha256(blob).hexdigest(), sha)
                summary = json.loads((root / "out" / f"{split}_summary.json").read_text(encoding="utf-8"))
                self.assertEqual((summary["n"], summary["v1_correct"], summary["first_candidate_correct"]), (n, 3, 0))

    def test_mcnemar_and_bootstrap_exact(self):
        a = [1, 1, 1, 0, 1, 0]
        b = [0, 0, 1, 0, 0, 0]
        b_cnt, c_cnt, p_val = evb.mcnemar_exact_two_sided(a, b)
        self.assertEqual((b_cnt, c_cnt), (3, 0))
        self.assertAlmostEqual(p_val, 0.25, places=12)

        stats = evb.paired_bootstrap_delta_ex(a, b, n_resamples=10000, seed=42)
        self.assertAlmostEqual(stats["delta_ex"], 0.5, places=12)
        self.assertAlmostEqual(stats["mcnemar_p_two_sided_unadjusted"], 0.25, places=12)
        self.assertFalse(stats["p_adjusted"])
        self.assertLessEqual(stats["ci95_low"], stats["delta_ex"])
        self.assertLessEqual(stats["delta_ex"], stats["ci95_high"])

        rng = np.random.default_rng(42)
        diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
        ref = diffs[rng.integers(0, len(diffs), size=(10000, len(diffs)))].mean(axis=1)
        lo, hi = np.percentile(ref, [2.5, 97.5])
        self.assertAlmostEqual(stats["ci95_low"], float(lo), places=12)
        self.assertAlmostEqual(stats["ci95_high"], float(hi), places=12)

    def test_read_jsonl_lf_rejects_middle_blank_and_keeps_u2028(self):
        p = Path(self.db_dir) / "u.jsonl"
        p.write_bytes('{"q":"a\u2028b"}\n'.encode("utf-8"))
        rows = evb.read_jsonl_lf(str(p))
        self.assertEqual(len(rows), 1)
        self.assertIn("\u2028", rows[0]["q"])
        p.write_bytes(b'{"a":1}\n\n{"a":2}\n')
        with self.assertRaisesRegex(ValueError, "Blank middle line"):
            evb.read_jsonl_lf(str(p))


if __name__ == "__main__":
    unittest.main()
