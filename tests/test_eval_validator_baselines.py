"""CPU unit tests for scripts/eval_validator_baselines.py (QA-T62-06, QA-T62-07, U6/U8)."""

import contextlib
import hashlib
import importlib.util
import io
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


NEEDS_RESOURCE = unittest.skipIf(importlib.util.find_spec("resource") is None, "src.evaluation needs resource (Unix)")


class TestV0F(unittest.TestCase):
    """V0 with execution fallback (T79): synthetic rows only."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        conn = sqlite3.connect(str(self.root / "db1.sqlite"))
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, v INTEGER);")
        conn.execute("INSERT INTO items VALUES (1, 42);")
        conn.commit()
        conn.close()

    @staticmethod
    def v0(i, exec_ok=True, ex=False, **extra):
        return dict({"question_id": f"cal_b:{i}", "db_id": "db1", "pred_sql": "SELECT v FROM items",
                     "exec_ok": exec_ok, "ex": ex, "n_calls": 1}, **extra)

    @staticmethod
    def v1(i, ex=False, sample_idx=0, present=True):
        return {"question_id": f"cal_b:{i}", "db_id": "db1", "sample_idx": sample_idx, "ex": ex, "present": present}

    def test_only_triggered_questions_take_v1(self):
        v0 = [self.v0(0, ex=True), self.v0(1), self.v0(2, exec_ok=False), self.v0(3, exec_ok=False),
              self.v0(4, exec_ok=False)]
        v1 = [self.v1(0), self.v1(1, ex=True), self.v1(2, ex=True, sample_idx=3), self.v1(3),
              self.v1(4, sample_idx=None)]  # 4: every V1 candidate failed
        rows, uncovered = evb.score_v0f(v1, v0, 5)
        self.assertEqual([r["triggered"] for r in rows], [False, False, True, True, True])
        self.assertEqual([r["v0f_ex"] for r in rows], [True, False, True, False, False])
        self.assertEqual(uncovered, [])
        self.assertEqual(rows[2], {"question_id": "cal_b:2", "db_id": "db1", "triggered": True, "v0_ex": False,
                                   "v1_ex": True, "v0f_ex": True, "v1_sample_idx": 3})
        s = evb.summarize_v0f(rows, uncovered)
        self.assertEqual((s["n"], s["v0f_correct"], s["n_triggered"], s["n_rescued"]), (5, 2, 3, 1))
        self.assertAlmostEqual(s["v0f_ex"], 0.4)
        self.assertAlmostEqual(s["rescued_per_triggered"], 1 / 3)
        self.assertAlmostEqual(s["rescued_per_n"], 0.2)
        self.assertAlmostEqual(s["generations_per_question_nominal"], 1 + 4 * 3 / 5)
        self.assertEqual(s["rescued_per_triggered_ci95_exact"], evb.clopper_pearson(1, 3))
        self.assertEqual(s["rescued_per_n_ci95_exact"], evb.clopper_pearson(1, 5))

    @NEEDS_RESOURCE
    def test_trigger_from_stored_v0_execution(self):
        from src.evaluation.metrics import execute_query_safely
        endless = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r"
        for sql, triggered in (("SELECT v FROM items", False), ("SELECT v FROM items WHERE 1 = 0", False),
                               ("SELECT nope FROM items", True), (endless, True), ("", True), ("  ", True)):
            with self.subTest(sql=sql):
                ok, _ = execute_query_safely(sql, str(self.root / "db1.sqlite"), 0.2)
                (row,), _ = evb.score_v0f([self.v1(0)], [self.v0(0, exec_ok=ok, pred_sql=sql)], 1)
                self.assertEqual(row["triggered"], triggered)

    def test_refused_inputs(self):
        v0, v1 = [self.v0(0), self.v0(1, exec_ok=False)], [self.v1(0), self.v1(1)]
        no_flag = self.v0(1)
        del no_flag["exec_ok"]
        for name, bad_v0, bad_v1, n, message in (
            ("audit", [v0[0], self.v0(1, exec_ok=False, ex=True)], v1, 2, "AUDIT STOP"),
            ("missing", v0[:1], v1, 2, "missing 1 question_ids"),
            ("duplicate", [v0[0], v0[0]], v1, 2, "duplicate question_id"),
            ("duplicate V1", v0, v1 + v1[:1], 2, "duplicate question_id"),
            ("extra", v0 + [self.v0(2)], v1, 2, "not found"),
            ("db_id", [v0[0], dict(v0[1], db_id="other")], v1, 2, "db_id mismatch"),
            ("no exec_ok", [v0[0], no_flag], v1, 2, "exec_ok must be"),
            ("exec_ok text", [v0[0], self.v0(1, exec_ok="false")], v1, 2, "exec_ok must be"),
            ("exec_ok int", [v0[0], self.v0(1, exec_ok=0)], v1, 2, "exec_ok must be"),
            ("n", v0, v1, 3, "exactly 3 questions, got 2"),
            ("triggered without V1", v0, [v1[0], self.v1(1, sample_idx=None, present=False)], 2, "no candidates"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                evb.score_v0f(bad_v1, bad_v0, n)
        self.assertEqual(evb.V0F_EXPECTED_N, {"cal_a": 300, "cal_b": 353, "bird_dev": 1534})

    def test_over_length_and_incomplete_v1(self):
        absent = [self.v1(0, sample_idx=None, present=False), self.v1(1, sample_idx=None, present=False)]
        rows, uncovered = evb.score_v0f(absent[:1], [self.v0(0, exec_ok=False, n_calls=0)], 1)
        self.assertEqual((rows[0]["v0f_ex"], rows[0]["v1_ex"], uncovered), (False, False, []))
        for n_calls in (None, 1, False, "0"):
            with self.subTest(n_calls=n_calls), self.assertRaisesRegex(ValueError, "no candidates"):
                evb.score_v0f(absent[:1], [self.v0(0, exec_ok=False, n_calls=n_calls)], 1)
        rows, uncovered = evb.score_v0f(absent, [self.v0(0, exec_ok=False, n_calls=0), self.v0(1, ex=True)], 2)
        self.assertEqual((rows[1]["v0f_ex"], rows[1]["v1_ex"], uncovered), (True, None, ["cal_b:1"]))

    def test_clopper_pearson_reference_values(self):
        # scipy 1.15.3: binomtest(k, n).proportion_ci(method="exact")
        for k, n, low, high in ((0, 10, 0.0, 0.3084971078187608), (10, 10, 0.6915028921812392, 1.0),
                                (5, 10, 0.18708602844739855, 0.8129139715526015),
                                (1, 3, 0.008403758659612687, 0.9057006759497539),
                                (7, 300, 0.009431502061794796, 0.04748256502975444),
                                (40, 1534, 0.01869267453768926, 0.03533961580104462)):
            with self.subTest(k=k, n=n):
                got = evb.clopper_pearson(k, n)
                self.assertAlmostEqual(got[0], low, places=9)
                self.assertAlmostEqual(got[1], high, places=9)
        self.assertIsNone(evb.clopper_pearson(0, 0))
        with self.assertRaises(ValueError):
            evb.clopper_pearson(2, 1)

    def test_count_executor_sensitive_sql(self):
        self.assertEqual(
            evb.count_executor_sensitive_sql([
                "SELECT ';' FROM items -- PRAGMA; x", "SELECT v FROM items;", "", "PRAGMA table_info(items)",
                "SELECT * FROM pragma_table_info('items')", "-- only", "/* open", ";", "; ;", "SELECT 1; SELECT 2",
                "BEGIN", "/* c */ begin;", "SAVEPOINT x", "WITH a AS (SELECT 1) SELECT * FROM a", "(SELECT 1)"]),
            {"pragma": 2, "comment_only": 2, "only_semicolons": 2, "multiple_statements": 1, "begin": 2,
             "other_non_query": 1, "n_sql": 15})

    def run_main(self, split, stem, n_split, v0, cand_ids, *extra, expected_n=None,
                 sqls=("SELECT 0",) + ("SELECT v FROM items",) * 3, edit=lambda rows: rows):
        paths = [self.root / f"{name}.jsonl" for name in (stem, "cands", "v0")]
        evb.write_jsonl_lf(paths[0], [{"db_id": "db1"}] * n_split)
        evb.write_jsonl_lf(paths[1], edit([
            {"question_id": q, "db_id": "db1", "split": split, "sample_idx": s, "sql": sql,
             "exec_match": sql == "SELECT v FROM items"} for q in cand_ids for s, sql in enumerate(sqls)]))
        evb.write_jsonl_lf(paths[2], v0)
        out = self.root / "out"
        argv = ["x", "--candidates", str(paths[1]), "--split", split, "--db-dir", str(self.root), "--out-dir",
                str(out), "--split-file", str(paths[0]), "--total-questions", str(n_split),
                "--v0-predictions", str(paths[2]), "--n-resamples", "100", *extra]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
             mock.patch.dict(evb.V0F_EXPECTED_N, {split: expected_n} if expected_n else {}):
            evb.main()
        return out, json.loads((out / f"{split}_summary.json").read_text(encoding="utf-8"))

    def test_cli_complete_v1(self):
        v0 = [self.v0(0), self.v0(1, exec_ok=False, pred_sql="BEGIN"), self.v0(2, ex=True),
              self.v0(3, exec_ok=False, pred_sql="", n_calls=0)]
        out, s = self.run_main("cal_b", "cal_b", 4, v0, [f"cal_b:{i}" for i in range(3)], "--v0f", expected_n=4)
        f = s["v0f"]
        self.assertEqual((f["v0f_correct"], f["n_triggered"], f["n_rescued"], f["v1_comparisons_skipped"]), (2, 2, 1, None))
        self.assertEqual((f["v0_predictions_sha256"], f["candidates_sha256"]),
                         tuple(evb.sha256_file(str(self.root / name)) for name in ("v0.jsonl", "cands.jsonl")))
        self.assertIn("non-negative by construction", f["v0f_vs_v0"])
        self.assertEqual(f["executor_sensitive_sql"]["v0_pred_sql"]["begin"], 1)
        self.assertEqual(f["executor_sensitive_sql"]["v1_candidates"]["n_sql"], 12)
        self.assertEqual(set(s["comparisons"]), {"v1_vs_v0_cal_b", "v1_vs_v0f_cal_b"})
        c = s["comparisons"]["v1_vs_v0f_cal_b"]
        self.assertEqual((c["n"], c["a_correct"], c["b_correct"]), (4, 3, 2))
        self.assertEqual([r["v0f_ex"] for r in evb.read_jsonl_lf(str(out / "v0f_cal_b.jsonl"))], [False, True, True, False])

    def test_cli_incomplete_v1_reports_no_v1_ex(self):
        v0 = [self.v0(0, ex=True), self.v0(1, exec_ok=False)]
        out, s = self.run_main("cal_b", "cal_b", 2, v0, ["cal_b:1"], "--v0f", expected_n=2)
        self.assertEqual((s["v0f"]["v0f_correct"], s["v0_correct"]), (2, 1))
        self.assertIn("no candidates for 1 of 2", s["v0f"]["v1_comparisons_skipped"])
        self.assertEqual(s["comparisons"], {})
        for key in ("v1_ex", "v1_correct", "first_candidate_ex", "first_candidate_correct", "v0_matched_v1_ex",
                    "v0_matched_v1_correct"):
            self.assertIsNone(s[key], key)
        self.assertFalse((out / "v1_cal_b_vs_v0.jsonl").exists())
        self.assertEqual([r["question_id"] for r in evb.read_jsonl_lf(str(out / "v1_cal_b_predictions.jsonl"))], ["cal_b:1"])

    def test_cli_zero_triggered_and_empty_candidates(self):
        _, s = self.run_main("cal_b", "cal_b", 2, [self.v0(0, ex=True), self.v0(1)], [], "--v0f", expected_n=2)
        f = s["v0f"]
        self.assertEqual((f["v0f_correct"], f["n_triggered"], f["generations_per_question_nominal"]), (1, 0, 1))
        self.assertIsNone(f["rescued_per_triggered"])
        self.assertIsNone(f["rescued_per_triggered_ci95_exact"])

    def test_cli_majority_wrong_minority_right(self):
        v0 = [self.v0(0, exec_ok=False), self.v0(1, ex=True)]
        out, s = self.run_main("cal_b", "cal_b", 2, v0, ["cal_b:0", "cal_b:1"], "--v0f", expected_n=2,
                               sqls=("SELECT v FROM items",) + ("SELECT 0",) * 3)
        self.assertEqual([(r["sample_idx"], r["ex"]) for r in evb.read_jsonl_lf(str(out / "v1_cal_b_predictions.jsonl"))],
                         [(1, False), (1, False)])
        self.assertEqual([(r["v1_ex"], r["v0f_ex"]) for r in evb.read_jsonl_lf(str(out / "v0f_cal_b.jsonl"))],
                         [(False, False), (False, True)])
        self.assertEqual((s["v1_correct"], s["first_candidate_correct"], s["v0f"]["n_rescued"]), (0, 2, 0))

    def test_cli_needs_all_four_samples(self):
        v0 = [self.v0(0, ex=True), self.v0(1, exec_ok=False)]
        for name, edit, message in (
            ("one sample each", lambda rows: [r for r in rows if r["sample_idx"] == 0], r"cal_b:0: .*got \[0\]"),
            ("triggered lacks one", lambda rows: rows[:6] + rows[7:], r"cal_b:1: .*got \[0, 1, 3\]"),
            ("extra", lambda rows: rows + [dict(rows[-1], sample_idx=4)], r"cal_b:1: .*got \[0, 1, 2, 3, 4\]"),
            ("shifted", lambda rows: [dict(r, sample_idx=r["sample_idx"] + 1) for r in rows], r"cal_b:0: .*got \[1, 2, 3, 4\]"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                self.run_main("cal_b", "cal_b", 2, v0, ["cal_b:0", "cal_b:1"], "--v0f", expected_n=2, edit=edit)
        self.assertEqual(list((self.root / "out").iterdir()), [])

    def test_cli_timeout_is_30(self):
        for value in ("29", "60"):
            with self.subTest(value=value), self.assertRaisesRegex(SystemExit, "--timeout-s 30"):
                self.run_main("cal_b", "cal_b", 1, [self.v0(0)], ["cal_b:0"], "--v0f", "--timeout-s", value, expected_n=1)

    def test_cli_refusals_write_no_scores(self):
        with self.assertRaisesRegex(ValueError, "exactly 353 questions, got 1"):
            self.run_main("cal_b", "cal_b", 1, [self.v0(0)], ["cal_b:0"], "--v0f")
        self.assertEqual(list((self.root / "out").iterdir()), [])
        for argv in (["--v0-predictions", "v0"], ["--split-file", "s"]):
            with mock.patch.object(sys, "argv", ["x", "--split", "cal_b", "--candidates", "c", "--db-dir", "d",
                                                 "--out-dir", str(self.root / "out"), "--v0f", *argv]):
                with self.assertRaisesRegex(SystemExit, "--v0f requires"):
                    evb.main()

    @NEEDS_RESOURCE
    def test_cli_cal_a_uses_the_fixed_300(self):
        from src.evaluation.generator_only import cal_a_300_indices
        ids = [f"retrieval_dev:{i}" for i in cal_a_300_indices()]
        v0 = [dict(self.v0(0), question_id=q, exec_ok=k > 1) for k, q in enumerate(ids)]
        out, s = self.run_main("cal_a", "retrieval_dev", 662, v0, ids, "--v0f")
        self.assertEqual((s["v0f"]["n"], s["v0f"]["n_triggered"], s["v0f"]["n_rescued"]), (300, 2, 2))
        self.assertIn("v1_vs_v0f_cal_a300", s["comparisons"])
        self.assertEqual(len(evb.read_jsonl_lf(str(out / "v0f_cal_a300.jsonl"))), 300)
        other = next(f"retrieval_dev:{i}" for i in range(662) if f"retrieval_dev:{i}" not in ids)
        with self.assertRaisesRegex(ValueError, "not found"):
            self.run_main("cal_a", "retrieval_dev", 662, [dict(v0[0], question_id=other)] + v0[1:], ids, "--v0f")


if __name__ == "__main__":
    unittest.main()
