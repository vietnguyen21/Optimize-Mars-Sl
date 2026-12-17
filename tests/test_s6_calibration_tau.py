"""CPU unit tests for S6.4 (QUC §8): CLI --help, duplicate-SQL V1 voting on candidates_*.jsonl, V0 greedy predictions.jsonl, NaN/missing-label validation, and cal-B invariance."""

import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from src.validation.calibration_tau import (
    compute_k1_greedy_ex_from_predictions,
    compute_risk_coverage_curve,
    compute_v1_majority_ex,
    evaluate_cal_b_with_frozen_tau,
    run_s6_calibration_and_tau,
    select_tau_from_cal_a,
)

REPO_ROOT = str(Path(__file__).resolve().parents[1])


class TestS6CalibrationAndTau(unittest.TestCase):
    def setUp(self):
        self.tmp_db_dir = tempfile.TemporaryDirectory()
        self.db_dir = self.tmp_db_dir.name
        for db_name, val in (("db1", 42), ("db2", 99), ("db", 7)):
            conn = sqlite3.connect(str(Path(self.db_dir) / f"{db_name}.sqlite"))
            conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, v INTEGER);")
            conn.execute("INSERT INTO items (id, v) VALUES (1, ?);", (val,))
            conn.commit()
            conn.close()

    def tearDown(self):
        self.tmp_db_dir.cleanup()

    def _make_cal_a_feasible(self):
        # Deduplicated decision_cal_a rows
        decision_rows = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT v FROM items", "label": 1},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "retrieval_dev:1", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT v FROM items", "label": 1},
            {"question_id": "retrieval_dev:1", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "retrieval_dev:2", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "retrieval_dev:2", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT -1 FROM items", "label": 0},
            {"question_id": "retrieval_dev:3", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "retrieval_dev:3", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT -1 FROM items", "label": 0},
        ]
        # Full K=4 candidates_cal_a rows (including duplicate SQLs)
        candidate_rows = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT v FROM items", "exec_ok": True, "exec_match": True},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 2, "sql": "SELECT v FROM items", "exec_ok": True, "exec_match": True},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 3, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},

            {"question_id": "retrieval_dev:1", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT v FROM items", "exec_ok": True, "exec_match": True},
            {"question_id": "retrieval_dev:1", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:1", "db_id": "db1", "split": "cal_a", "sample_idx": 2, "sql": "SELECT v FROM items", "exec_ok": True, "exec_match": True},
            {"question_id": "retrieval_dev:1", "db_id": "db1", "split": "cal_a", "sample_idx": 3, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},

            {"question_id": "retrieval_dev:2", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:2", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT -1 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:2", "db_id": "db1", "split": "cal_a", "sample_idx": 2, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:2", "db_id": "db1", "split": "cal_a", "sample_idx": 3, "sql": "SELECT -1 FROM items", "exec_ok": True, "exec_match": False},

            {"question_id": "retrieval_dev:3", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:3", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT -1 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:3", "db_id": "db1", "split": "cal_a", "sample_idx": 2, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:3", "db_id": "db1", "split": "cal_a", "sample_idx": 3, "sql": "SELECT -1 FROM items", "exec_ok": True, "exec_match": False},
        ]
        logits = [3.0, -3.0, 1.5, -2.5, -0.5, -3.0, -2.0, -3.5]
        return decision_rows, logits, candidate_rows

    def test_cli_help_runs_via_subprocess(self):
        """QA-T62-01: scripts/calibrate_system1_tau.py resolves src via parents[1] and prints --help cleanly."""
        clean_env = dict(os.environ)
        clean_env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [sys.executable, "scripts/calibrate_system1_tau.py", "--help"],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--cal_a_candidates", proc.stdout)
        self.assertIn("--cal_b_candidates", proc.stdout)
        self.assertIn("--cal_b_greedy_predictions", proc.stdout)

    def test_v1_votes_on_full_candidates_with_duplicates_not_deduped_decision(self):
        """QA-T62-02: V1 majority vote counts duplicate SQL votes from candidates_*.jsonl rather than deduplicated decision_*.jsonl."""
        # Question has 4 candidates:
        #   sample_idx=0: wrong SQL (1 vote)
        #   sample_idx=1: distinct wrong SQL (1 vote)
        #   sample_idx=2 & 3: duplicate right SQL (2 votes -> wins majority vote!)
        # If deduplicated to 3 rows in decision_*.jsonl, all 3 tie at 1 vote and sample_idx=0 (wrong) would win.
        candidates = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT -1 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 2, "sql": "SELECT v FROM items", "exec_ok": True, "exec_match": True},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 3, "sql": "SELECT v FROM items", "exec_ok": True, "exec_match": True},
        ]
        deduped_decision = [
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 0, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 1, "sql": "SELECT -1 FROM items", "label": 0},
            {"question_id": "retrieval_dev:0", "db_id": "db1", "split": "cal_a", "sample_idx": 2, "sql": "SELECT v FROM items", "label": 1},
        ]
        self.assertAlmostEqual(compute_v1_majority_ex(candidates, db_dir=self.db_dir), 1.0, places=6)
        self.assertAlmostEqual(compute_v1_majority_ex(deduped_decision, db_dir=self.db_dir), 0.0, places=6)

        res = select_tau_from_cal_a(deduped_decision, [-2.0, -2.5, 3.0], cal_a_candidates=candidates, db_dir=self.db_dir)
        self.assertAlmostEqual(res["v1_ex_cal_a"], 1.0, places=6)
        self.assertAlmostEqual(res["tau_info"]["target_risk"], 0.0, places=6)

    def test_k1_greedy_ex_reads_from_greedy_predictions_and_rejects_missing(self):
        """QA-T62-03: k1_greedy_ex comes from greedy predictions.jsonl (question_id, ex), not temp=0.7 sample_idx=0."""
        greedy_preds = [
            {"question_id": "cal_b:0", "ex": False},
            {"question_id": "cal_b:1", "ex": True},
            {"question_id": "cal_b:2", "ex": True},
        ]
        self.assertAlmostEqual(
            compute_k1_greedy_ex_from_predictions(greedy_preds, total_questions=3, required_question_ids=["cal_b:0", "cal_b:1"]),
            2.0 / 3.0,
            places=6,
        )

        with self.assertRaises(ValueError):
            compute_k1_greedy_ex_from_predictions([])
        with self.assertRaises(ValueError):
            compute_k1_greedy_ex_from_predictions([{"question_id": "cal_b:0"}])  # missing 'ex'
        with self.assertRaises(ValueError):
            compute_k1_greedy_ex_from_predictions([{"ex": True}])  # missing 'question_id'
        with self.assertRaises(ValueError):
            compute_k1_greedy_ex_from_predictions(
                [{"question_id": "cal_b:0", "ex": True}],
                required_question_ids=["cal_b:0", "cal_b:1"],
            )

    def test_nan_logits_and_missing_label_exec_match_raise_value_error(self):
        """QA-T62-04: NaN/Inf logits and records missing both label and exec_match raise ValueError."""
        decision_rows, logits, cand_rows = self._make_cal_a_feasible()

        nan_logits = list(logits)
        nan_logits[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            select_tau_from_cal_a(decision_rows, nan_logits, cal_a_candidates=cand_rows, db_dir=self.db_dir)

        inf_logits = list(logits)
        inf_logits[1] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            select_tau_from_cal_a(decision_rows, inf_logits, cal_a_candidates=cand_rows, db_dir=self.db_dir)

        with self.assertRaisesRegex(ValueError, "finite"):
            compute_risk_coverage_curve(decision_rows, nan_logits)

        no_label_decision = [dict(decision_rows[0])]
        no_label_decision[0].pop("label", None)
        no_label_decision[0].pop("exec_match", None)
        with self.assertRaisesRegex(ValueError, "label.*exec_match"):
            select_tau_from_cal_a(no_label_decision, [1.0], cal_a_candidates=cand_rows[:4], db_dir=self.db_dir)

        no_label_cand = [dict(cand_rows[0])]
        no_label_cand[0].pop("label", None)
        no_label_cand[0].pop("exec_match", None)
        with self.assertRaisesRegex(ValueError, "label.*exec_match"):
            compute_v1_majority_ex(no_label_cand, db_dir=self.db_dir)

    def test_requires_db_dir_and_forbids_string_fallback(self):
        """QA-T59-04: missing/invalid db_dir raises ValueError instead of string-based SQL fallback."""
        decision_rows, logits, cand_rows = self._make_cal_a_feasible()
        with self.assertRaises(ValueError):
            compute_v1_majority_ex(cand_rows, db_dir="")
        with self.assertRaises(ValueError):
            compute_v1_majority_ex(cand_rows, db_dir=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_v1_majority_ex(cand_rows, db_dir=str(Path(self.db_dir) / "missing_dir"))
        with self.assertRaises(ValueError):
            select_tau_from_cal_a(decision_rows, logits, cal_a_candidates=cand_rows, db_dir="")

    def test_rejects_wrong_split_in_cal_a_and_cal_b(self):
        """QA-T59-05: select_tau_from_cal_a rejects split!='cal_a'; evaluate_cal_b_with_frozen_tau rejects split!='cal_b'."""
        decision_rows, logits, cand_rows = self._make_cal_a_feasible()
        greedy_preds = [{"question_id": "retrieval_dev:0", "ex": True}]

        bad_test_row = [dict(decision_rows[0], split="test"), decision_rows[1]]
        with self.assertRaisesRegex(ValueError, "split='cal_a'"):
            select_tau_from_cal_a(bad_test_row, logits[:2], cal_a_candidates=cand_rows[:4], db_dir=self.db_dir)

        bad_cand_row = [dict(cand_rows[0], split="test")] + cand_rows[1:4]
        with self.assertRaisesRegex(ValueError, "split='cal_a'"):
            select_tau_from_cal_a(decision_rows[:2], logits[:2], cal_a_candidates=bad_cand_row, db_dir=self.db_dir)

        with self.assertRaisesRegex(ValueError, "split='cal_b'"):
            evaluate_cal_b_with_frozen_tau(
                bad_test_row, logits[:2], cal_b_candidates=cand_rows[:4],
                cal_b_greedy_predictions=greedy_preds, temperature=1.0, tau=0.5, db_dir=self.db_dir
            )

    def test_selects_smallest_feasible_tau_and_writes_all_outputs(self):
        cal_a_records, cal_a_logits, cal_a_cands = self._make_cal_a_feasible()
        cal_b_records = [
            {"question_id": "cal_b:0", "db_id": "db2", "split": "cal_b", "sample_idx": 0, "sql": "SELECT v FROM items", "label": 1},
            {"question_id": "cal_b:0", "db_id": "db2", "split": "cal_b", "sample_idx": 1, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "cal_b:1", "db_id": "db2", "split": "cal_b", "sample_idx": 0, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "cal_b:1", "db_id": "db2", "split": "cal_b", "sample_idx": 1, "sql": "SELECT v FROM items", "label": 1},
        ]
        cal_b_cands = [
            {"question_id": "cal_b:0", "db_id": "db2", "split": "cal_b", "sample_idx": 0, "sql": "SELECT v FROM items", "exec_ok": True, "exec_match": True},
            {"question_id": "cal_b:0", "db_id": "db2", "split": "cal_b", "sample_idx": 1, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "cal_b:1", "db_id": "db2", "split": "cal_b", "sample_idx": 0, "sql": "SELECT 0 FROM items", "exec_ok": True, "exec_match": False},
            {"question_id": "cal_b:1", "db_id": "db2", "split": "cal_b", "sample_idx": 1, "sql": "SELECT v FROM items", "exec_ok": True, "exec_match": True},
        ]
        # Note: sample_idx=0 in cal_b_cands has EX=1/3, whereas separate greedy predictions.jsonl has EX=2/3!
        cal_b_greedy = [
            {"question_id": "cal_b:0", "ex": True},
            {"question_id": "cal_b:1", "ex": True},
            {"question_id": "cal_b:2", "ex": False},
        ]
        cal_b_logits = [2.5, -2.0, -2.0, 2.0]

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_s6_calibration_and_tau(
                cal_a_records=cal_a_records,
                cal_a_logits=cal_a_logits,
                cal_a_candidates=cal_a_cands,
                cal_b_records=cal_b_records,
                cal_b_logits=cal_b_logits,
                cal_b_candidates=cal_b_cands,
                cal_b_greedy_predictions=cal_b_greedy,
                output_dir=tmp,
                db_dir=self.db_dir,
                total_cal_a_questions=4,
                total_cal_b_questions=3,
            )

            out = Path(tmp)
            for fn in ("calibration.json", "risk_coverage_cal_a.csv", "risk_coverage_cal_b.csv", "tau.json", "tau.json.sha256", "validator_baselines.json"):
                self.assertTrue((out / fn).exists(), f"Missing {fn}")

            cal_json = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
            self.assertEqual(set(cal_json.keys()), {"temperature", "ece_before", "ece_after", "n_cal_a", "n_bins"})
            self.assertEqual(cal_json["n_cal_a"], 4)
            self.assertEqual(cal_json["n_bins"], 10)

            tau_bytes = (out / "tau.json").read_bytes()
            self.assertEqual(hashlib.sha256(tau_bytes).hexdigest(), summary["tau_json_sha256"])
            tau_json = json.loads(tau_bytes.decode("utf-8"))
            self.assertEqual(tau_json["note"], "feasible")
            self.assertAlmostEqual(tau_json["target_risk"], 0.40, places=6)
            self.assertGreaterEqual(tau_json["tau"], 0.01)
            self.assertLessEqual(tau_json["tau"], 0.99)

            with (out / "risk_coverage_cal_a.csv").open(encoding="utf-8") as f:
                rows_a = list(csv.DictReader(f))
            self.assertEqual(len(rows_a), 99)
            self.assertEqual(list(rows_a[0].keys()), ["tau", "coverage", "risk"])

            vb = json.loads((out / "validator_baselines.json").read_text(encoding="utf-8"))
            self.assertEqual(set(vb.keys()), {"k1_greedy_ex", "majority_vote_ex", "system1_ex", "n", "split"})
            self.assertEqual(vb["n"], 3)
            self.assertEqual(vb["split"], "cal_b")
            self.assertAlmostEqual(vb["k1_greedy_ex"], 2.0 / 3.0, places=6)

    def test_no_feasible_tau_defaults_to_05_with_message(self):
        decision_rows = [
            {"question_id": f"retrieval_dev:{q}", "db_id": "db", "split": "cal_a", "sample_idx": s,
             "sql": "SELECT v FROM items" if s > 0 else "SELECT 0 FROM items", "label": 1 if s > 0 else 0}
            for q in range(4) for s in range(3)
        ]
        logits = [3.0 if s == 0 else -1.0 for _ in range(4) for s in range(3)]
        res = select_tau_from_cal_a(decision_rows, logits, cal_a_candidates=decision_rows, db_dir=self.db_dir, total_cal_a_questions=4)
        self.assertEqual(res["tau_info"]["tau"], 0.5)
        self.assertEqual(res["tau_info"]["note"], "no feasible tau")

    def test_tie_breaking_uses_smallest_sample_idx(self):
        records = [
            {"question_id": "retrieval_dev:0", "db_id": "db", "split": "cal_a", "sample_idx": 2, "sql": "SELECT v FROM items", "label": 1},
            {"question_id": "retrieval_dev:0", "db_id": "db", "split": "cal_a", "sample_idx": 0, "sql": "SELECT 0 FROM items", "label": 0},
        ]
        curve = compute_risk_coverage_curve(records, [0.80, 0.80], total_questions=1, taus=[0.75])
        self.assertAlmostEqual(curve[0]["coverage"], 1.0, places=6)
        self.assertAlmostEqual(curve[0]["risk"], 1.0, places=6)

        records_flipped = [
            {"question_id": "retrieval_dev:0", "db_id": "db", "split": "cal_a", "sample_idx": 2, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "retrieval_dev:0", "db_id": "db", "split": "cal_a", "sample_idx": 0, "sql": "SELECT v FROM items", "label": 1},
        ]
        curve_flipped = compute_risk_coverage_curve(records_flipped, [0.80, 0.80], total_questions=1, taus=[0.75])
        self.assertAlmostEqual(curve_flipped[0]["coverage"], 1.0, places=6)
        self.assertAlmostEqual(curve_flipped[0]["risk"], 0.0, places=6)

    def test_cal_b_never_changes_selected_tau(self):
        cal_a_records, cal_a_logits, cal_a_cands = self._make_cal_a_feasible()
        cal_b_1 = [
            {"question_id": "cal_b:0", "db_id": "db2", "split": "cal_b", "sample_idx": 0, "sql": "SELECT v FROM items", "label": 1},
            {"question_id": "cal_b:1", "db_id": "db2", "split": "cal_b", "sample_idx": 0, "sql": "SELECT v FROM items", "label": 1},
        ]
        cal_b_2 = [
            {"question_id": "cal_b:0", "db_id": "db2", "split": "cal_b", "sample_idx": 0, "sql": "SELECT 0 FROM items", "label": 0},
            {"question_id": "cal_b:1", "db_id": "db2", "split": "cal_b", "sample_idx": 0, "sql": "SELECT 0 FROM items", "label": 0},
        ]
        greedy_b = [{"question_id": "cal_b:0", "ex": True}, {"question_id": "cal_b:1", "ex": False}]
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            s1 = run_s6_calibration_and_tau(cal_a_records, cal_a_logits, cal_a_cands, cal_b_1, [5.0, 5.0], cal_b_1, greedy_b, tmp1, db_dir=self.db_dir)
            s2 = run_s6_calibration_and_tau(cal_a_records, cal_a_logits, cal_a_cands, cal_b_2, [-5.0, -5.0], cal_b_2, greedy_b, tmp2, db_dir=self.db_dir)
            self.assertEqual(s1["tau"], s2["tau"])
            self.assertEqual(s1["tau_json_sha256"], s2["tau_json_sha256"])
            self.assertNotEqual(s1["validator_baselines"]["system1_ex"], s2["validator_baselines"]["system1_ex"])


if __name__ == "__main__":
    unittest.main()
