"""Offline CPU tests for S5.3 ablation statistics and single-pass VES (QUC s7, s9)."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.eval_s53_stats import (
    ABLATION_PAIRS,
    RUN_SPECS,
    mcnemar_exact_binomial,
    paired_bootstrap_ci,
    run_s53_stats,
    validate_predictions,
)


def _create_temp_sqlite_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, price REAL)")
        conn.executemany("INSERT INTO items (id, price) VALUES (?, ?)", [(1, 10.0), (2, 20.0), (3, 30.0)])
        conn.commit()
    finally:
        conn.close()


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_bytes(text.encode("utf-8"))


class TestS53Stats(unittest.TestCase):
    def test_mcnemar_exact_binomial(self):
        # n01=6, n10=0 -> 2 * (1 / 2^6) = 0.03125
        ex_a = [True] * 4 + [False] * 6
        ex_b = [True] * 4 + [True] * 6
        res = mcnemar_exact_binomial(ex_a, ex_b)
        self.assertEqual(res["n01"], 6)
        self.assertEqual(res["n10"], 0)
        self.assertAlmostEqual(res["mcnemar_p"], 0.03125, places=6)

        # Zero discordant pairs -> p = 1.0
        res_same = mcnemar_exact_binomial([True, False], [True, False])
        self.assertEqual(res_same["mcnemar_p"], 1.0)

    def test_paired_bootstrap_ci_deterministic(self):
        ex_a = [True, False, True, False, False] * 20
        ex_b = [True, True, True, False, True] * 20
        r1 = paired_bootstrap_ci(ex_a, ex_b, n_resamples=10000, seed=42)
        r2 = paired_bootstrap_ci(ex_a, ex_b, n_resamples=10000, seed=42)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["delta_ex"], 40.0, places=6)
        self.assertLessEqual(r1["ci95_low"], r1["delta_ex"])
        self.assertGreaterEqual(r1["ci95_high"], r1["delta_ex"])

    def test_validate_predictions_checks_count_set_and_order(self):
        a = [{"question_id": f"retrieval_dev:{i}"} for i in range(4)]
        b = [{"question_id": f"retrieval_dev:{i}"} for i in range(4)]
        self.assertEqual(validate_predictions(a, b, expected_n=4), [f"retrieval_dev:{i}" for i in range(4)])

        with self.assertRaises(ValueError):
            validate_predictions(a[:3], b, expected_n=4)
        with self.assertRaises(ValueError):
            validate_predictions(a, list(reversed(b)), expected_n=4)
        with self.assertRaises(ValueError):
            validate_predictions(a, a[:3] + [{"question_id": "retrieval_dev:99"}], expected_n=4)

    def test_run_s53_stats_single_pass_ves_and_missing_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            db_dir = root / "dbs"
            data_path = root / "retrieval_dev.jsonl"
            out_dir = runs_dir / "m5-stats-s53-seed42" / "cal_a300"
            ves_script = root / "evaluation_ves.py"

            _create_temp_sqlite_db(db_dir / "shop" / "shop.sqlite")
            gold_rows = [
                {"db_id": "shop", "question": f"q{i}", "SQL": "SELECT id FROM items WHERE price >= 10.0"}
                for i in range(4)
            ]
            _write_jsonl(data_path, gold_rows)

            # Synthetic official BIRD evaluation_ves.py fixture that counts calls in a log file.
            call_log = root / "ves_calls.log"
            ves_script.write_text(
                f"import sqlite3\n"
                f"CALL_LOG = {str(call_log)!r}\n"
                "def iterated_execute_sql(pred_sql, gold_sql, db_path, iterate_num):\n"
                "    with open(CALL_LOG, 'a', encoding='utf-8') as f:\n"
                "        f.write('1\\n')\n"
                "    if 'SELECT 1' in pred_sql:\n"
                "        raise sqlite3.OperationalError('no such column: bad_col')\n"
                "    if 'WHERE price >= 10' in pred_sql:\n"
                "        return 1.0\n"
                "    return 0.0\n",
                encoding="utf-8",
            )

            # Populate B0, B1, B2, B3_sprime_seed42, B4_sprime_seed42; leave others missing.
            present = {
                "b0_full_seed42": [True, False, False, False],
                "b1_sprime_seed42": [True, True, False, False],
                "b2_sprime_seed42": [True, True, True, False],
                "b3_sprime_seed42": [True, True, True, False],
                "b4_sprime_seed42": [True, True, True, True],
            }
            for key, flags in present.items():
                run_id, split_dir, mode = RUN_SPECS[key]
                run_mode_dir = runs_dir / run_id / split_dir / mode
                preds = [
                    {
                        "question_id": f"retrieval_dev:{i}",
                        "db_id": "shop",
                        "pred_sql": "SELECT id FROM items WHERE price >= 10.0" if ok else "SELECT 1",
                        "ex": ok,
                    }
                    for i, ok in enumerate(flags)
                ]
                _write_jsonl(run_mode_dir / "predictions.jsonl", preds)
                # Write a sentinel metrics.json to verify it is never overwritten.
                (run_mode_dir / "metrics.json").write_text('{"ves": null, "sentinel": true}\n', encoding="utf-8")

            res = run_s53_stats(
                runs_dir=runs_dir,
                data_path=data_path,
                db_dir=db_dir,
                out_dir=out_dir,
                ves_script_path=ves_script,
                ves_commit="abc123def",
                ves_date="2026-12-12",
                iterate_num=5,
                timeout_s=30.0,
                expected_n=4,
                n_resamples=200,
                seed=42,
            )

            ves_file = json.loads((out_dir / "ves_per_run.json").read_text(encoding="utf-8"))
            self.assertEqual(ves_file["ves_commit"], "abc123def")
            self.assertEqual(ves_file["ves_date"], "2026-12-12")
            self.assertEqual(ves_file["iterate_num"], 5)
            self.assertAlmostEqual(ves_file["runs"]["b0_full_seed42"]["ves"], 25.0, places=6)
            self.assertAlmostEqual(ves_file["runs"]["b1_sprime_seed42"]["ves"], 50.0, places=6)
            self.assertEqual(ves_file["runs"]["b3_full_seed42"]["status"], "missing_data")

            # Every pair file exists; available pairs reuse exact single-pass VES; missing pairs record reason.
            for pair_name, _, _, _ in ABLATION_PAIRS:
                pfile = out_dir / f"{pair_name}.json"
                self.assertTrue(pfile.exists(), f"Missing {pfile}")

            b0_b1 = json.loads((out_dir / "b0_full_vs_b1_sprime.json").read_text(encoding="utf-8"))
            self.assertEqual(b0_b1["status"], "ok")
            self.assertAlmostEqual(b0_b1["ves_a"], 25.0, places=6)
            self.assertAlmostEqual(b0_b1["ves_b"], 50.0, places=6)
            self.assertAlmostEqual(b0_b1["delta_ves"], 25.0, places=6)

            b3_vs_b4_full = json.loads((out_dir / "b3_vs_b4_full_seed42.json").read_text(encoding="utf-8"))
            self.assertEqual(b3_vs_b4_full["status"], "missing_data")
            self.assertIn("Missing predictions.jsonl", b3_vs_b4_full["reason"])

            # Verify VES was computed exactly once per present run (5 runs * 4 questions = 20 calls).
            self.assertEqual(len(call_log.read_text(encoding="utf-8").splitlines()), 20)

            # Verify no other run's metrics.json was modified.
            b0_metrics = json.loads((runs_dir / "m5-eval-b0-seed42/cal_a300/full/metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(b0_metrics["sentinel"])
            self.assertIsNone(b0_metrics["ves"])

    def test_builtin_sqlite_ves_timer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            db_dir = root / "dbs"
            data_path = root / "retrieval_dev.jsonl"
            out_dir = root / "out"
            _create_temp_sqlite_db(db_dir / "shop" / "shop.sqlite")
            _write_jsonl(data_path, [
                {"db_id": "shop", "question": "q0", "SQL": "SELECT id FROM items WHERE price >= 10.0"},
                {"db_id": "shop", "question": "q1", "SQL": "SELECT id FROM items WHERE price >= 20.0"},
            ])
            run_id, split_dir, mode = RUN_SPECS["b0_full_seed42"]
            _write_jsonl(runs_dir / run_id / split_dir / mode / "predictions.jsonl", [
                {"question_id": "retrieval_dev:0", "db_id": "shop", "pred_sql": "SELECT id FROM items WHERE price >= 10.0", "ex": True},
                {"question_id": "retrieval_dev:1", "db_id": "shop", "pred_sql": "SELECT 999", "ex": False},
            ])
            run_s53_stats(
                runs_dir=runs_dir,
                data_path=data_path,
                db_dir=db_dir,
                out_dir=out_dir,
                ves_script_path=None,
                iterate_num=3,
                expected_n=2,
                n_resamples=50,
                seed=42,
            )
            ves_file = json.loads((out_dir / "ves_per_run.json").read_text(encoding="utf-8"))
            ves_val = ves_file["runs"]["b0_full_seed42"]["ves"]
            self.assertIsNotNone(ves_val)
            self.assertGreater(ves_val, 0.0)


if __name__ == "__main__":
    unittest.main()
