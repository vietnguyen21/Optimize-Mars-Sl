"""Offline CPU tests for cal-A, cal-B, BIRD-dev greedy K=1 path and NB05 S5.4 gate (no test.jsonl touched)."""
import contextlib
import functools
import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts import eval_validator_baselines as evb
from scripts import generate_candidates as gc
from scripts.colab.run_stage import DEFAULT_GENERATOR
from scripts.eval_generator_only import (
    CAL_B_SIZE,
    NB05_S54_CELL_ID,
    check_sprime_coverage,
    check_train_eval_no_overlap,
    load_sprime_entries,
    parse_args,
    run_eval_generator_only,
    verified_bird_dev,
    verified_cal_b,
)
from src.common.schemas import SQLCandidate
from src.evaluation.generator_only import CAL_A_SIZE, cal_a_300_indices, read_jsonl_lf

REPO_ROOT = Path(__file__).resolve().parents[1]


def _create_db(db_path: Path, tables=("items",)) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        for table in tables:
            conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, name TEXT)")
            conn.execute(f"INSERT INTO {table} (id, name) VALUES (1, 'a'), (2, 'b')")
        conn.commit()
    finally:
        conn.close()


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))


def _nb05_cell_source(cell_id: str) -> str:
    nb_path = REPO_ROOT / "notebooks" / "05_end_to_end_evaluation.ipynb"
    cells = json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
    matches = [c for c in cells if c.get("id") == cell_id]
    assert len(matches) == 1, f"Expected 1 cell with id={cell_id}, found {len(matches)}"
    return "".join(matches[0]["source"])


class TestBirdDevEval(unittest.TestCase):
    def test_default_split_is_cal_a300_and_supports_cal_b_and_bird_dev(self):
        args = parse_args([
            "--run-dir", "/tmp/run",
            "--baseline", "b0",
            "--schema-mode", "full",
            "--data-dir", "/tmp/data",
        ])
        self.assertEqual(args.split, "cal_a300")
        for split in ("cal_a300", "cal_b", "bird_dev"):
            parsed = parse_args([
                "--run-dir", "/tmp/run",
                "--baseline", "b0",
                "--split", split,
                "--schema-mode", "full",
                "--data-dir", "/tmp/data",
            ])
            self.assertEqual(parsed.split, split)

    def test_b2_to_b5_require_non_default_checkpoint(self):
        fake_gen = lambda q, s, e: {"sql": "SELECT 1", "tokens_in": 1, "tokens_out": 1, "overlength": False}
        for baseline in ("b2", "b3", "b4", "b5"):
            args_missing = parse_args([
                "--run-dir", "/tmp/run",
                "--baseline", baseline,
                "--schema-mode", "full",
                "--data-dir", "/tmp/data",
            ])
            with self.assertRaises(SystemExit):
                run_eval_generator_only(args_missing, generate_fn=fake_gen)

            args_default = parse_args([
                "--run-dir", "/tmp/run",
                "--baseline", baseline,
                "--checkpoint", DEFAULT_GENERATOR,
                "--schema-mode", "full",
                "--data-dir", "/tmp/data",
            ])
            with self.assertRaises(SystemExit):
                run_eval_generator_only(args_default, generate_fn=fake_gen)

    def test_bird_dev_refused_outside_nb05_s54_with_valid_fixture_and_message(self):
        """Uses a complete valid fixture so removing check_nb05_s54_gate() would succeed and fail this test."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            db_dir = root / "dbs"
            run_dir = root / "runs" / "m5-eval-b0-seed42"
            train_path = data_dir / "train.jsonl"

            _create_db(db_dir / "db_0" / "db_0.sqlite", tables=("tbl_a",))
            _create_db(db_dir / "db_1" / "db_1.sqlite", tables=("tbl_b",))
            _write_jsonl(train_path, [{"db_id": "db_train", "question": "train q", "SQL": "SELECT 1"}])
            _write_jsonl(data_dir / "test.jsonl", [
                {"question_id": 0, "db_id": "db_0", "question": "eval q0", "evidence": "", "SQL": "SELECT id FROM tbl_a WHERE id = 1"},
                {"question_id": 1, "db_id": "db_1", "question": "eval q1", "evidence": "", "SQL": "SELECT id FROM tbl_b WHERE id = 1"},
            ])

            args = parse_args([
                "--run-dir", str(run_dir),
                "--baseline", "b0",
                "--split", "bird_dev",
                "--schema-mode", "full",
                "--data-dir", str(data_dir),
                "--db-dir", str(db_dir),
                "--train-data", str(train_path),
            ])
            called = []
            fake_gen = lambda q, s, e: (called.append(q), {"sql": "SELECT 1", "tokens_in": 1, "tokens_out": 1, "overlength": False})[1]
            fake_prov = {"commit": "cbce403590aa13de777585143d31b3627be2608e", "dirty": False, "code_hash": "deadbeef"}

            for bad_env in (
                {},
                {"NB05_S54_BIRD_DEV": "1"},
                {"NB05_S54_BIRD_DEV": "1", "NB05_CELL_ID": "wrong-cell"},
                {"NB05_CELL_ID": NB05_S54_CELL_ID},
            ):
                with patch.dict(os.environ, bad_env, clear=True), \
                     patch("scripts.eval_generator_only.code_provenance", return_value=fake_prov):
                    with self.assertRaises(SystemExit) as cm:
                        run_eval_generator_only(
                            args,
                            generate_fn=fake_gen,
                            expected_bird_dev_n=2,
                            expected_bird_dev_dbs=2,
                        )
                msg = str(cm.exception)
                self.assertIn("bird_dev", msg)
                self.assertIn(NB05_S54_CELL_ID, msg)
                self.assertIn("05_end_to_end_evaluation.ipynb", msg)
            self.assertEqual(called, [])

    def test_bird_dev_refuses_limit_and_requires_train_data(self):
        fake_gen = lambda q, s, e: {"sql": "SELECT 1", "tokens_in": 1, "tokens_out": 1, "overlength": False}
        env = {"NB05_S54_BIRD_DEV": "1", "NB05_CELL_ID": NB05_S54_CELL_ID}
        args_limit = parse_args([
            "--run-dir", "/tmp/run",
            "--baseline", "b0",
            "--split", "bird_dev",
            "--schema-mode", "full",
            "--data-dir", "/tmp/data",
            "--train-data", "/tmp/data/train.jsonl",
            "--limit", "5",
        ])
        with patch.dict(os.environ, env):
            with self.assertRaises(SystemExit) as cm:
                run_eval_generator_only(args_limit, generate_fn=fake_gen)
        self.assertIn("--limit", str(cm.exception))

        args_no_train = parse_args([
            "--run-dir", "/tmp/run",
            "--baseline", "b0",
            "--split", "bird_dev",
            "--schema-mode", "full",
            "--data-dir", "/tmp/data",
        ])
        with patch.dict(os.environ, env):
            with self.assertRaises(SystemExit) as cm:
                run_eval_generator_only(args_no_train, generate_fn=fake_gen)
        self.assertIn("--train-data", str(cm.exception))

    def test_verified_bird_dev_and_cal_b_counts_and_lf_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.jsonl"
            # Include U+2028 inside a question to ensure read_jsonl_lf (not splitlines) is used.
            rows = [
                {"question_id": i, "db_id": f"db_{i % 11}", "question": f"q{i}\u2028line", "SQL": "SELECT 1"}
                for i in range(1534)
            ]
            _write_jsonl(p, rows)
            loaded, indices, sha = verified_bird_dev(p)
            self.assertEqual(len(loaded), 1534)
            self.assertEqual(len(indices), 1534)
            self.assertEqual(len(sha), 64)

            _write_jsonl(p, rows[:1533])
            with self.assertRaises(ValueError):
                verified_bird_dev(p)

            rows_10db = [{"question_id": i, "db_id": f"db_{i % 10}", "question": f"q{i}", "SQL": "SELECT 1"} for i in range(1534)]
            _write_jsonl(p, rows_10db)
            with self.assertRaises(ValueError):
                verified_bird_dev(p)

            cal_b_path = Path(tmp) / "cal_b.jsonl"
            cal_b_rows = [
                {"db_id": ("books", "computer_student", "food_inspection")[i % 3], "question": f"cb{i}\u2028q", "SQL": "SELECT 1"}
                for i in range(CAL_B_SIZE)
            ]
            _write_jsonl(cal_b_path, cal_b_rows)
            loaded_cb, idx_cb, sha_cb = verified_cal_b(cal_b_path)
            self.assertEqual(len(loaded_cb), CAL_B_SIZE)
            self.assertEqual(len(idx_cb), CAL_B_SIZE)
            self.assertEqual(len(sha_cb), 64)

            _write_jsonl(cal_b_path, cal_b_rows[: CAL_B_SIZE - 1])
            with self.assertRaises(ValueError):
                verified_cal_b(cal_b_path)

    def test_train_overlap_raises_on_missing_file_and_on_overlap_via_run_eval(self):
        """Tests both check_train_eval_no_overlap directly and through run_eval_generator_only
        so removing the overlap check call from run_eval_generator_only is caught."""
        eval_rows = [{"db_id": f"db_{i}", "question": f"unique eval q{i}", "SQL": "SELECT 1"} for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / "train.jsonl"
            missing = root / "missing_train.jsonl"
            _write_jsonl(existing, [{"db_id": "other", "question": "completely different question"}])

            check_train_eval_no_overlap([existing], eval_rows)
            with self.assertRaises(FileNotFoundError):
                check_train_eval_no_overlap([existing, missing], eval_rows)
            with self.assertRaises(FileNotFoundError):
                check_train_eval_no_overlap([missing], eval_rows)
            with self.assertRaises(ValueError):
                check_train_eval_no_overlap([], eval_rows)

            _write_jsonl(existing, [{"db_id": "db_0", "question": "  UNIQUE   eval q0  "}])
            with self.assertRaises(ValueError):
                check_train_eval_no_overlap([existing], eval_rows)

            # End-to-end via run_eval_generator_only on a valid bird_dev fixture.
            data_dir = root / "data"
            db_dir = root / "dbs"
            _create_db(db_dir / "db_0" / "db_0.sqlite", tables=("tbl_0",))
            _create_db(db_dir / "db_1" / "db_1.sqlite", tables=("tbl_1",))
            _write_jsonl(data_dir / "test.jsonl", [
                {"question_id": 0, "db_id": "db_0", "question": "eval q0", "evidence": "", "SQL": "SELECT id FROM tbl_0 WHERE id = 1"},
                {"question_id": 1, "db_id": "db_1", "question": "eval q1", "evidence": "", "SQL": "SELECT id FROM tbl_1 WHERE id = 1"},
            ])
            overlap_train = data_dir / "train_overlap.jsonl"
            _write_jsonl(overlap_train, [{"db_id": "db_0", "question": "  EVAL   Q0 ", "SQL": "SELECT 1"}])

            called = []
            fake_gen = lambda q, s, e: (called.append(q), {"sql": "SELECT 1", "tokens_in": 1, "tokens_out": 1, "overlength": False})[1]
            fake_prov = {"commit": "cbce403590aa13de777585143d31b3627be2608e", "dirty": False, "code_hash": "deadbeef"}
            env = {"NB05_S54_BIRD_DEV": "1", "NB05_CELL_ID": NB05_S54_CELL_ID}

            args_overlap = parse_args([
                "--run-dir", str(root / "runs" / "overlap"),
                "--baseline", "b0",
                "--split", "bird_dev",
                "--schema-mode", "full",
                "--data-dir", str(data_dir),
                "--db-dir", str(db_dir),
                "--train-data", str(overlap_train),
            ])
            with patch.dict(os.environ, env), \
                 patch("scripts.eval_generator_only.code_provenance", return_value=fake_prov):
                with self.assertRaises(ValueError) as cm:
                    run_eval_generator_only(args_overlap, generate_fn=fake_gen, expected_bird_dev_n=2, expected_bird_dev_dbs=2)
            self.assertIn("overlap", str(cm.exception).lower())
            self.assertEqual(called, [])

            args_missing_train = parse_args([
                "--run-dir", str(root / "runs" / "missing_train"),
                "--baseline", "b0",
                "--split", "bird_dev",
                "--schema-mode", "full",
                "--data-dir", str(data_dir),
                "--db-dir", str(db_dir),
                "--train-data", str(missing),
            ])
            with patch.dict(os.environ, env), \
                 patch("scripts.eval_generator_only.code_provenance", return_value=fake_prov):
                with self.assertRaises(FileNotFoundError):
                    run_eval_generator_only(args_missing_train, generate_fn=fake_gen, expected_bird_dev_n=2, expected_bird_dev_dbs=2)
            self.assertEqual(called, [])

    def test_sprime_join_by_real_question_id_for_cal_a300_distinct_tables_per_question(self):
        """Each evaluated cal_a300 question gets a distinct table set; reversed S' order catches positional joining."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            db_dir = root / "dbs"
            run_dir = root / "runs" / "m3-eval-b4-cal-a300"
            sprime_path = root / "s_prime_cal_a.jsonl"

            distinct_tables = tuple(f"tbl_{k}" for k in range(5))
            dbs = ["db_a", "db_b", "db_c", "db_d"]
            for db in dbs:
                _create_db(db_dir / db / f"{db}.sqlite", tables=distinct_tables)

            all_rows = [
                {
                    "question_id": i,  # raw integer question_id must be ignored in favor of retrieval_dev:<i>
                    "db_id": dbs[i % len(dbs)],
                    "question": f"cal_a_q_{i}",
                    "evidence": "",
                    "SQL": f"SELECT id FROM tbl_{i % 5} WHERE id = 1",
                }
                for i in range(CAL_A_SIZE)
            ]
            _write_jsonl(data_dir / "retrieval_dev.jsonl", all_rows)

            real_indices = cal_a_300_indices()  # [0, 1, 3, 6, 7, ..., 661]
            self.assertEqual(real_indices[:5], [0, 1, 3, 6, 7])
            # Reverse S' rows so positional order never matches retrieval_dev:<i>; each question has a unique table.
            expected_table_by_q = {f"cal_a_q_{i}": f"tbl_{pos % 5}" for pos, i in enumerate(real_indices)}
            sprime_rows = [
                {"question_id": f"retrieval_dev:{i}", "db_id": all_rows[i]["db_id"], "tables": [f"tbl_{pos % 5}"]}
                for pos, i in enumerate(real_indices)
            ]
            sprime_rows.reverse()
            _write_jsonl(sprime_path, sprime_rows)

            entries = load_sprime_entries(sprime_path)
            eval_rows_300 = [all_rows[i] for i in real_indices]
            check_sprime_coverage(entries, eval_rows_300, line_indices=real_indices, stem="retrieval_dev")

            missing_entry = dict(entries)
            del missing_entry["retrieval_dev:3"]
            with self.assertRaises(ValueError):
                check_sprime_coverage(missing_entry, eval_rows_300, line_indices=real_indices, stem="retrieval_dev")

            bad_db_entry = dict(entries)
            bad_db_entry["retrieval_dev:3"] = {"db_id": "wrong_db", "tables": ["tbl_0"]}
            with self.assertRaises(ValueError):
                check_sprime_coverage(bad_db_entry, eval_rows_300, line_indices=real_indices, stem="retrieval_dev")

            # End-to-end cal_a300 with real retrieval_dev:<i> IDs verifying exact per-question table assignment.
            args = parse_args([
                "--run-dir", str(run_dir),
                "--baseline", "b4",
                "--checkpoint", "/tmp/fake_b4_ckpt",
                "--split", "cal_a300",
                "--schema-mode", "sprime",
                "--sprime-file", str(sprime_path),
                "--data-dir", str(data_dir),
                "--db-dir", str(db_dir),
                "--limit", "5",
            ])

            def fake_gen(question: str, schema: str, evidence: str):
                expected_tbl = expected_table_by_q[question]
                self.assertIn(f"CREATE TABLE {expected_tbl}", schema)
                for other in distinct_tables:
                    if other != expected_tbl:
                        self.assertNotIn(f"CREATE TABLE {other}", schema)
                return {"sql": f"SELECT id FROM {expected_tbl} WHERE id = 1", "tokens_in": 10, "tokens_out": 5, "overlength": False}

            fake_prov = {"commit": "cbce403590aa13de777585143d31b3627be2608e", "dirty": False, "code_hash": "abcd1234"}
            with patch("scripts.eval_generator_only.code_provenance", return_value=fake_prov):
                metrics = run_eval_generator_only(args, generate_fn=fake_gen)

            self.assertEqual(metrics["split"], "cal_a300")
            self.assertEqual(metrics["n"], 5)
            preds = read_jsonl_lf(run_dir / "smoke_limit" / "sprime" / "predictions.jsonl")
            self.assertEqual([p["question_id"] for p in preds], [f"retrieval_dev:{i}" for i in [0, 1, 3, 6, 7]])

    def test_sprime_join_by_real_question_id_for_cal_b_end_to_end_distinct_tables(self):
        """Each cal_b question gets a distinct table from reversed S' rows; catches positional S' joining
        and catches removing check_sprime_coverage() from run_eval_generator_only."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            db_dir = root / "dbs"
            run_dir = root / "runs" / "m3-eval-b4-cal-b"
            sprime_path = root / "s_prime_cal_b.jsonl"
            bad_sprime_path = root / "s_prime_cal_b_bad_db.jsonl"

            distinct_tables = tuple(f"cb_tbl_{k}" for k in range(4))
            dbs = ("books", "computer_student", "food_inspection")
            for db in dbs:
                _create_db(db_dir / db / f"{db}.sqlite", tables=distinct_tables)

            cal_b_rows = [
                {
                    "question_id": 1000 + i,  # raw integer question_id must be ignored in favor of cal_b:<i>
                    "db_id": dbs[i % 3],
                    "question": f"cal_b_q_{i}",
                    "evidence": "",
                    "SQL": f"SELECT id FROM cb_tbl_{i % 4} WHERE id = 1",
                }
                for i in range(CAL_B_SIZE)
            ]
            _write_jsonl(data_dir / "cal_b.jsonl", cal_b_rows)

            # Reversed order (index 0 holds cal_b:352 with cb_tbl_0, index 352 holds cal_b:0 with cb_tbl_0 -> rotate by 1!)
            sprime_rows = [
                {"question_id": f"cal_b:{i}", "db_id": cal_b_rows[i]["db_id"], "tables": [f"cb_tbl_{i % 4}"]}
                for i in range(CAL_B_SIZE)
            ]
            # Rotate by 1 so positional index i ALWAYS maps to cal_b:(i+1)%353 with a DIFFERENT table!
            rotated_sprime = sprime_rows[1:] + sprime_rows[:1]
            _write_jsonl(sprime_path, rotated_sprime)

            # Also build a bad S' file with mismatched db_id on cal_b:0 to test run_eval_generator_only calls check_sprime_coverage.
            bad_rows = [dict(r) for r in rotated_sprime]
            for r in bad_rows:
                if r["question_id"] == "cal_b:0":
                    r["db_id"] = "food_inspection"
            _write_jsonl(bad_sprime_path, bad_rows)

            fake_prov = {"commit": "cbce403590aa13de777585143d31b3627be2608e", "dirty": False, "code_hash": "abcd1234"}

            # Calling run_eval_generator_only with mismatched db_id must fail BEFORE calling generate_fn.
            called_bad = []
            args_bad = parse_args([
                "--run-dir", str(root / "runs" / "bad_cal_b"),
                "--baseline", "b4",
                "--checkpoint", "/tmp/fake_b4_ckpt",
                "--split", "cal_b",
                "--schema-mode", "sprime",
                "--sprime-file", str(bad_sprime_path),
                "--data-dir", str(data_dir),
                "--db-dir", str(db_dir),
            ])
            with patch("scripts.eval_generator_only.code_provenance", return_value=fake_prov):
                with self.assertRaises(ValueError) as cm:
                    run_eval_generator_only(
                        args_bad,
                        generate_fn=lambda q, s, e: (called_bad.append(q), {"sql": "SELECT 1", "tokens_in": 1, "tokens_out": 1, "overlength": False})[1],
                    )
            self.assertIn("db_id", str(cm.exception))
            self.assertEqual(called_bad, [])

            # Valid rotated S' must succeed and pass each question its exact table.
            args = parse_args([
                "--run-dir", str(run_dir),
                "--baseline", "b4",
                "--checkpoint", "/tmp/fake_b4_ckpt",
                "--split", "cal_b",
                "--schema-mode", "sprime",
                "--sprime-file", str(sprime_path),
                "--data-dir", str(data_dir),
                "--db-dir", str(db_dir),
            ])

            def fake_gen(question: str, schema: str, evidence: str):
                idx = int(question.rsplit("_", 1)[1])
                expected_tbl = f"cb_tbl_{idx % 4}"
                self.assertIn(f"CREATE TABLE {expected_tbl}", schema)
                for other in distinct_tables:
                    if other != expected_tbl:
                        self.assertNotIn(f"CREATE TABLE {other}", schema)
                return {"sql": f"SELECT id FROM {expected_tbl} WHERE id = 1", "tokens_in": 10, "tokens_out": 5, "overlength": False}

            with patch("scripts.eval_generator_only.code_provenance", return_value=fake_prov):
                metrics = run_eval_generator_only(args, generate_fn=fake_gen)

            out_dir = run_dir / "cal_b" / "sprime"
            self.assertEqual(metrics["split"], "cal_b")
            self.assertEqual(metrics["n"], CAL_B_SIZE)
            self.assertAlmostEqual(metrics["ex"], 100.0, places=6)
            preds = read_jsonl_lf(out_dir / "predictions.jsonl")
            self.assertEqual(len(preds), CAL_B_SIZE)
            self.assertEqual(preds[0]["question_id"], "cal_b:0")
            self.assertEqual(preds[-1]["question_id"], f"cal_b:{CAL_B_SIZE - 1}")

    def test_bird_dev_end_to_end_with_integer_question_ids_and_distinct_sprime_tables(self):
        """BIRD-dev rows carry integer question_id (0, 1, ...), while S' uses test:<i>.
        Also verifies reversed S' order with distinct tables per question and db_id mismatch rejection."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            db_dir = root / "dbs"
            run_dir = root / "runs" / "m5-eval-b3-seed42"
            sprime_path = root / "s_prime_test.jsonl"
            bad_sprime_path = root / "s_prime_test_bad_db.jsonl"
            train_path = data_dir / "train.jsonl"

            _create_db(db_dir / "db_0" / "db_0.sqlite", tables=("alpha_tbl", "beta_tbl"))
            _create_db(db_dir / "db_1" / "db_1.sqlite", tables=("alpha_tbl", "beta_tbl"))
            _write_jsonl(train_path, [
                {"db_id": "db_train", "question": "train question", "SQL": "SELECT 1"},
            ])
            # Real BIRD-dev format has integer question_id fields (0, 1, ...).
            _write_jsonl(data_dir / "test.jsonl", [
                {"question_id": 0, "db_id": "db_0", "question": "eval q0", "evidence": "", "SQL": "SELECT id FROM alpha_tbl WHERE id = 1"},
                {"question_id": 1, "db_id": "db_1", "question": "eval q1", "evidence": "", "SQL": "SELECT id FROM beta_tbl WHERE id = 2"},
            ])
            # Reversed order with distinct tables per question to catch positional joining.
            _write_jsonl(sprime_path, [
                {"question_id": "test:1", "db_id": "db_1", "tables": ["beta_tbl"]},
                {"question_id": "test:0", "db_id": "db_0", "tables": ["alpha_tbl"]},
            ])
            _write_jsonl(bad_sprime_path, [
                {"question_id": "test:1", "db_id": "db_0", "tables": ["beta_tbl"]},
                {"question_id": "test:0", "db_id": "db_0", "tables": ["alpha_tbl"]},
            ])

            env = {"NB05_S54_BIRD_DEV": "1", "NB05_CELL_ID": NB05_S54_CELL_ID}
            fake_prov = {"commit": "cbce403590aa13de777585143d31b3627be2608e", "dirty": False, "code_hash": "deadbeef"}

            # Mismatched db_id in bird_dev S' must raise via run_eval_generator_only before generation.
            args_bad = parse_args([
                "--run-dir", str(root / "runs" / "bad_bird_dev"),
                "--baseline", "b3",
                "--checkpoint", "/tmp/fake_b3_ckpt",
                "--split", "bird_dev",
                "--schema-mode", "sprime",
                "--sprime-file", str(bad_sprime_path),
                "--data-dir", str(data_dir),
                "--db-dir", str(db_dir),
                "--train-data", str(train_path),
            ])
            called_bad = []
            with patch.dict(os.environ, env), \
                 patch("scripts.eval_generator_only.code_provenance", return_value=fake_prov):
                with self.assertRaises(ValueError) as cm:
                    run_eval_generator_only(
                        args_bad,
                        generate_fn=lambda q, s, e: (called_bad.append(q), {"sql": "SELECT 1", "tokens_in": 1, "tokens_out": 1, "overlength": False})[1],
                        expected_bird_dev_n=2,
                        expected_bird_dev_dbs=2,
                    )
            self.assertIn("db_id", str(cm.exception))
            self.assertEqual(called_bad, [])

            args = parse_args([
                "--run-dir", str(run_dir),
                "--baseline", "b3",
                "--checkpoint", "/tmp/fake_b3_ckpt",
                "--split", "bird_dev",
                "--schema-mode", "sprime",
                "--sprime-file", str(sprime_path),
                "--data-dir", str(data_dir),
                "--db-dir", str(db_dir),
                "--train-data", str(train_path),
            ])

            def fake_gen(question: str, schema: str, evidence: str):
                if "q0" in question:
                    self.assertIn("CREATE TABLE alpha_tbl", schema)
                    self.assertNotIn("CREATE TABLE beta_tbl", schema)
                    sql = "SELECT id FROM alpha_tbl WHERE id = 1"
                else:
                    self.assertIn("CREATE TABLE beta_tbl", schema)
                    self.assertNotIn("CREATE TABLE alpha_tbl", schema)
                    sql = "SELECT 999"
                return {"sql": sql, "tokens_in": 12, "tokens_out": 8, "overlength": False}

            with patch.dict(os.environ, env), \
                 patch("scripts.eval_generator_only.code_provenance", return_value=fake_prov):
                metrics = run_eval_generator_only(
                    args,
                    generate_fn=fake_gen,
                    expected_bird_dev_n=2,
                    expected_bird_dev_dbs=2,
                )

            out_dir = run_dir / "bird_dev" / "sprime"
            self.assertEqual(metrics["split"], "bird_dev")
            self.assertEqual(metrics["n"], 2)
            self.assertAlmostEqual(metrics["ex"], 50.0, places=6)
            self.assertTrue((out_dir / "predictions.jsonl").exists())
            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertTrue((out_dir / "cost.json").exists())
            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["split"], "bird_dev")
            self.assertEqual(meta["checkpoint"], "/tmp/fake_b3_ckpt")

    def test_nb05_s54_cell_executes_without_cell4_and_builds_expected_command(self):
        cell_src = _nb05_cell_source(NB05_S54_CELL_ID)
        paths = SimpleNamespace(
            data_dir=Path("/tmp/data_default"),
            input=lambda key, default: str(Path("/tmp") / default),
        )

        # Case 1: sprime mode, runs without cell 4 (no DB_DIR / selected_prompt_format in scope).
        env_sprime = {
            "RUN_S54_BIRD_DEV": "1",
            "S54_RUN_DIR": "/tmp/runs/m5-eval-b4-seed42",
            "S54_BASELINE": "b4",
            "S54_SCHEMA_MODE": "sprime",
            "SPRIME_FILE": "/tmp/s_prime_test.jsonl",
            "GENERATOR_CHECKPOINT": "/tmp/ckpt_b4",
            "DATA_DIR": "/tmp/bird_data",
            "DB_DIR": "/tmp/bird_db",
            "TRAINING_DATA_PATHS": str(Path("/tmp/bird_data") / "train.jsonl"),
            "PROMPT_FORMAT": "v2",
        }
        with patch.dict(os.environ, env_sprime, clear=True), \
             patch("subprocess.run") as mock_run:
            scope = {
                "os": os,
                "sys": sys,
                "Path": Path,
                "REPO_DIR": REPO_ROOT,
                "paths": paths,
                "SMOKE": False,
                "SEED": 42,
            }
            exec(cell_src, scope)
            mock_run.assert_called_once()
            cmd = mock_run.call_args.args[0]
            kwargs = mock_run.call_args.kwargs
            self.assertTrue(kwargs["check"])
            self.assertEqual(kwargs["env"]["NB05_S54_BIRD_DEV"], "1")
            self.assertEqual(kwargs["env"]["NB05_CELL_ID"], NB05_S54_CELL_ID)
            self.assertIn("--split", cmd)
            self.assertEqual(cmd[cmd.index("--split") + 1], "bird_dev")
            self.assertEqual(cmd[cmd.index("--schema-mode") + 1], "sprime")
            self.assertEqual(cmd[cmd.index("--sprime-file") + 1], "/tmp/s_prime_test.jsonl")
            self.assertEqual(cmd[cmd.index("--checkpoint") + 1], "/tmp/ckpt_b4")
            self.assertEqual(Path(cmd[cmd.index("--train-data") + 1]), Path("/tmp/bird_data") / "train.jsonl")
            self.assertEqual(cmd[cmd.index("--prompt-format") + 1], "v2")

        # Case 2: full mode with PROMPT_FORMAT=v1 (no --sprime-file even if SPRIME_FILE is set).
        env_full = {
            "RUN_S54_BIRD_DEV": "1",
            "S54_RUN_DIR": "/tmp/runs/m5-eval-b0-seed42",
            "S54_BASELINE": "b0",
            "S54_SCHEMA_MODE": "full",
            "SPRIME_FILE": "/tmp/should_not_be_passed.jsonl",
            "DATA_DIR": "/tmp/bird_data",
            "DB_DIR": "/tmp/bird_db",
            "PROMPT_FORMAT": "v1",
        }
        with patch.dict(os.environ, env_full, clear=True), \
             patch("subprocess.run") as mock_run:
            scope = {
                "os": os,
                "sys": sys,
                "Path": Path,
                "REPO_DIR": REPO_ROOT,
                "paths": paths,
                "SMOKE": False,
                "SEED": 42,
            }
            exec(cell_src, scope)
            mock_run.assert_called_once()
            cmd = mock_run.call_args.args[0]
            self.assertNotIn("--sprime-file", cmd)
            self.assertEqual(cmd[cmd.index("--prompt-format") + 1], "v1")
            self.assertEqual(Path(cmd[cmd.index("--train-data") + 1]), Path("/tmp/bird_data") / "train.jsonl")

        # Case 3: sprime mode without SPRIME_FILE raises ValueError.
        env_missing_sprime = dict(env_sprime)
        del env_missing_sprime["SPRIME_FILE"]
        with patch.dict(os.environ, env_missing_sprime, clear=True), \
             patch("subprocess.run") as mock_run:
            scope = {
                "os": os,
                "sys": sys,
                "Path": Path,
                "REPO_DIR": REPO_ROOT,
                "paths": paths,
                "SMOKE": False,
                "SEED": 42,
            }
            with self.assertRaises(ValueError):
                exec(cell_src, scope)
            mock_run.assert_not_called()

        # Case 4: SMOKE=True skips S5.4 and never invokes subprocess.run.
        with patch.dict(os.environ, env_sprime, clear=True), \
             patch("subprocess.run") as mock_run:
            scope = {
                "os": os,
                "sys": sys,
                "Path": Path,
                "REPO_DIR": REPO_ROOT,
                "paths": paths,
                "SMOKE": True,
                "SEED": 42,
            }
            exec(cell_src, scope)
            mock_run.assert_not_called()

    def test_nb05_cell4_skips_when_run_s54_bird_dev_enabled(self):
        cell4_src = _nb05_cell_source("05-cell-4")
        paths = SimpleNamespace(
            device="cpu",
            input=lambda key, default: str(Path("/tmp") / default),
        )
        fake_e2e_mod = SimpleNamespace(EvaluationHarness=MagicMock())
        with patch.dict(os.environ, {"RUN_S54_BIRD_DEV": "1"}, clear=True), \
             patch.dict(sys.modules, {"src.evaluation.evaluate_end_to_end": fake_e2e_mod}):
            scope = {
                "os": os,
                "json": json,
                "Path": Path,
                "paths": paths,
                "SMOKE": False,
                "SEED": 42,
                "OUTPUT_DIR": "/tmp/out",
            }
            exec(cell4_src, scope)
            fake_e2e_mod.EvaluationHarness.assert_not_called()
            self.assertIn("e2e_eval", scope["summary"])

    def test_nb05_s54_cell_v1_commands(self):
        cell_src = _nb05_cell_source(NB05_S54_CELL_ID)
        paths = SimpleNamespace(data_dir=Path("/tmp/data_default"), input=lambda key, default: default)
        with tempfile.TemporaryDirectory() as tmp:
            v1_dir, v0_run = Path(tmp) / "v1run", Path(tmp) / "v0run"
            env = {
                "RUN_S54_BIRD_DEV": "1", "RUN_S54_V1": "1", "S54_V1_RUN_DIR": str(v1_dir),
                "S54_RUN_DIR": str(v0_run), "S54_BASELINE": "b4", "S54_SCHEMA_MODE": "sprime",
                "SPRIME_FILE": "/tmp/s_prime_test.jsonl", "DATA_DIR": "/tmp/bird_data", "DB_DIR": "/tmp/bird_db",
                "GENERATOR_CHECKPOINT": f"{gc.DRIVE_ROOT}/runs/m3/checkpoint-838",
            }

            def commands(**extra):
                scope = {"os": os, "sys": sys, "Path": Path, "REPO_DIR": REPO_ROOT, "paths": paths,
                         "SMOKE": False, "SEED": 42}
                with patch.dict(os.environ, dict(env, **extra), clear=True), patch("subprocess.run") as run:
                    exec(cell_src, scope)
                for call in run.call_args_list:
                    self.assertTrue(call.kwargs["check"])
                    self.assertEqual(call.kwargs["env"]["NB05_S54_BIRD_DEV"], "1")
                    self.assertEqual(call.kwargs["env"]["NB05_CELL_ID"], NB05_S54_CELL_ID)
                return [call.args[0] for call in run.call_args_list]

            def names(cmds):
                return [Path(cmd[1]).name for cmd in cmds]

            self.assertEqual(names(commands(RUN_S54_V1="")), ["eval_generator_only.py"], "V1 is off by default")
            gen, vote = commands()
            self.assertEqual(names([gen, vote]), ["generate_candidates.py", "eval_validator_baselines.py"])
            for flag, value in (("--split", "bird_dev"), ("--checkpoint", "runs/m3/checkpoint-838"),
                                ("--schema-mode", "sprime"), ("--sprime-file", "/tmp/s_prime_test.jsonl"),
                                ("--input", str(Path("/tmp/bird_data/test.jsonl"))), ("--max-prompt-length", "2048"),
                                ("--train-data", str(Path("/tmp/bird_data/train.jsonl")))):
                self.assertEqual(gen[gen.index(flag) + 1], value)
            for flag in ("--limit", "--ids-file", "--cpu-mode", "--k"):
                self.assertNotIn(flag, gen)
            self.assertEqual(vote[vote.index("--candidates") + 1], str(v1_dir / "candidates_bird_dev.jsonl"))
            self.assertNotIn("--v0-predictions", vote)
            self.assertNotIn("--system1-logits", vote)

            # K=1 predictions are joined once they exist; a finished generation is not started again.
            v0 = v0_run / "bird_dev" / "sprime" / "predictions.jsonl"
            _write_jsonl(v0, [])
            _write_jsonl(v1_dir / "summary_bird_dev.json", [])
            (vote,) = commands()
            self.assertEqual(vote[vote.index("--v0-predictions") + 1], str(v0))

            # A full V1 run also scores V0-F, with or without RUN_S54_V0F.
            (v1_dir / "summary_bird_dev.json").unlink()
            for v0f_flag in ("", "1"):
                gen, vote = commands(RUN_S54_V0F=v0f_flag)
                self.assertNotIn("--triggered-by", gen)
                self.assertEqual(vote[vote.index("--candidates") + 1], str(v1_dir / "candidates_bird_dev.jsonl"))
                self.assertEqual(vote[vote.index("--out-dir") + 1], str(v1_dir / "v1"))
                self.assertEqual(vote[vote.index("--v0-predictions") + 1], str(v0))
                self.assertIn("--v0f", vote)
            # RUN_S54_V0F alone: triggered questions only, in its own folder.
            gen, vote = commands(RUN_S54_V0F="1", RUN_S54_V1="")
            self.assertEqual(names([gen, vote]), ["generate_candidates.py", "eval_validator_baselines.py"])
            self.assertEqual(gen[gen.index("--triggered-by") + 1], str(v0))
            self.assertEqual(gen[gen.index("--out-dir") + 1], str(v1_dir))
            self.assertEqual(vote[vote.index("--candidates") + 1],
                             str(v1_dir / "triggered" / "candidates_bird_dev.jsonl"))
            self.assertEqual(vote[vote.index("--out-dir") + 1], str(v1_dir / "triggered" / "v1"))
            self.assertEqual(vote[vote.index("--v0-predictions") + 1], str(v0))
            self.assertIn("--v0f", vote)
            self.assertEqual(names(commands(RUN_S54_V1="")), ["eval_generator_only.py"], "both off")

            # Without the K=1 predictions: V0-F alone stops, a full V1 run is scored without V0-F.
            v0.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "RUN_S54_V0F needs"):
                commands(RUN_S54_V0F="1", RUN_S54_V1="")
            for v0f_flag in ("", "1"):
                gen, vote = commands(RUN_S54_V0F=v0f_flag)
                self.assertNotIn("--triggered-by", gen)
                self.assertNotIn("--v0f", vote)
                self.assertNotIn("--v0-predictions", vote)


class FakeSampler:
    """Stands in for CandidateGenerator: samples 0-3 = wrong, right, right, does not run."""
    calls = []

    def __init__(self, *args, **kwargs):
        pass

    def generate(self, prompt_or_input, **kw):
        idx = len(self.calls) % 4
        self.calls.append((prompt_or_input, kw))
        table = "alpha_tbl" if prompt_or_input.question == "eval q0" else "beta_tbl"
        sql = ("SELECT 999", f"SELECT id FROM {table} WHERE id = 1", f"SELECT id FROM {table} WHERE id = 1", "SELECT")[idx]
        return [SQLCandidate(candidate_id=0, sql=sql)]


class TestBirdDevV1(unittest.TestCase):
    """generate_candidates.py and eval_validator_baselines.py on a synthetic two-question bird_dev."""
    GATE = {"NB05_S54_BIRD_DEV": "1", "NB05_CELL_ID": NB05_S54_CELL_ID}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data, self.dbs, self.out = self.root / "data", self.root / "dbs", self.root / "run"
        self.test_file, self.train = self.data / "test.jsonl", self.data / "train.jsonl"
        self.sprime = self.root / "s_prime_test.jsonl"
        for db in ("db_0", "db_1"):
            _create_db(self.dbs / db / f"{db}.sqlite", tables=("alpha_tbl", "beta_tbl"))
        _write_jsonl(self.train, [{"db_id": "db_train", "question": "train q", "SQL": "SELECT 1"}])
        _write_jsonl(self.test_file, [
            {"question_id": 70 + i, "db_id": f"db_{i}", "question": f"eval q{i}", "evidence": "",
             "SQL": f"SELECT id FROM {table} WHERE id = 1 /* GOLD */"} for i, table in enumerate(("alpha_tbl", "beta_tbl"))])
        _write_jsonl(self.sprime, [{"question_id": "test:1", "db_id": "db_1", "tables": ["beta_tbl"]},
                                   {"question_id": "test:0", "db_id": "db_0", "tables": ["alpha_tbl"]}])
        FakeSampler.calls = []
        small = functools.partial(verified_bird_dev, expected_n=2, expected_dbs=2)
        for target, new in (("scripts.eval_generator_only.verified_bird_dev", small),
                            ("scripts.eval_generator_only.BIRD_DEV_NUM_DBS", 2),
                            ("src.evaluation.candidate_generator.CandidateGenerator", FakeSampler),
                            ("src.training.runtime.check_prompt_format", MagicMock()),
                            ("src.training.runtime.load_causal_model", MagicMock(return_value=(None, None)))):
            patcher = patch(target, new)
            patcher.start()
            self.addCleanup(patcher.stop)
        if importlib.util.find_spec("torch") is None:
            patcher = patch.dict(sys.modules, {"torch": MagicMock()})
            patcher.start()
            self.addCleanup(patcher.stop)

    def generate(self, *extra, train=True, env=None):
        argv = ["--split", "bird_dev", "--input", str(self.test_file), "--checkpoint", "runs/m3/checkpoint-838",
                "--schema-mode", "sprime", "--sprime-file", str(self.sprime), "--out-dir", str(self.out),
                "--max-prompt-length", "2048", "--db-dir", str(self.dbs), "--device", "cpu", *extra]
        argv += ["--train-data", str(self.train)] if train else []
        with patch.dict(os.environ, self.GATE if env is None else env, clear=env is not None), \
             contextlib.redirect_stdout(io.StringIO()):
            return gc.main(argv)

    def score(self, *extra, train=True, split_file=True, env=None):
        argv = ["x", "--split", "bird_dev", "--candidates", str(self.out / "candidates_bird_dev.jsonl"),
                "--db-dir", str(self.dbs), "--out-dir", str(self.out / "v1"), *extra]
        argv += ["--train-data", str(self.train)] if train else []
        argv += ["--split-file", str(self.test_file)] if split_file else []
        with patch.dict(os.environ, self.GATE if env is None else env, clear=env is not None), \
             patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            evb.main()

    def test_v1_joins_v0_and_never_sees_gold(self):
        args = parse_args(["--run-dir", str(self.root / "v0"), "--baseline", "b0", "--split", "bird_dev",
                           "--schema-mode", "full", "--data-dir", str(self.data), "--db-dir", str(self.dbs),
                           "--train-data", str(self.train)])
        with patch.dict(os.environ, self.GATE), contextlib.redirect_stdout(io.StringIO()):
            run_eval_generator_only(args, expected_bird_dev_n=2, expected_bird_dev_dbs=2, generate_fn=lambda q, s, e: {
                "sql": "SELECT 999", "tokens_in": 1, "tokens_out": 1, "overlength": False})
        v0 = self.root / "v0" / "bird_dev" / "full" / "predictions.jsonl"

        self.generate()
        self.assertEqual(len(FakeSampler.calls), 8)
        for inp, kw in FakeSampler.calls:
            self.assertEqual(kw, {"num_candidates": 1})
            self.assertNotIn("GOLD", repr(inp))
            wanted, other = ("alpha", "beta") if inp.question == "eval q0" else ("beta", "alpha")
            self.assertIn(f"CREATE TABLE {wanted}_tbl", inp.sub_schema.ddl_statements)
            self.assertNotIn(f"CREATE TABLE {other}_tbl", inp.sub_schema.ddl_statements)
        cands = read_jsonl_lf(self.out / "candidates_bird_dev.jsonl")
        self.assertEqual([(c["question_id"], c["sample_idx"], c["seed"]) for c in cands],
                         [(f"test:{i}", s, 42 + 1000 * i + s) for i in range(2) for s in range(4)])
        self.assertEqual([c["exec_match"] for c in cands], [False, True, True, False] * 2)
        self.assertEqual(list(self.out.glob("decision_*")), [])
        with self.assertRaises(FileExistsError):
            self.generate()

        self.score("--v0-predictions", str(v0), "--total-questions", "2")
        matched = read_jsonl_lf(self.out / "v1" / "v1_bird_dev_vs_v0.jsonl")
        self.assertEqual([(m["question_id"], m["v1_ex"], m["v0_ex"]) for m in matched],
                         [("test:0", True, False), ("test:1", True, False)])
        summary = json.loads((self.out / "v1" / "bird_dev_summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["n"], summary["v1_correct"], summary["first_candidate_correct"]), (2, 2, 0))
        self.assertEqual(summary["comparisons"]["v1_vs_v0_bird_dev"]["n"], 2)
        self.assertNotIn("system1_ex", summary)
        with self.assertRaisesRegex(ValueError, "total_questions=1534"):
            self.score()  # the default denominator is the full split

    def write_v0(self, *exec_ok, **extra):
        path = self.root / "v0" / "predictions.jsonl"
        _write_jsonl(path, [dict({"question_id": f"test:{i}", "db_id": f"db_{i}", "pred_sql": "SELECT", "exec_ok": ok,
                                  "ex": ok, "n_calls": 1}, **extra) for i, ok in enumerate(exec_ok)])
        return path

    def test_v0f_subset_equals_the_full_run(self):
        v0 = self.write_v0(True, False)
        self.generate()
        full = read_jsonl_lf(self.out / "candidates_bird_dev.jsonl")
        self.assertNotIn("v0_predictions_sha256", json.loads((self.out / "meta_bird_dev.json").read_text("utf-8")))
        FakeSampler.calls.clear()
        self.generate("--triggered-by", str(v0))  # same --out-dir: goes to its own folder
        self.assertEqual([inp.question for inp, _ in FakeSampler.calls], ["eval q1"] * 4)
        for inp, kw in FakeSampler.calls:
            self.assertEqual(kw, {"num_candidates": 1})
            self.assertNotIn("GOLD", repr(inp))
        sub = self.out / "triggered"
        cands = read_jsonl_lf(sub / "candidates_bird_dev.jsonl")
        self.assertEqual(cands, [c for c in full if c["question_id"] == "test:1"])
        self.assertEqual([c["seed"] for c in cands], [1042, 1043, 1044, 1045])
        meta = json.loads((sub / "meta_bird_dev.json").read_text("utf-8"))
        self.assertEqual(meta["v0_predictions_sha256"], gc.sha256_file(v0))

        self.out = sub
        with patch.dict(evb.V0F_EXPECTED_N, {"bird_dev": 2}):
            self.score("--v0-predictions", str(v0), "--v0f", "--total-questions", "2")
        summary = json.loads((sub / "v1" / "bird_dev_summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["v0f"]["v0f_correct"], summary["v0f"]["n_rescued"]), (2, 1))
        self.assertEqual((summary["v1_ex"], summary["comparisons"]), (None, {}))
        self.assertTrue(summary["v0f"]["v1_comparisons_skipped"])

    def test_v0f_resume_needs_the_same_v0_file(self):
        self.generate("--triggered-by", str(self.write_v0(True, False)))
        for name in ("candidates_bird_dev.jsonl", "gold_error_bird_dev.jsonl", "summary_bird_dev.json"):
            (self.out / "triggered" / name).unlink()  # as if stopped before scoring
        with self.assertRaisesRegex(ValueError, "differs from this run"):
            self.generate("--triggered-by", str(self.write_v0(True, False, latency_s=2.0)))
        FakeSampler.calls.clear()
        self.generate("--triggered-by", str(self.write_v0(True, False)))
        self.assertEqual(FakeSampler.calls, [], "the same file resumes")

    def test_v0f_generation_refusals(self):
        ids = self.root / "ids.txt"
        ids.write_bytes(b"test:0\n")
        flag = ("--triggered-by", str(self.write_v0(True, False)))
        for extra in (["--limit", "1"], ["--ids-file", str(ids)], ["--cpu-mode"]):
            with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, "forbidden"):
                self.generate(*flag, *extra)
        with self.assertRaisesRegex(SystemExit, NB05_S54_CELL_ID):
            self.generate(*flag, env={})
        self.write_v0(True)
        with self.assertRaisesRegex(ValueError, "missing 1 question_ids"):
            self.generate(*flag)
        self.write_v0(True, False, ex=True)
        with self.assertRaisesRegex(ValueError, "AUDIT STOP"):
            self.generate(*flag)
        self.assertEqual(FakeSampler.calls, [])
        self.assertFalse(self.out.exists())

    def test_v0f_nothing_triggered(self):
        v0 = self.write_v0(True, True)
        self.assertEqual(self.generate("--triggered-by", str(v0))["n_candidates"], 0)
        self.out = self.out / "triggered"
        with patch.dict(evb.V0F_EXPECTED_N, {"bird_dev": 2}):
            self.score("--v0-predictions", str(v0), "--v0f", "--total-questions", "2")
        summary = json.loads((self.out / "v1" / "bird_dev_summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["v0f"]["v0f_correct"], summary["v0f"]["n_triggered"]), (2, 0))

    def test_refused_outside_nb05_s54(self):
        _write_jsonl(self.out / "candidates_bird_dev.jsonl", [
            {"question_id": "test:0", "db_id": "db_0", "split": "bird_dev", "sample_idx": 0, "sql": "SELECT 1",
             "exec_match": False}])
        before = sorted(self.out.iterdir())
        for env in ({}, {"NB05_S54_BIRD_DEV": "1"}, {"NB05_CELL_ID": NB05_S54_CELL_ID},
                    {"NB05_S54_BIRD_DEV": "1", "NB05_CELL_ID": "wrong-cell"}):
            for call in (self.generate, functools.partial(self.score, "--total-questions", "2")):
                with self.assertRaisesRegex(SystemExit, NB05_S54_CELL_ID):
                    call(env=env)
        self.assertEqual(FakeSampler.calls, [])
        self.assertEqual(sorted(self.out.iterdir()), before)

    def test_refused_arguments(self):
        ids = self.root / "ids.txt"
        ids.write_bytes(b"test:0\n")
        for extra, message in ((["--limit", "1"], "--limit"), (["--limit", "0"], "--limit"),
                               (["--ids-file", str(ids)], "--ids-file"), (["--cpu-mode"], "--cpu-mode")):
            with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, f"{message}.*forbidden"):
                self.generate(*extra)
        for call in (self.generate, self.score):
            with self.assertRaisesRegex(SystemExit, "--train-data is required"):
                call(train=False)
        with self.assertRaisesRegex(SystemExit, "--split-file is required"):
            self.score(split_file=False)
        with self.assertRaisesRegex(ValueError, "System-1 on bird_dev"):
            self.score("--system1-logits", str(ids))
        self.assertFalse(self.out.exists())

    def test_overlap_and_sprime_checked_before_generation(self):
        _write_jsonl(self.sprime, [{"question_id": "test:0", "db_id": "db_0", "tables": ["alpha_tbl"]}])
        with self.assertRaisesRegex(ValueError, "missing 1 question_ids"):
            self.generate()
        _write_jsonl(self.train, [{"db_id": "db_0", "question": " EVAL  q0", "SQL": "SELECT 1"}])
        for call in (self.generate, self.score):
            with self.assertRaisesRegex(ValueError, "overlap"):
                call()
        self.assertEqual(FakeSampler.calls, [])
        self.assertFalse(self.out.exists())


class TestBirdDevV1Size(unittest.TestCase):
    def test_full_split_only(self):
        rows = [{"question_id": 5000 + i, "db_id": f"db_{i % 11}", "question": f"q{i}", "SQL": "SELECT 1"} for i in range(1534)]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, TestBirdDevV1.GATE):
            path = Path(tmp) / "test.jsonl"
            _write_jsonl(path, rows)
            ids = [f"test:{i}" for i in range(1534)]
            self.assertEqual([r["question_id"] for r in gc.load_input("bird_dev", path)], ids)
            self.assertEqual(evb.load_split_map(str(path), "bird_dev"), [(q, r["db_id"]) for q, r in zip(ids, rows)])
            for bad in (rows[:1533], [dict(r, db_id=f"db_{i % 10}") for i, r in enumerate(rows)]):
                _write_jsonl(path, bad)
                for load in (lambda: gc.load_input("bird_dev", path), lambda: evb.load_split_map(str(path), "bird_dev")):
                    with self.assertRaisesRegex(ValueError, "for bird_dev"):
                        load()


if __name__ == "__main__":
    unittest.main()
