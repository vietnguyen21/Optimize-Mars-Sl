"""Tests for scripts/filter_arctic.py on a tiny SQLite database (no BIRD needed)."""

import json
import os
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import filter_arctic as fa

SLOW_SQL = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 50000000) "
            "SELECT count(*) FROM c")
ROWS = [
    {"db_id": "mini", "question": "kept", "evidence": "", "SQL": "SELECT name FROM t"},
    {"db_id": "mini", "question": "empty", "evidence": "", "SQL": "SELECT name FROM t WHERE id < 0"},
    {"db_id": "mini", "question": "null row", "evidence": "", "SQL": "SELECT NULL"},
    {"db_id": "mini", "question": "error", "evidence": "", "SQL": "SELECT nope FROM missing_table"},
    {"db_id": "mini", "question": "slow", "evidence": "", "SQL": SLOW_SQL},
    {"db_id": "mini", "question": "kept 2", "evidence": "", "SQL": "SELECT count(*) FROM t"},
]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class FilterArcticTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.db_dir = d / "db"
        self.db_dir.mkdir()
        conn = sqlite3.connect(self.db_dir / "mini.sqlite")
        conn.executescript("CREATE TABLE t (id INTEGER, name TEXT); INSERT INTO t VALUES (1, 'a'), (2, NULL);")
        conn.commit()
        conn.close()
        self.train = d / "train.jsonl"
        write_jsonl(self.train, ROWS)
        self.out = d / "filter" / "arctic_filter.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def run_filter(self, timeout_s=0.05, **kw):
        summary = fa.filter_arctic(str(self.train), str(self.db_dir), str(self.out), timeout_s=timeout_s, **kw)
        return summary, {d["question_id"]: d for d in fa.read_rows(str(self.out))}

    def test_reasons_and_counts(self):
        summary, dropped = self.run_filter()
        self.assertEqual(dropped["train:1"]["reason"], "empty")
        self.assertEqual(dropped["train:1"]["n_rows"], 0)
        self.assertEqual(dropped["train:3"]["reason"], "error")
        self.assertIsNone(dropped["train:3"]["n_rows"])
        self.assertEqual(dropped["train:4"]["reason"], "slow")
        self.assertNotIn("train:0", dropped)
        self.assertNotIn("train:2", dropped, "one row of NULL is not empty (U12)")
        self.assertEqual(summary, dict(summary, n_total=6, n_empty=1, n_slow=1, n_error=1, n_kept=3))
        self.assertEqual(summary["n_kept"] + len(dropped), summary["n_total"])
        for d in dropped.values():
            self.assertEqual(list(d), list(fa.FIELDS), "exactly the QUC 11 fields, in order")
        errors = fa.read_rows(fa.errors_path(str(self.out)))
        self.assertEqual([e["question_id"] for e in errors], ["train:3"])
        self.assertIn("missing_table", errors[0]["error"])
        self.assertFalse(Path(str(self.out) + ".progress.jsonl").exists())

    def test_slow_needs_two_interruptions(self):
        _, dropped = self.run_filter(timeout_s=0.001)
        slow = dropped["train:4"]
        self.assertEqual(slow["reason"], "slow")
        self.assertIsNotNone(slow["gold_runtime_s"])
        self.assertIsNotNone(slow["gold_runtime_rerun_s"], "slow only after a rerun (U33)")
        for qid in ("train:1", "train:3"):
            if dropped[qid]["reason"] != "slow":
                self.assertIsNone(dropped[qid]["gold_runtime_rerun_s"])

    def test_interrupted_once_then_ok_is_kept(self):
        calls = []

        def fake(sql, db_path, timeout_s):
            calls.append(sql)
            if sql == ROWS[0]["SQL"] and calls.count(sql) == 1:
                return False, "interrupted", timeout_s
            return fa.execute_query_safely(sql, db_path, timeout=5.0) + (0.001,)

        with mock.patch.object(fa, "_run", side_effect=fake):
            summary, dropped = self.run_filter(timeout_s=5.0, limit=1)
        self.assertEqual(calls.count(ROWS[0]["SQL"]), 2)
        self.assertEqual(dropped, {})
        self.assertEqual(summary["n_kept"], 1)
        self.assertEqual(summary["n_rerun"], 1)
        self.assertEqual(summary["n_rerun_kept"], 1)

    def test_rerun_error_is_error(self):
        side = [(False, "interrupted", 5.0), (False, "no such table: x", 0.1)]
        with mock.patch.object(fa, "_run", side_effect=side):
            _, dropped = self.run_filter(timeout_s=5.0, limit=1)
        self.assertEqual(dropped["train:0"]["reason"], "error")
        self.assertEqual(dropped["train:0"]["gold_runtime_rerun_s"], 0.1)

    def test_row_ids_kept_after_filter(self):
        self.run_filter()
        out = Path(self.tmp.name) / "train_filtered.jsonl"
        self.assertEqual(fa.write_filtered(str(self.train), str(self.out), str(out)), 3)
        kept = fa.read_rows(str(out))
        self.assertEqual([r["question_id"] for r in kept], ["train:0", "train:2", "train:5"])
        self.assertEqual([r["question"] for r in kept], ["kept", "null row", "kept 2"])
        sft = Path(self.tmp.name) / "sft_train.jsonl"
        write_jsonl(sft, [{"db_id": r["db_id"], "question": r["question"], "answer": r["SQL"]} for r in ROWS])
        sft_out = Path(self.tmp.name) / "sft_filtered.jsonl"
        fa.write_filtered(str(sft), str(self.out), str(sft_out))
        self.assertEqual([r["question_id"] for r in fa.read_rows(str(sft_out))], ["sft_train:0", "sft_train:2", "sft_train:5"])

    def test_write_filtered_rejects_other_line_order(self):
        self.run_filter()
        other = Path(self.tmp.name) / "other.jsonl"
        write_jsonl(other, [dict(r, db_id="x") for r in ROWS])
        with self.assertRaises(ValueError):
            fa.write_filtered(str(other), str(self.out), str(Path(self.tmp.name) / "o.jsonl"))

    def test_resume_after_interruption(self):
        real = fa.check_gold
        n = {"calls": 0}

        def dies_after_two(*a):
            n["calls"] += 1
            if n["calls"] > 2:
                raise KeyboardInterrupt
            return real(*a)

        with mock.patch.object(fa, "check_gold", side_effect=dies_after_two):
            with self.assertRaises(KeyboardInterrupt):
                self.run_filter()
        progress = Path(str(self.out) + ".progress.jsonl")
        self.assertTrue(progress.exists())
        with open(progress, "ab") as f:
            f.write(b'{"i": 2, "reas')  # line cut by a disconnect
        with mock.patch.object(fa, "check_gold", wraps=real) as again:
            summary, _ = self.run_filter()
        self.assertEqual(again.call_count, 4)
        self.assertEqual(summary["n_kept"], 3)

    def test_row_ids_split_on_lf_only(self):
        rows = [dict(ROWS[0], question="a\u2028b"), dict(ROWS[5], question="c\rd")]
        write_jsonl(self.train, rows)
        self.assertEqual(len(fa.read_rows(str(self.train))), 2)
        with open(self.train, "ab") as f:
            f.write(b"\n" + json.dumps(ROWS[0]).encode() + b"\n")
        with self.assertRaises(ValueError):
            fa.read_rows(str(self.train))

    def test_summary_written_by_script(self):
        summary, _ = self.run_filter()
        self.assertEqual(summary["seed"], 42, "QA-T18-04")
        for key in ("commit", "python", "sqlite", "wall_s", "train_sha256", "execute"):
            self.assertIn(key, summary, "QA-T18-02: no field is added by the notebook")
        self.assertEqual(summary["sqlite"], sqlite3.sqlite_version)
        self.assertEqual(summary["train_sha256"], fa.sha256_file(str(self.train)))
        for key in ("dirty", "script_sha256"):
            self.assertIn(key, summary, "QA-T41-05")

    def test_environment_commit_and_dirty(self):
        """QA-T41-05: commit and dirty are written in and outside git; outside git dirty is True."""
        def git(repo, *args):
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                           check=True, capture_output=True)

        outside = fa.environment(self.tmp.name)  # a plain folder, no .git
        self.assertIsNone(outside["commit"])
        self.assertIs(outside["dirty"], True)
        self.assertEqual(outside["script_sha256"], fa.sha256_file(fa.__file__))

        repo = Path(self.tmp.name) / "repo"
        repo.mkdir()
        git(repo, "init", "-q")
        (repo / "a.txt").write_text("a\n")
        self.assertIs(fa.environment(str(repo))["dirty"], True, "no commit yet")
        git(repo, "add", "a.txt")
        git(repo, "commit", "-q", "-m", "a")
        clean = fa.environment(str(repo))
        self.assertRegex(clean["commit"], r"^[0-9a-f]{40}$")
        self.assertIs(clean["dirty"], False)
        (repo / "b.txt").write_text("b\n")  # untracked file counts, as run_stage.code_provenance
        self.assertIs(fa.environment(str(repo))["dirty"], True)
        (repo / "b.txt").unlink()
        (repo / "a.txt").write_text("changed\n")
        self.assertIs(fa.environment(str(repo))["dirty"], True)

        with mock.patch.object(fa.subprocess, "run", side_effect=OSError("no git")):
            no_git = fa.environment(str(repo))
        self.assertEqual((no_git["commit"], no_git["dirty"]), (None, True))

    def test_by_db_lists_every_database(self):
        rows = ROWS + [dict(ROWS[3], db_id=f"db{k}") for k in range(7)]  # 7 more databases with one error each
        write_jsonl(self.train, rows)
        for k in range(7):
            sqlite3.connect(self.db_dir / f"db{k}.sqlite").close()
        summary, _ = self.run_filter()
        by_db = summary["by_db"]
        self.assertEqual(len(by_db), 8, "all databases, not a top 5 (QA-T18-05)")
        self.assertEqual(sum(v["error"] for v in by_db.values()), summary["n_error"])
        self.assertEqual(sum(v["total"] for v in by_db.values()), summary["n_total"] - summary["n_kept"])
        self.assertEqual(next(iter(by_db)), "mini", "most dropped first")
        self.assertEqual(sum(summary["error_kinds"].values()), summary["n_error"])

    def test_write_filtered_needs_train_ids(self):
        self.run_filter()
        rows = fa.read_rows(str(self.out))
        for bad in ("sft_train:1", "cal_b:1", "1", "train:x", "train:-1"):
            other = Path(self.tmp.name) / "bad_filter.jsonl"
            write_jsonl(other, [dict(rows[0], question_id=bad)])
            with self.assertRaises(ValueError, msg=bad):
                fa.write_filtered(str(self.train), str(other), str(Path(self.tmp.name) / "o.jsonl"))

    def test_run_all_writes_everything(self):
        data = Path(self.tmp.name)
        for stem, key in (("sft_train", "answer"), ("grpo_train", "SQL")):
            write_jsonl(data / f"{stem}.jsonl", [{"db_id": r["db_id"], "question": r["question"], key: r["SQL"]} for r in ROWS])
        out, big = data / "runs" / "filter", data / "big"
        summary = fa.run_all(str(data), str(self.db_dir), str(out), str(big), timeout_s=0.05)
        saved = json.loads((out / "arctic_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, summary)
        self.assertEqual({k: v["n"] for k, v in saved["filtered"].items()}, {"train": 3, "sft_train": 3, "grpo_train": 3})
        self.assertTrue((out / "train_filtered.jsonl").exists())
        self.assertTrue((big / "sft_train_filtered.jsonl").exists())
        self.assertTrue((out / "arctic_filter_errors.jsonl").exists())
        self.assertEqual(saved["filtered"]["sft_train"]["sha256"], fa.sha256_file(str(big / "sft_train_filtered.jsonl")))

    def test_run_all_does_not_overwrite(self):
        """QA 05/12: run_all stopped nobody from overwriting a finished run. Any existing output stops it
        before the gold queries run, and the old file is left as it was."""
        data = Path(self.tmp.name)
        for stem, key in (("sft_train", "answer"), ("grpo_train", "SQL")):
            write_jsonl(data / f"{stem}.jsonl", [{"db_id": r["db_id"], "question": r["question"], key: r["SQL"]} for r in ROWS])
        out, big = data / "runs" / "filter", data / "big"
        fa.run_all(str(data), str(self.db_dir), str(out), str(big), timeout_s=0.05)
        for old in (out / "arctic_summary.json", big / "grpo_train_filtered.jsonl", out / "arctic_filter_errors.jsonl"):
            out2, big2 = data / "runs2" / "filter", data / "big2"
            target = Path(str(old).replace(str(out), str(out2)).replace(str(big), str(big2)))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("old\n", encoding="utf-8")
            with mock.patch.object(fa, "check_gold", side_effect=AssertionError("gold ran")):
                with self.assertRaises(FileExistsError, msg=old.name):
                    fa.run_all(str(data), str(self.db_dir), str(out2), str(big2), timeout_s=0.05)
            self.assertEqual(target.read_text(encoding="utf-8"), "old\n")
            target.unlink()
        with self.assertRaises(FileExistsError):  # the same out_dir a second time
            fa.run_all(str(data), str(self.db_dir), str(out), str(big), timeout_s=0.05)
        fa.run_all(str(data), str(self.db_dir), str(out), str(big), timeout_s=0.05, limit=2)  # a try has its own names

    def test_missing_database_stops(self):
        write_jsonl(self.train, [dict(ROWS[0], db_id="absent")])
        with self.assertRaises(FileNotFoundError):
            self.run_filter()


if __name__ == "__main__":
    unittest.main()
