import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from src.training import grpo_reward as reward
from src.training import s4_data


class TestS4GoldCache(unittest.TestCase):
    def fixture(self, project, count, broken=0):
        source, cache = project / "s2.jsonl", project / "gold_cache"
        db = project / "tiny.sqlite"
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE t(x BLOB)")
            conn.execute("INSERT INTO t VALUES (X'00FF')")
        for i in range(count):
            row = dict(question_id=f"grpo_train:{i}", db_id="tiny", question="Q",
                       SQL=f"SELECT x FROM missing_{i}" if i < broken else "SELECT x FROM t")
            with source.open("a") as sf:
                sf.write(json.dumps(row) + "\n")
        return source, cache, db

    def source_checks(self, source, count):
        prefix = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        return patch.multiple(s4_data, S2_APPROVED_ROWS=count, S2_SHA256_PREFIX=prefix)

    def test_membership_and_pass_at_4_use_identical_gold_without_reexecution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, cache, db = self.fixture(root, 3)
            with self.source_checks(source, 3):
                manifest = reward.build_s4_gold_cache(source, root, cache)
                self.assertEqual(manifest["attempted"], 3)
                gold = reward.open_s4_gold_cache(source, cache)
                approved, _ = s4_data.load_verified_s2(source)
                self.assertEqual(gold.select_training_rows(approved), approved)
                with patch.object(reward, "load_gold_rows", side_effect=AssertionError("gold re-executed")):
                    self.assertEqual(reward.build_s4_gold_cache(source, root, cache), manifest)
                    self.assertEqual(gold.score("<answer>SELECT x FROM t</answer>", "grpo_train:0", db), 1.0)
                rows_path = cache / "gold_rows.jsonl"
                rows = list(s4_data.read_jsonl(rows_path))
                self.assertEqual({r["question_id"] for r in rows}, {r["question_id"] for r in approved})
                rows[0]["question_id"] = "test:0"
                rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                manifest["gold_rows_sha256"] = hashlib.sha256(rows_path.read_bytes()).hexdigest()
                (cache / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "non-S2 question_id"):
                    reward.open_s4_gold_cache(source, cache)

    def test_failed_gold_counted_at_u17_and_published_as_diagnostics_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, cache, _ = self.fixture(root, 101, broken=2)
            snapshot = source.read_bytes()
            with self.source_checks(source, 101):
                with self.assertRaisesRegex(reward.GoldErrorRateExceeded, "2/100"):
                    reward.build_s4_gold_cache(source, root, cache)
            self.assertFalse(cache.exists())
            self.assertEqual(snapshot, source.read_bytes())
            rejected, = root.glob("gold_cache-rejected-*")
            self.assertEqual((rejected / "excluded_ids.txt").read_text().splitlines(),
                             ["grpo_train:0", "grpo_train:1"])
            self.assertFalse((rejected / "gold_rows.jsonl").exists())

    def test_exclusions_and_database_changes(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, cache, db = self.fixture(root, 100, broken=1)
            with self.source_checks(source, 100):
                reward.build_s4_gold_cache(source, root, cache)
                gold = reward.open_s4_gold_cache(source, cache)
                rows, _ = s4_data.load_verified_s2(source)
                self.assertEqual(gold.excluded, {"grpo_train:0"})
                self.assertEqual(len(gold.select_training_rows(rows)), 99)
                stat = db.stat()
                os.utime(db, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
                with self.assertRaisesRegex(ValueError, "DB size/mtime mismatch"):
                    gold.validate_db_versions(root)
