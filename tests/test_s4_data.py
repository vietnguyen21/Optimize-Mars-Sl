import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.training import s4_data


class TestS4Data(unittest.TestCase):
    def test_join_preserves_ids_and_s2_order(self):
        rows = [dict(question_id=f"grpo_train:{i}", question=f"Q{i}", SQL="SELECT 1", db_id="db")
                for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            source, signal = (Path(tmp) / name for name in ("source.jsonl", "signal.jsonl"))
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            decisions = [dict(question_id=rows[i]["question_id"], n_samples=4, n_correct=i,
                              pass_at_4=i / 4, keep=i in (1, 2)) for i in (2, 0, 1)]
            signal.write_text("".join(json.dumps(row) + "\n" for row in decisions))
            with self.assertRaisesRegex(ValueError, "7639"):
                s4_data.read_approved_s2(source)
            with patch.object(s4_data, "S2_APPROVED_ROWS", 3):
                self.assertEqual(s4_data.apply_pass_at_4(s4_data.read_approved_s2(source), signal), rows[1:])
            decisions[0]["question_id"] = "sft_train:2"
            signal.write_text("".join(json.dumps(row) + "\n" for row in decisions))
            with self.assertRaisesRegex(ValueError, "absent"):
                s4_data.apply_pass_at_4(rows, signal)

    def test_rejects_wrong_sha_and_first_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "grpo_train_filtered.jsonl"
            row = dict(question_id="grpo_train:1", question="Q", SQL="SELECT 1", db_id="db")
            source.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                s4_data.verify_approved_s2_digest(source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(s4_data, "S2_SHA256_PREFIX", digest[:16]):
                self.assertEqual(s4_data.verify_approved_s2_digest(source), digest)
            with patch.object(s4_data, "S2_APPROVED_ROWS", 1):
                with self.assertRaisesRegex(ValueError, "first S2 GRPO question_id"):
                    s4_data.read_approved_s2(source)
