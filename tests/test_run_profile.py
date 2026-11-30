"""Tests for scripts/run_profile.py (CPU, fake generator, 662-row fixture on the mini database).

  python -m unittest -v tests.test_run_profile
"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from scripts import profile_pipeline

DB_DIR = "data/mini"
FIELDS = {"baseline", "gpu", "n", "batch", "latency_median_s", "latency_p90_s",
          "peak_vram_gb", "tokens_per_q", "calls_per_q", "commit"}


class FakeGenerator:
    """Records every argument; question q<i> is overlength when i is a multiple of 4."""

    def __init__(self):
        self.calls = []

    def __call__(self, question, schema, evidence):
        self.calls.append((question, schema, evidence))
        overlength = int(question[1:]) % 4 == 0
        return {"sql": "SELECT 1", "tokens_in": 100, "tokens_out": 0 if overlength else 10,
                "overlength": overlength}


class RunProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # src.evaluation imports the POSIX-only resource module; on Windows use a
        # stub for this class only, then unload so other tests see the real platform.
        try:
            import resource  # noqa: F401
        except ImportError:
            sys.modules["resource"] = types.ModuleType("resource")
            cls.addClassCleanup(cls._unload)
        from scripts import run_profile
        cls.rp = run_profile
        from src.evaluation.generator_only import cal_a_300_indices
        cls.cal300 = cal_a_300_indices()

    @staticmethod
    def _unload():
        for name in [n for n in sys.modules
                     if n in ("resource", "scripts.run_profile") or n.split(".")[:2] == ["src", "evaluation"]]:
            del sys.modules[name]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "retrieval_dev.jsonl"
        rows = [{"question": f"q{i}", "db_id": "financial_mini", "evidence": f"e{i}", "SQL": f"GOLD_SQL_{i}"}
                for i in range(662)]
        self.data.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"))
        self.out = Path(self.tmp.name) / "runs" / "m7-profile-b0-seed42"

    def run_profile(self, gen):
        with mock.patch.object(profile_pipeline, "torch", None):
            return self.rp.run_profile(self.data, DB_DIR, gen, self.out, "B0", "abc123")

    def test_measured_warmup_and_fields(self):
        gen = FakeGenerator()
        result = self.run_profile(gen)
        warmup, measured = self.cal300[1:4], self.cal300[::6]
        self.assertEqual(len(measured), 50)
        self.assertEqual([q for q, _, _ in gen.calls], [f"q{i}" for i in warmup + measured])
        self.assertEqual(set(result), FIELDS)
        self.assertEqual((result["n"], result["batch"], result["gpu"]), (50, 1, "cpu"))
        self.assertEqual((result["baseline"], result["commit"]), ("B0", "abc123"))
        overlength = sum(i % 4 == 0 for i in measured)
        self.assertEqual(result["calls_per_q"], (50 - overlength) / 50)
        self.assertEqual(result["tokens_per_q"], 100 + 10 * (50 - overlength) / 50)
        saved = json.loads((self.out / "cal_a300" / "full" / "profile.json").read_text("utf-8"))
        self.assertEqual(saved, result)

    def test_full_schema_and_no_gold(self):
        gen = FakeGenerator()
        self.run_profile(gen)
        for question, schema, evidence in gen.calls:
            self.assertIn("CREATE TABLE", schema)
            self.assertEqual(evidence, "e" + question[1:])
            self.assertNotIn("GOLD_SQL", question + schema + evidence)

    def test_existing_profile_not_overwritten(self):
        path = self.rp.profile_path(self.out)
        path.parent.mkdir(parents=True)
        path.write_text("old", encoding="utf-8")
        gen = FakeGenerator()
        with self.assertRaises(FileExistsError):
            self.run_profile(gen)
        self.assertEqual(path.read_text("utf-8"), "old")
        self.assertEqual(gen.calls, [])

    def test_wrong_row_count_stops(self):
        self.data.write_bytes(b'{"question": "q0", "db_id": "financial_mini"}\n')
        with self.assertRaisesRegex(ValueError, "expected 662"):
            self.run_profile(FakeGenerator())


if __name__ == "__main__":
    unittest.main()
