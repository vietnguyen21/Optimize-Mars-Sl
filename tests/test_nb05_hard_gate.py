"""T27: NB05 reads HARD_GATE (default soft) and the evaluation metrics record it; smoke dry run on data/mini."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]

try:
    import src.evaluation.evaluate_end_to_end  # noqa: F401  (needs POSIX `resource`)
    HARNESS_ERROR = None
except ImportError as exc:
    HARNESS_ERROR = exc


def _cell_source(cell_id):
    cells = json.loads((REPO / "notebooks/05_end_to_end_evaluation.ipynb").read_text(encoding="utf-8"))["cells"]
    return "".join(next(c for c in cells if c.get("id") == cell_id)["source"])


@unittest.skipIf(HARNESS_ERROR is not None, f"evaluation harness not importable: {HARNESS_ERROR}")
class TestNotebook05HardGate(unittest.TestCase):
    def _run_cell(self, env):
        with tempfile.TemporaryDirectory() as out, patch.dict(os.environ, env, clear=False):
            if "HARD_GATE" not in env:
                os.environ.pop("HARD_GATE", None)
            paths = SimpleNamespace(device="cpu",
                                    input=lambda key, default: str(REPO / "data/mini" / default) if default != "." else str(REPO / "data/mini"))
            scope = {"os": os, "json": json, "Path": Path, "paths": paths, "SMOKE": True, "SEED": 42,
                     "OUTPUT_DIR": out}
            exec(_cell_source("05-cell-4"), scope)
            return scope["summary"]

    def test_hard_gate_key_reaches_metrics(self):
        self.assertIs(self._run_cell({"HARD_GATE": "true", "NUM_CANDIDATES": "1"})["hard_gate"], True)

    def test_default_is_soft(self):
        self.assertIs(self._run_cell({"NUM_CANDIDATES": "1"})["hard_gate"], False)


if __name__ == "__main__":
    unittest.main()
