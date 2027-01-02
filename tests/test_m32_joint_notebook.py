"""T106: the notebook of the joint training files, run with a fake builder through the harness of the data notebook."""
import ast
import json
import re
import unittest
from unittest.mock import patch

from scripts import build_screen_data
from tests import test_m32_leader_notebooks as leader
from tests import test_m32_notebook as t97
from tests.test_screen_data import JointWorld

NOTEBOOK, MODEL = leader.FOLDER / "M32_VIET_DATA_GHEP.ipynb", leader.FOLDER / "M32_LEADER_DATA.ipynb"
COMMIT = re.compile(r"^COMMIT = '([0-9a-f]{40}|)'", re.M)


class JointDataTests(leader.DataTests):
    """Also runs the tests of the data notebook that are not replaced here."""
    notebook, run_id = NOTEBOOK, build_screen_data.JOINT_RUN_ID
    FILES = ("sft_schema_len3072.jsonl", "sft_schema_len3072_trace.jsonl", "sft_schema_trace.jsonl", "sft_len3072_trace.jsonl")

    def run_all(self, *args, unset=False, **kwargs):
        line = COMMIT.search(t97.code_cells(NOTEBOOK)[0])[0]
        with patch.object(leader, "CODE", line), patch.object(self, "commit", f"COMMIT = '{'' if unset else self.commit}'"):
            return super().run_all(*args, **kwargs)

    def test_file(self):
        raw = NOTEBOOK.read_text("utf-8")
        notebook, model = json.loads(raw), json.loads(MODEL.read_text("utf-8"))
        self.assertEqual({k: v for k, v in notebook.items() if k != "cells"}, {k: v for k, v in model.items() if k != "cells"})
        self.assertEqual(len({cell["id"] for cell in notebook["cells"]}), 5)
        for cell in notebook["cells"][1:]:
            ast.parse("".join(cell["source"]))
            self.assertEqual((cell["cell_type"], cell["outputs"], cell["execution_count"]), ("code", [], None))
        self.assertRegex(t97.code_cells(NOTEBOOK)[0], COMMIT)
        self.assertNotRegex(raw.lower(), r"bird.?dev|test\.jsonl|[\w.]+@[\w.]+|hf_|m7-m32-data|%")
        text = "".join(notebook["cells"][0]["source"])
        for part in (*self.FILES, "Việt", "bạn", "**CPU**", "2026.07", "DỪNG", "HOÀN TẤT", "Bị ngắt", "COMMIT", self.run_id, "Thời gian chưa đo"):
            self.assertIn(part, text)

    def test_the_first_three_cells_differ_from_the_data_notebook_in_five_places(self):
        changed = [set(new.split("\n")) - set(old.split("\n"))
                   for old, new in zip(t97.code_cells(MODEL)[:3], t97.code_cells(NOTEBOOK)[:3], strict=True)]
        self.assertEqual([len(lines) for lines in changed], [2, 0, 4], changed)
        self.assertIn("'scripts/build_screen_data.py', '--joint'", "".join(changed[2]))

    def test_report_on_success(self):
        world = JointWorld()
        world.setUp()
        self.addCleanup(world.doCleanups)
        report = world.joint()  # Written by the real builder, so the cell reads the real keys.
        folder = self.root / "runs" / self.run_id / self.commit[:12]
        folder.mkdir(parents=True)
        for name in ("report.json", "qa.zip"):
            (folder / name).write_bytes((world.root / "joint" / name).read_bytes())
        passed, output = self.run_all()
        self.assertEqual((passed, self.calls(), self.drive.flushed), (4, ["--joint"], 1), output)
        self.assertEqual(len(report["files"]), 4)
        for name, item in report["files"].items():
            self.assertIn(f"{name}: {item['rows']} dòng trong {item['candidates']} dòng xét, sha256 {item['sha256']}", output)
            self.assertIn(f"Dòng bỏ hẳn: {item['rows_left_out']}, theo database: {item['rows_left_out_by_database']}", output)
        for line in ("Dòng xét: 60", "SQL không đọc được 1, không xác định được cột hoặc khoá nối 1", "HOÀN TẤT"):
            self.assertIn(line, output)


if __name__ == "__main__":
    unittest.main()
