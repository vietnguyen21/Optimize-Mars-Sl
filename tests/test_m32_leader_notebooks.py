"""T98 phase B1: the two notebooks of the Leader, run with fake scripts through the harness of the T97 test."""
import ast
import json
import re
import shutil
import subprocess
import types
import unittest
from unittest.mock import patch

from scripts import build_screen_data
from scripts.colab import run_screen as rs
from src.training import screen_data
from tests import test_m32_notebook as t97

FOLDER = t97.NOTEBOOK.parent
CODE = "47afcf1b0b268ad4f18faa2b0f1c568c9b2fff7f"  # The code commit that passed qa.


class LeaderNotebookChecks:
    def run_all(self, *args, unset=False, **kwargs):
        with patch.object(t97, "COMMIT", CODE), patch.object(self, "commit", "CHUA_DIEN" if unset else self.commit):
            return super().run_all(*args, **kwargs)

    def test_file(self):
        raw = self.notebook.read_text("utf-8")
        notebook = json.loads(raw)
        model = json.loads((FOLDER / "M32_HOANG_CHAT.ipynb").read_text("utf-8"))
        self.assertEqual((notebook["nbformat"], notebook["nbformat_minor"]), (model["nbformat"], model["nbformat_minor"]))
        self.assertEqual(notebook["metadata"]["colab"]["runtime_attributes"], dict(runtime_version="2026.07"))
        self.assertEqual(notebook["metadata"].get("accelerator"), self.accelerator)
        self.assertEqual(len({cell["id"] for cell in notebook["cells"]}), 5)
        for cell in notebook["cells"][1:]:
            ast.parse("".join(cell["source"]))
            self.assertEqual((cell["cell_type"], cell["outputs"], cell["execution_count"]), ("code", [], None))
        self.assertEqual("".join(notebook["cells"][2]["source"]), "".join(model["cells"][2]["source"]))  # Fetches the code.
        self.assertEqual(re.findall(r"^COMMIT = '(\w+)'", t97.code_cells(self.notebook)[0], re.M), [CODE])
        self.assertEqual(re.findall(r"\b[0-9a-f]{40}\b", raw), [CODE])
        self.assertNotRegex(raw.lower(), r"bird.?dev|test\.jsonl|[\w.]+@[\w.]+|hf_")
        text = "".join(notebook["cells"][0]["source"])
        for part in ("2026.07", "DỪNG", "HOÀN TẤT", "Bị ngắt", "COMMIT", self.run_id):
            self.assertIn(part, text)

    def test_nothing_starts_without_a_commit(self):
        passed, output = self.run_all(unset=True)
        self.assertEqual((passed, self.drive.mounted, self.calls()), (0, 0, []))
        self.assertStopped(output, "chưa điền COMMIT")

    def test_a_cell_started_by_hand_cannot_skip_a_failed_one(self):
        self.assertEqual(self.run_all(python="3.13.1")[0], 0)
        for start in (1, 2, 3):
            passed, output = self.run_all(start=start)
            self.assertEqual((passed, self.calls()), (0, []))
            self.assertStopped(output, "ô phía trên chưa đạt")


class Mem3072Tests(LeaderNotebookChecks, t97.NotebookHarness):
    notebook, screen, accelerator = FOLDER / "M32_LEADER_MEM3072.ipynb", "mem3072", "GPU"
    run_id = "m3-m32-mem3072-seed42"
    plan = dict(mem3072=["MEM3072_OK m3-m32-mem3072-seed42 memory.json", 0])

    def save(self):
        folder = self.root / "runs" / self.run_id
        folder.mkdir(parents=True)
        (folder / "memory.json").write_text(json.dumps(dict(
            result="MEM3072_OK", row_tokens=[3072, 3051], prompt_tokens=3040,
            training=dict(steps=[1, 2, 3], seconds_per_step=[31.0, 30.0, 40.0], peak_allocated_bytes=11 * 2**30,
                          peak_reserved_bytes=12 * 2**30),
            generation=dict(gpu="G-saved", prompt_tokens=3040, output_tokens=55, peak_allocated_bytes=5 * 2**30,
                            peak_reserved_bytes=6 * 2**30))))

    def test_report_on_success(self):
        self.save()
        passed, output = self.run_all()
        self.assertEqual((passed, self.calls(), self.drive.flushed), (4, ["--screen mem3072"], 1), output)
        for line in ("GPU: G-saved", "từ 3051 đến 3072 token", "cấp phát cao nhất 11.00 GiB, giữ chỗ cao nhất 12.00 GiB",
                     "[31.0, 30.0, 40.0]", "prompt 3040 token, viết 55 token, cấp phát 5.00 GiB, giữ chỗ 6.00 GiB", "HOÀN TẤT"):
            self.assertIn(line, output)

    def test_wrong_machine_stops_first(self):
        for wrong in (dict(torch="2.9.0+cu126"), dict(torch="2.11.0+cpu"), dict(gpu="Tesla P100"), dict(gpu="")):
            passed, output = self.run_all(**wrong)
            self.assertEqual((passed, self.drive.mounted, self.calls()), (0, 0, []))
            self.assertStopped(output, "2026.07|T4")

    def test_failures(self):
        failed = f"MEM3072_FAILED {self.run_id} memory.json: CUDA out of memory"
        for answer, pattern in (([failed, 1], "HẾT BỘ NHỚ GPU.*đóng"), (["Traceback", 1], "không chạy xong"),
                                (["nothing", 0], "không chạy xong"),
                                ([str(rs.drive_unreadable(self.root, OSError(5, "x"))), 1], "vì Drive không đọc được"),
                                (["REFUSED: another session is running x. If it was cut, wait 17 minutes and", 1], "chờ 17 phút")):
            with self.subTest(answer):
                passed, output = self.run_all(dict(mem3072=answer))
                self.assertEqual((passed, self.drive.flushed), (2, 0))
                self.assertStopped(output, pattern)


class DataTests(LeaderNotebookChecks, t97.NotebookHarness):
    notebook, accelerator, run_id = FOLDER / "M32_LEADER_DATA.ipynb", None, build_screen_data.RUN_ID
    plan = dict(data=["SCREEN_DATA_DONE folder", 0])
    code = {"scripts/build_screen_data.py": t97.FAKE_RUNNER.replace("parents[4]", "parents[3]").replace("sys.argv[-1]", '"data"'),
            "requirements/kaggle-core.txt": "sqlglot==26.16.4\n"}

    def setUp(self):
        super().setUp()
        self.free, self.pip, self.pips = 100, 0, []

    def run_all(self, *args, **kwargs):
        real = subprocess.run

        def run(command, **options):
            if "pip" in command:  # Nothing is installed by a test.
                self.pips.append(command[command.index("install"):])
                return subprocess.CompletedProcess(command, self.pip)
            return real(command, **options)
        with patch("subprocess.run", run), patch.object(
                shutil, "disk_usage", lambda path: types.SimpleNamespace(free=self.free * 1e9)):
            return super().run_all(*args, **dict(dict(torch="2.11.0+cpu", gpu=""), **kwargs))

    def save(self):
        folder = self.root / "runs" / self.run_id / self.commit[:12]
        folder.mkdir(parents=True)
        steps = dict.fromkeys(name for name, _ in screen_data.rich_schema.STEPS)
        (folder / "report.json").write_text(json.dumps(dict(
            code=dict(commit=self.commit), input=dict(kept=6697, dropped=942),
            files={"sft_schema.jsonl": dict(rows=6697, sha256="aa"), "sft_trace.jsonl": dict(rows=6697, sha256="bb")},
            schema=dict(rows_over_limit_after_step=dict(zip(steps, (851, 1, 0))), limit=3072, tables_without_description_file=["a.b"]),
            trace=dict(with_trace=6616, unparsable=1, unresolved=25, over_2048=55, longest_completion=381, output_cap=512))))
        (folder / "qa.zip").write_bytes(b"x" * 2_000_000)

    def test_report_on_success(self):
        self.save()
        for torch in ("2.11.0+cpu", "2.11.0+cu128"):
            passed, output = self.run_all(torch=torch)
            self.assertEqual((passed, self.drive.flushed), (4, 1), output)
        self.assertEqual((self.calls(), self.pips[0]), (["", ""], ["install", "-q", "-r", "requirements/kaggle-core.txt", "peft==0.15.2"]))
        for line in ("6697 / 942", "851", "['a.b']", "6616 dòng có", "đọc được 1,", "khoá nối 25,", "2.048 token 55", "381 token", "tính ra: 512",
                     "sft_trace.jsonl: 6697 dòng, sha256 bb", "qa.zip: 2 MB", "HOÀN TẤT"):
            self.assertIn(line, output)

    def test_wrong_machine_stops_first(self):
        for wrong, free, pattern in ((dict(torch="2.9.0+cpu"), 100, "2026.07"), (dict(python="3.13.1"), 100, "2026.07"),
                                     ({}, 40, "cần khoảng 60 GB")):
            self.free = free
            passed, output = self.run_all(**wrong)
            self.assertEqual((passed, self.drive.mounted, self.calls()), (0, 0, []))
            self.assertStopped(output, pattern)

    def test_failures(self):
        for answer, pattern in ((["frozen sha256; stop and report", 1], "chưa tạo xong dữ liệu"), (["nothing", 0], "chưa tạo xong"),
                                (["REFUSED: another session is running x. If it was cut, wait 17 minutes and", 1], "chờ 17 phút")):
            with self.subTest(answer):
                passed, output = self.run_all(dict(data=answer))
                self.assertEqual((passed, self.drive.flushed), (2, 0))
                self.assertStopped(output, pattern)
        self.pip = 1
        passed, output = self.run_all()
        self.assertEqual((passed, len(self.calls())), (2, 3))
        self.assertStopped(output, "không cài được thư viện")


if __name__ == "__main__":
    unittest.main()
