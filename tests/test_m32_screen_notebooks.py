"""T99: the run-all notebooks of three screens, run with the fake run_screen.py of the T97 test (no Colab, no GPU)."""
import ast
import contextlib
import io
import json
from pathlib import Path
import re
import sys
import types
import unittest
from unittest.mock import patch

from scripts.colab import run_screen as rs
from tests import test_m32_notebook as t97

FOLDER = t97.NOTEBOOK.parent
NOTEBOOKS = {"cosine": "M32_THANH_COSINE.ipynb", "rank64": "M32_DUC_RANK64.ipynb", "chat": "M32_HOANG_CHAT.ipynb"}
GB = 2**30
# The only lines a shared cell may have on top of the T97 notebook.
EXTRA = {
    "cosine": ("rates = [", "rate = f'", "Learning rate lớn nhất / cuối: {rate}"),
    "rank64": ("if any(re.search(r'CUDA (error: )?out of memory'", "stop(f'hết bộ nhớ GPU ở m3-m32-{screen}-seed42: "),
    "chat": (),
}


def shared_cells(name):
    """Machine, code, run and report cell of the T97 notebook, rewritten for a screen that has no check20."""
    machine, code, check20, control, report = t97.code_cells()
    disk = name == "rank64"  # One more cell, before the run cell.

    def rewrite(source, *pairs):
        for old, new in pairs:
            assert source.count(old) == 1, f"the T97 notebook no longer holds once: {old}"
            source = source.replace(old, new)
        return source.replace("-m32-control-seed42", f"-m32-{name}-seed42")
    assert control.startswith("# 4. ") and "need('check20')\nrun('control', 838, 'SCREEN_DONE control')\n" in control
    helpers, call = check20.split("run('check20', ")
    assert len(call.splitlines()) == 2, "the T97 notebook does more than run check20 and print"
    return [
        rewrite(machine, ("m3-m32-check20-seed42, rồi ", "")),
        code,
        rewrite(helpers, ("# 3. The 20-step check", f"# {3 + disk}. The {name} screen: training, then cal-A 662"),
                ("log thiếu bước cần so, hoặc Drive", "Drive"), *[("need('code')", "need('disk')")] * disk)
        + f"run('{name}', 838, 'SCREEN_DONE {name}')\nprint('\\nĐã train và chấm xong lần thử {name}. Chờ ô cuối.')",
        rewrite(report, ("# 5. ", f"# {4 + disk}. "), ("need('control')", f"need('{name}')")),
    ]


class ScreenNotebookChecks:
    """Every test of this class runs once per notebook."""
    def setUp(self):
        self.notebook = FOLDER / NOTEBOOKS[self.screen]
        self.plan = {self.screen: [f"SCREEN_DONE {self.screen} results", 0]}
        self.cell_count = 4 + (self.screen == "rank64")
        self.auth = types.SimpleNamespace(authenticate_user=lambda: None)
        self.quota = dict(limit=str(15 * GB), usage="0", usageInDrive="0")
        super().setUp()

    def run_all(self, *args, **kwargs):
        def build(*api):
            self.assertEqual(api, ("drive", "v3"))
            return types.SimpleNamespace(about=lambda: types.SimpleNamespace(get=get))

        def get(fields):
            self.assertEqual(fields, "storageQuota")  # Nothing about the account is asked for.
            return types.SimpleNamespace(execute=lambda: dict(storageQuota=self.quota))
        api = types.ModuleType("googleapiclient.discovery")
        api.build = build
        with patch.dict(sys.modules, {"googleapiclient": types.ModuleType("googleapiclient"),
                                      "googleapiclient.discovery": api}):
            return super().run_all(*args, **kwargs)

    def test_file(self):
        raw = self.notebook.read_text("utf-8")
        notebook, model = json.loads(raw), json.loads(t97.NOTEBOOK.read_text("utf-8"))
        self.assertEqual({k: v for k, v in notebook.items() if k != "cells"},
                         {k: v for k, v in model.items() if k != "cells"})
        self.assertEqual(len({cell["id"] for cell in notebook["cells"]}), self.cell_count + 1)
        for cell in notebook["cells"][1:]:
            ast.parse("".join(cell["source"]))
            self.assertEqual((cell["cell_type"], cell["outputs"], cell["execution_count"]), ("code", [], None))
        self.assertEqual(re.findall(r"\b[0-9a-f]{40}\b", raw), [t97.COMMIT])
        self.assertNotRegex(raw.lower(), r"bird.?dev|test\.jsonl|[\w.]+@[\w.]+|hf_|token|m32-check20|m32-control")
        self.assertEqual(set(re.findall(r"m32-([a-z0-9]+)-seed42", raw)), {self.screen})
        text = "".join(notebook["cells"][0]["source"])
        for part in ("20 phút", "2026.07", "T4", "DỪNG", "HOÀN TẤT", "20 bước đạt",
                     "Exception ignored in atexit callback", "watch_fd_thread", "STAGE_SFT_DONE"):
            self.assertIn(part, text)

    def test_shared_cells_equal_the_t97_notebook(self):
        cells, extra = t97.code_cells(self.notebook), list(EXTRA[self.screen])
        if self.screen == "rank64":
            self.assertTrue(cells.pop(2).startswith("# 3. Free space"))
        for cell, shared in zip(cells, shared_cells(self.screen), strict=True):
            kept = []
            for line in cell.split("\n"):
                if extra and line.strip().startswith(extra[0]):
                    extra.pop(0)
                else:
                    kept.append(line)
            self.assertEqual("\n".join(kept), shared)
        self.assertEqual(extra, [])

    def test_a_wrong_runtime_stops_before_drive_and_clone(self):
        for wrong in (dict(torch="2.9.0+cu126"), dict(python="3.13.1"), dict(gpu="Tesla P100"), dict(gpu="")):
            with self.subTest(wrong):
                passed, output = self.run_all(**wrong)
                self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
                self.assertStopped(output, "2026.07|T4")
                self.assertTrue(output.startswith(f"Run id   : m3-m32-{self.screen}-seed42 "
                                                  f"(chấm: m5-eval-m32-{self.screen}-seed42)\n"), output)

    def test_order_and_report_on_success(self):
        self.write_results()
        passed, output = self.run_all()
        self.assertEqual(passed, self.cell_count, output)
        self.assertEqual((self.calls(), self.drive.flushed), ([f"--screen {self.screen}"], 1))
        marks = [output.index(mark) for mark in ("Run id   :", "SCREEN_DONE", "Người chạy:", "HOÀN TẤT")]
        self.assertEqual(marks, sorted(marks))
        for line in (f"Run id: m3-m32-{self.screen}-seed42 (chấm: m5-eval-m32-{self.screen}-seed42)",
                     "Runtime và GPU: R-meta, Python P-meta, torch T-meta, G-meta", "Commit: " + "c" * 40,
                     "Số câu train dùng / bỏ: 6690 / 949", "Số bước đã train: 837", "Kết quả cal-A 662: 300 câu đúng / 662",
                     "Bộ nhớ GPU cao nhất: train 5.00 GiB, chấm 3.00 GiB"):
            self.assertIn(line, output)
        self.assertEqual("Learning rate" in output, self.screen == "cosine")
        self.assertNotIn("DỪNG", output)

    def test_the_real_final_line_is_the_one_expected(self):
        out = io.StringIO()
        with patch.multiple(rs, claim_run=lambda *a: contextlib.nullcontext(), finished_checkpoint=lambda *a: Path("c"),
                            evaluate_checkpoint=lambda *a: Path("results")), contextlib.redirect_stdout(out):
            rs.run_screen(self.screen, rs.screen_config(self.screen), self.work, dict(commit="c", code_hash="h"), None, None)
        self.write_results()
        self.assertEqual(self.run_all({self.screen: [out.getvalue(), 0]})[0], self.cell_count)

    def test_every_failure_stops_without_a_report_and_run_all_repeats_the_command(self):
        self.write_results()
        lost = "src.training.run_owner.OwnershipLost: STOPPED: a newer launch now runs x."
        refused = "REFUSED: another session is running x (last heartbeat 4 min ago). If it was cut, wait 17 minutes and run"
        for answer, pattern in ((["Traceback", 1], f"m3-m32-{self.screen}-seed42 .*gửi Leader"),
                                (["nothing", 0], "gửi Leader"), ([f"SCREEN_DONE {self.screen}", 1], "gửi Leader"),
                                (["SCREEN_DONE control results", 0], "gửi Leader"),
                                ([refused, 1], "chờ 17 phút, rồi Run all lại"), ([lost, 1], "chờ 20 phút, rồi Run all lại"),
                                ([str(rs.drive_unreadable(Path("c"), OSError(5, "x"))), 1], "vì Drive không đọc được")):
            with self.subTest(answer):
                passed, output = self.run_all({self.screen: answer})
                self.assertEqual((passed, self.drive.flushed), (self.cell_count - 2, 0))
                self.assertStopped(output, pattern)
                self.assertNotIn("Người chạy", output)
        self.assertEqual(self.run_all()[0], self.cell_count)
        self.assertEqual(self.calls(), [f"--screen {self.screen}"] * 8)

    def test_a_cell_started_by_hand_cannot_skip_a_failed_one(self):
        self.assertEqual(self.run_all(gpu="")[0], 0)
        for start in range(1, self.cell_count):
            passed, output = self.run_all(start=start)
            self.assertEqual((passed, self.calls()), (0, []))
            self.assertStopped(output, "ô phía trên chưa đạt")


class CosineTests(ScreenNotebookChecks, t97.NotebookHarness):
    screen = "cosine"

    def test_learning_rates_come_from_the_log(self):
        self.write_results()
        self.assertIn("Learning rate lớn nhất / cuối: log không ghi\n", self.run_all()[1])
        with (self.root / "runs" / "m3-m32-cosine-seed42" / "train" / "sft_jepa_3b" / "metrics.jsonl").open("a") as f:
            for rate in (0.0, 2e-4, 1e-4, 7.79e-10):
                f.write(json.dumps(dict(step=1, learning_rate=rate)) + "\n")
        self.assertIn("Learning rate lớn nhất / cuối: 0.0002 / 7.79e-10\n", self.run_all()[1])


class ChatTests(ScreenNotebookChecks, t97.NotebookHarness):
    screen = "chat"


class Rank64Tests(ScreenNotebookChecks, t97.NotebookHarness):
    screen = "rank64"

    def save(self, *names):
        for name in names:
            folder = self.root / "runs" / "m3-m32-rank64-seed42" / "train" / "sft_jepa_3b" / name
            folder.mkdir(parents=True)
            (folder / "COMPLETE").write_text("complete\n")

    def test_too_little_space_stops_before_the_run(self):
        self.write_results()
        self.save(".damaged-checkpoint-100-20261229T010203Z")  # Set aside: not a checkpoint.
        for usage in (GB + 1, 20 * GB):
            self.quota["usage"] = str(usage)
            passed, output = self.run_all()
            self.assertEqual((passed, self.calls()), (2, []))
            self.assertStopped(output, "cần ít nhất 14 GB")
        self.assertStopped(self.run_all(start=3)[1], "ô phía trên chưa đạt")
        self.quota["usage"] = str(GB)
        self.assertEqual(self.run_all()[0], 5)

    def test_unknown_space_stops_and_names_no_account(self):
        def refuse():
            raise RuntimeError("someone@example.com refused")
        for quota, login in (({}, None), (dict(limit="x", usage="0"), None), (dict(limit=str(15 * GB)), None),
                             (self.quota, refuse)):
            with self.subTest(quota):
                self.quota = quota
                if login:
                    self.auth.authenticate_user = login
                passed, output = self.run_all()
                self.assertEqual((passed, self.calls()), (2, []))
                self.assertStopped(output, "không đọc được dung lượng")
                self.assertNotIn("someone", output)

    def test_no_limit_means_unlimited(self):
        self.write_results()
        self.quota = dict(usage=str(500 * GB))
        self.assertEqual(self.run_all()[0], 5)

    def test_a_started_run_goes_on_and_tells_what_is_needed(self):
        self.write_results()
        self.save("checkpoint-100", "checkpoint-200")
        for quota, warned in ((dict(limit=str(15 * GB), usage=str(14 * GB)), True), ({}, True),
                              (dict(limit=str(15 * GB), usage="0"), False)):
            with self.subTest(quota):
                self.quota = quota
                passed, output = self.run_all()
                self.assertEqual(passed, 5, output)
                self.assertIn("đã có 2 bản lưu, còn cần khoảng 11.2 GB", output)
                self.assertEqual("CHÚ Ý" in output, warned)

    def test_out_of_memory_keeps_the_rank(self):
        # The first line as nbconvert prints it for an error in the kernel of Notebook 02.
        for line in ("\x1b[1;31mOutOfMemoryError\x1b[0m: CUDA out of memory. Tried to allocate 20.00 MiB.",
                     "RuntimeError: CUDA error: out of memory"):
            passed, output = self.run_all(dict(rank64=[f"{line}\nSTAGE_SFT_FAILED", 1]))
            self.assertEqual(passed, 3)
            self.assertStopped(output, "báo Leader, không đổi rank")


if __name__ == "__main__":
    unittest.main()
