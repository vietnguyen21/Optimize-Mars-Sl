"""T112: the notebook of the 16 runs of M35, run with the fake run_screen.py of the T97 test (no Colab, no GPU)."""
import ast
import contextlib
import io
import json
import re
import sys
import types
import unittest
from unittest.mock import patch

from scripts.colab import run_screen as rs
from tests import test_m32_final_notebooks as final
from tests import test_m32_notebook as t97
from tests.test_screens import PINS, tree

NOTEBOOK = final.FOLDER / "M35_CHAY_LUOT.ipynb"
EMPTY = "CELL = ''"


class M35NotebookFile(unittest.TestCase):
    def test_one_file_with_two_empty_fields(self):
        self.assertEqual([p.name for p in final.FOLDER.glob("M35_*")], [NOTEBOOK.name])
        raw, model = NOTEBOOK.read_text("utf-8"), json.loads(final.MODEL.read_text("utf-8"))
        notebook = json.loads(raw)
        self.assertEqual({k: v for k, v in notebook.items() if k != "cells"}, {k: v for k, v in model.items() if k != "cells"})
        self.assertEqual(len({cell["id"] for cell in notebook["cells"]}), 5)
        for cell in notebook["cells"][1:]:
            ast.parse("".join(cell["source"]))
            self.assertEqual((cell["cell_type"], cell["outputs"], cell["execution_count"]), ("code", [], None))
        self.assertEqual(t97.code_cells(NOTEBOOK)[0].count("\nCOMMIT = ''\nCELL = ''  #"), 1)
        self.assertNotRegex(raw.lower(), r"bird.?dev|test\.jsonl|[\w.]+@[\w.]+|hf_|secret|control|-m32-|final-")
        text = "".join(notebook["cells"][0]["source"])
        self.assertNotRegex(text.lower(), rf"\b({'|'.join([*rs.FACTORS, *rs.DIAGNOSTICS])}|rank|bước \d|\d+ bước)\b|%|giờ, chấm")
        for part in ("20 phút", "2026.07", "T4", "DỪNG", "HOÀN TẤT", "Thời gian: **chưa biết**", "watch_fd_thread", "STAGE_SFT_DONE"):
            self.assertIn(part, text)

    def test_the_other_lines_equal_the_final_notebook(self):
        changed = [r"print\(('Run id |f'Run id )|COMMIT = ", r"$^",
                   r"# 3\. |def setting|    return load|  +(done|scored) = |  +p = |    stop\(f'm3-|run\(|print\('\\n",
                   r"need\(|run_dir, |Run id: "]
        for old, new, allowed in zip(t97.code_cells(final.path("THANH")), t97.code_cells(NOTEBOOK), changed, strict=True):
            for line in set(old.split("\n")) - set(new.split("\n")):
                self.assertRegex(line, f"^({allowed})")


class M35NotebookTests(t97.NotebookHarness):
    notebook = NOTEBOOK
    CELL = "chat-len3072-trace-seed44"
    plan = {"m35-chat-len3072-trace": ["SCREEN_DONE m35-chat-len3072-trace results", 0]}
    screen, seed = "m35-chat-len3072-trace", 44
    command = "--seed 44 --screen m35-chat-len3072-trace"

    def run_all(self, *args, cell=CELL, commit=None, **kwargs):
        """The notebook with both fields filled in, as the Leader does."""
        sources = [source.replace("COMMIT = ''", f"COMMIT = '{self.commit if commit is None else commit}'").replace(EMPTY, f"CELL = '{cell}'")
                   for source in t97.code_cells(NOTEBOOK)]
        with patch.object(t97, "code_cells", lambda notebook: sources):
            return super().run_all(*args, **kwargs)

    def write_results(self):
        config = dict(schema_mode="sprime", max_steps=888)
        super().write_results()
        for stage in ("m3", "m5-eval"):
            (self.root / "runs" / f"{stage}-m32-{self.screen}-seed44").rename(self.root / "runs" / f"{stage}-{self.screen}-seed44")
        (self.root / "runs" / f"m3-{self.screen}-seed44" / "screen.json").write_text(json.dumps(dict(commit="c" * 40, config=config)))

    def test_an_empty_or_wrong_field_stops_before_drive(self):
        for fields, pattern in ((dict(commit=""), "chưa điền COMMIT"), (dict(cell=""), "chưa điền đúng CELL"),
                                *((dict(cell=cell), "chưa điền đúng CELL") for cell in (
                                    "chat", "chat-seed42", "m3-chat-seed44 ", "chat+trace-seed43", "chat-seed440"))):
            with self.subTest(fields):
                passed, output = self.run_all(**fields)
                self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
                self.assertStopped(output, pattern)

    def test_a_wrong_runtime_stops_before_drive_and_clone(self):
        for wrong in (dict(torch="2.9.0+cu126"), dict(python="3.13.1"), dict(gpu="Tesla P100"), dict(gpu="")):
            passed, output = self.run_all(**wrong)
            self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
            self.assertStopped(output, "2026.07|T4")

    def test_order_and_report_on_success(self):
        self.write_results()
        passed, output = self.run_all()
        self.assertEqual((passed, self.calls(), self.drive.flushed), (4, [self.command], 1), output)
        run_id = "m35-chat-len3072-trace-seed44"
        self.assertTrue(output.startswith(f"Run id   : m3-{run_id} (chấm: m5-eval-{run_id})\n"), output)
        for line in (f"Run id: m3-{run_id} (chấm: m5-eval-{run_id})", "Commit: " + "c" * 40, "Số bước đã train: 837",
                     "Kết quả cal-A 662: 300 câu đúng / 662", "Số câu trả lời chạm trần 600 token: 62 / 662", "HOÀN TẤT"):
            self.assertIn(line, output)
        self.assertNotIn("DỪNG", output)
        ticks, out = iter([False, True]), io.StringIO()
        with contextlib.redirect_stdout(out):
            self.namespace["watch"](self.screen, types.SimpleNamespace(wait=lambda seconds: next(ticks)))
        self.assertIn("train: bước 2/888", out.getvalue())

    def test_every_cell_reaches_its_own_command_and_final_line(self):
        for name, seed in rs.CELLS.items():
            with patch.object(rs, "JOINT_DATA", PINS):
                config, out = rs.screen_config(name, seed), io.StringIO()
            with patch.multiple(rs, claim_run=lambda *a: contextlib.nullcontext(), finished_checkpoint=lambda *a: "c",
                                evaluate_checkpoint=lambda *a: "results"), contextlib.redirect_stdout(out):
                rs.run_screen(name, config, self.work, dict(commit="c", code_hash="h"), None, None)
            passed, output = self.run_all({name: [out.getvalue(), 0]}, cell=f"{name[4:]}-seed{seed}")
            self.assertEqual(self.calls()[-1], f"--seed {seed} --screen {name}")
            self.assertIn(f"Đã train và chấm xong {name}-seed{seed}.", output)
            self.assertIn(f"Run id   : {rs.train_run_id(name, seed)} (chấm: {rs.evaluation_dir(self.root, name, seed).name})", output)
            with patch.object(rs, "JOINT_DATA", PINS), patch.object(rs, "cpu_check") as check, \
                    patch.object(sys, "argv", ["run_screen.py", *self.calls()[-1].split(), "--cpu-check"]):
                rs.main()
            check.assert_called_once_with(name, seed)

    def test_every_failure_stops_without_a_report(self):
        self.write_results()
        with self.assertRaises(SystemExit) as refused:
            rs.screen_config(self.screen, 43)
        owner = "REFUSED: another session is running x (last heartbeat 4 min ago). If it was cut, wait 17 minutes and run"
        before = tree(self.root)
        for answer, pattern in (([str(refused.exception), 1], "m3-m35-chat-len3072-trace-seed44 .*gửi Leader"), (["nothing", 0], "gửi Leader"),
                                (["SCREEN_DONE m35-chat results", 0], "gửi Leader"), ([owner, 1], "chờ 17 phút, rồi Run all lại"),
                                (["OutOfMemoryError: CUDA out of memory. Tried", 1], "hết bộ nhớ GPU ở m3-m35-chat-len3072-trace-seed44"),
                                (["OwnershipLost: STOPPED: a newer launch now runs x.", 1], "chờ 20 phút, rồi Run all lại")):
            with self.subTest(answer):
                passed, output = self.run_all({self.screen: answer})
                self.assertEqual((passed, self.drive.flushed), (2, 0))
                self.assertStopped(output, pattern)
                self.assertNotIn("Người chạy", output)
        self.assertEqual(tree(self.root), before)

    def test_a_cell_started_by_hand_cannot_skip_a_failed_one(self):
        self.assertEqual(self.run_all(gpu="")[0], 0)
        for start in (1, 2, 3):
            passed, output = self.run_all(start=start)
            self.assertEqual((passed, self.calls()), (0, []))
            self.assertStopped(output, "ô phía trên chưa đạt")


if __name__ == "__main__":
    unittest.main()
