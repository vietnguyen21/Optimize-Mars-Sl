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
from tests.test_screens import PINS, save_valid_checkpoint, tree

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
            kept = {line.strip() for line in new.split("\n")}  # The report of a run stands in the else of the memory check.
            for line in set(old.split("\n")):
                if line.strip() not in kept:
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
            return t97.NotebookHarness.run_all(self, *args, **kwargs)  # Also used by MemoryCheckTests.

    def write_results(self):
        config = dict(schema_mode="sprime", max_steps=888)
        super().write_results()
        for stage in ("m3", "m5-eval"):
            (self.root / "runs" / f"{stage}-m32-{self.screen}-seed44").rename(self.root / "runs" / f"{stage}-{self.screen}-seed44")
        (self.root / "runs" / f"m3-{self.screen}-seed44" / "screen.json").write_text(json.dumps(dict(commit="c" * 40, config=config)))

    def test_an_empty_or_wrong_field_stops_before_drive(self):
        for fields, pattern in ((dict(commit=""), "chưa điền COMMIT"), (dict(cell=""), "chưa điền đúng CELL"),
                                *((dict(cell=cell), "chưa điền đúng CELL") for cell in (
                                    "chat", "chat-seed42", "m3-chat-seed44 ", "chat+trace-seed43", "chat-seed440",
                                    "mem-seed43", "mem-seed44", "mem-seed42 ", "chat-mem-seed42", "schema-len3072-trace-seed42"))):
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


class MemoryCheckTests(t97.NotebookHarness):
    """CELL = 'mem-seed42': the real run_mem3072 writes the files and the final line, a fake runner prints that line."""
    notebook, run_id, run_all = NOTEBOOK, "m3-m35-mem-seed42", M35NotebookTests.run_all
    command = "--seed 42 --screen m35-mem"

    def answer(self, error=None):
        """Output and exit code of run_screen.py for this check."""
        config, out = rs.screen_config("m35-mem"), rs.training_dir(self.root, "m35-mem")

        def train(run_id, env):
            if error:
                raise error
            save_valid_checkpoint(out, 3)
            (out / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (dict(event="config", time_unix=100), *(
                dict(step=step, time_unix=100 + 30 * step, peak_vram_bytes=(8 + step) * 2**30, peak_reserved_bytes=13 * 2**30) for step in (1, 2, 3)),
                dict(event="finished", optimizer_steps=3))))

        def call(function, root, name, *args):
            files = {"longest_rows.jsonl": {}, "longest_rows.json": dict(row_tokens=[3072, 3051], prompt_tokens=3029)}
            if function == "answer_longest_prompt":
                files = {"generation.json": dict(gpu="G-saved", prompt_tokens=3029, output_tokens=55,
                                                 peak_allocated_bytes=5 * 2**30, peak_reserved_bytes=6 * 2**30)}
            for file, value in files.items():
                (self.root / "runs" / self.run_id / file).write_text(json.dumps(value))
        with contextlib.redirect_stdout(io.StringIO()) as text:
            try:
                rs.run_mem3072("m35-mem", config, self.root, dict(commit="c" * 40, code_hash="h"), train, call)
            except SystemExit as exc:
                return [f"{text.getvalue()}{exc}", 1]
        return [text.getvalue(), 0]

    def test_report_without_a_score(self):
        answer = self.answer()
        before = tree(self.root)
        passed, output = self.run_all({"m35-mem": answer}, cell="mem-seed42")
        self.assertEqual((passed, self.calls(), self.drive.flushed), (4, [self.command], 1), output)
        self.assertTrue(output.startswith(f"Run id   : {self.run_id}\n"), output)
        for line in (f"Run id: {self.run_id} (", "Kết quả: MEM3072_OK", f"Runtime và GPU: {t97.RELEASE}, Python 3.12.16, torch 2.11.0+cu128, G-saved",
                     "Commit: " + "c" * 40, "Số bước đã train: 3, giây mỗi bước: [30, 30, 30]", "từ 3051 đến 3072 token",
                     "khi train: cấp phát 11.00 GiB, giữ chỗ 13.00 GiB", "khi sinh câu trả lời: cấp phát 5.00 GiB, giữ chỗ 6.00 GiB",
                     "Prompt dài nhất: 3029 token, câu trả lời cho prompt đó: 55 token (trần 512)", "Đã đo xong m35-mem-seed42."):
            self.assertIn(line, output)
        self.assertTrue(output.splitlines()[-1].startswith("HOÀN TẤT"))
        self.assertNotRegex(output, "DỪNG|m5-eval|cal-A|chấm")
        self.assertEqual(tree(self.root), before)
        with patch.object(rs, "cpu_check") as check, patch.object(sys, "argv", ["run_screen.py", *self.command.split(), "--cpu-check"]):
            rs.main()
        check.assert_called_once_with("m35-mem", 42)

    def test_failures_stop_without_a_report(self):
        failed = self.answer(rs.GpuOutOfMemory("CUDA out of memory. Tried x"))
        self.assertIn(f"\nMEM3072_FAILED {self.run_id} ", failed[0])
        for answer, pattern in ((failed, f"HẾT BỘ NHỚ GPU trong bài đo {self.run_id}.*đã lưu.*gửi Leader"), (["Traceback", 1], "không chạy xong"),
                                (["SCREEN_DONE m35-mem results", 0], "không chạy xong"), (["MEM3072_OK m3-m32-mem3072-seed42 x", 0], "không chạy xong"),
                                (["REFUSED: another session is running x. If it was cut, wait 17 minutes and", 1], "chờ 17 phút")):
            with self.subTest(answer):
                passed, output = self.run_all({"m35-mem": answer}, cell="mem-seed42")
                self.assertEqual((passed, self.drive.flushed), (2, 0))
                self.assertStopped(output, pattern)

    def test_an_unreadable_report_stops(self):
        passed, output = self.run_all({"m35-mem": [f"MEM3072_OK {self.run_id} x", 0]}, cell="mem-seed42")
        self.assertEqual((passed, self.drive.flushed), (3, 0))
        self.assertStopped(output, "memory.json.*gửi Leader")


if __name__ == "__main__":
    unittest.main()
