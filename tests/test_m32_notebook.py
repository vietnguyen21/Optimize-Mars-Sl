"""T97: the run-all notebook of the 20-step check and the control, run with a fake run_screen.py (no Colab, no GPU)."""
import ast
import contextlib
import importlib.util  # noqa: F401  Loaded before run_all patches sys.modules, else its patch is lost.
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from scripts.colab import run_screen as rs
from src.training import run_owner

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab" / "M32_TINH_DOI_CHUNG.ipynb"
COMMIT = "c67c57e16ccb4139f7dba04b5c357afdc5f4201b"
URL = "https://github.com/vietnguyen21/Optimize-Mars-Sl.git"
RELEASE = "release-colab-external-images_20260715-060047_RC00"
# Real process: it notes its arguments, prints what the test planned and exits with the planned code.
FAKE_RUNNER = """import json, subprocess, sys, time
from pathlib import Path
work = Path(__file__).resolve().parents[4]
with (work / "calls.txt").open("a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
text, code = json.loads((work / "plan.json").read_text())[sys.argv[-1]]
print(text)
if text == "HANG":
    print("PID", subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]).pid)
    time.sleep(60)
sys.exit(code)
"""
PASS = {"check20": ["CHECK20_OK m3-m32-check20-seed42: proof", 0], "control": ["SCREEN_DONE control results", 0]}


def cells(notebook=NOTEBOOK):
    return json.loads(notebook.read_text("utf-8"))["cells"]


def code_cells(notebook=NOTEBOOK):
    return ["".join(c["source"]) for c in cells(notebook) if c["cell_type"] == "code"]


class NotebookFileTests(unittest.TestCase):
    def test_cells_compile_and_hold_no_output(self):
        self.assertEqual(len(code_cells()), 5)
        for cell in cells():
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))

    def test_one_pinned_commit(self):
        source = "\n".join(code_cells())
        self.assertEqual(re.findall(r"^COMMIT = '([0-9a-f]{40})'", source, re.M), [COMMIT])
        self.assertEqual(len(re.findall(r"\b[0-9a-f]{40}\b", source)), 1)
        self.assertEqual(len(re.findall(r"\bCOMMIT\s*=[^=]", source)), 1)

    def test_no_bird_dev(self):
        self.assertNotRegex(NOTEBOOK.read_text("utf-8").lower(), r"bird.?dev|test\.jsonl")


class NotebookHarness(unittest.TestCase):
    """Runs a notebook without Colab; also used for the screen notebooks (test_m32_screen_notebooks.py)."""
    notebook, screen, plan, auth = NOTEBOOK, "control", PASS, None
    schema_mode, seed = "sprime", 42
    code = {"scripts/colab/run_screen.py": FAKE_RUNNER}  # Files of the cloned repository.

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows: git objects are read-only.
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.namespace = {"__name__": "__main__"}
        self.root = self.work / "content" / "drive" / "MyDrive" / "Text2SQL_Colab"
        self.repo = self.work / "content" / "Optimize-Mars-Sl"
        (self.root / "data").mkdir(parents=True)
        origin = self.work / "origin"
        for name, text in self.code.items():
            (origin / name).parent.mkdir(parents=True, exist_ok=True)
            (origin / name).write_text(text, "utf-8")

        def git(*args):
            identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
            return subprocess.run(["git", "-C", str(origin), *identity, *args], check=True, capture_output=True,
                                  text=True).stdout.strip()
        git("init", "-q")
        git("add", "-A")
        git("commit", "-qm", "fake code")
        self.commit = git("rev-parse", "HEAD")
        git("commit", "-qm", "later commit with the notebook", "--allow-empty")
        self.origin = origin

    def run_all(self, plan=None, torch="2.11.0+cu128", python="3.12.16", gpu="Tesla T4", start=0, drive_error=None):
        """Runs the cells in order and stops at the first error, as Run all does. Returns (completed cells, output).

        start: first cell, for a member who starts one by hand. drive_error: the Drive call that raises."""
        (self.work / "plan.json").write_text(json.dumps(plan or self.plan))
        (self.work / "version.py").write_text(f"__version__ = '{torch}'")
        self.drive = types.SimpleNamespace(mounted=0, flushed=0)

        def drive_call(name, counter):
            def call(*args):
                if drive_error == name:
                    raise ValueError(f"{name} failed")
                setattr(self.drive, counter, getattr(self.drive, counter) + 1)
            return call
        self.drive.mount = drive_call("mount", "mounted")
        self.drive.flush_and_unmount = drive_call("flush_and_unmount", "flushed")
        colab = types.ModuleType("google.colab")
        colab.drive, colab.auth = self.drive, self.auth
        google = types.ModuleType("google")
        google.colab = colab
        spec = types.SimpleNamespace(origin=str(self.work / "__init__.py"))
        out, passed = io.StringIO(), 0
        with patch.dict(sys.modules, {"google": google, "google.colab": colab}), contextlib.redirect_stdout(out), \
                patch.dict(os.environ, COLAB_RELEASE_TAG=RELEASE), patch("platform.python_version", lambda: python), \
                patch("importlib.util.find_spec", lambda name: spec), patch("subprocess.getoutput", lambda command: gpu):
            for source in code_cells(self.notebook)[start:]:
                for old, new in ((COMMIT, self.commit), (URL, self.origin.as_posix()),
                                 ("Path('/content/", f"Path('{(self.work / 'content').as_posix()}/")):
                    source = source.replace(old, new)
                try:
                    exec(compile(source, "cell", "exec"), self.namespace)
                except SystemExit:
                    break
                passed += 1
        return passed, out.getvalue()

    def calls(self):
        path = self.work / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def assertStopped(self, output, pattern):
        lines = [line for line in output.splitlines() if line.startswith("DỪNG: ")]
        self.assertEqual(len(lines), 1, output)
        self.assertRegex(lines[0], pattern)

    def write_results(self, correct=300, metrics_ex=None, n=662, torn=b""):
        train, evaluation = (self.root / "runs" / name for name in (
            f"m3-m32-{self.screen}-seed{self.seed}", f"m5-eval-m32-{self.screen}-seed{self.seed}"))
        result = evaluation / "cal_a662" / self.schema_mode
        (train / "train" / "sft_jepa_3b").mkdir(parents=True)
        result.mkdir(parents=True)
        log = [dict(event="config"), dict(step=1, peak_vram_bytes=5 * 2**30), dict(step=2, peak_vram_bytes=None),
               dict(event="finished", optimizer_steps=837, examples=6690, dropped_overlength=949)]  # Not the known values.
        (train / "train" / "sft_jepa_3b" / "metrics.jsonl").write_text(
            "\n".join(map(json.dumps, log[:2])) + '\n{"torn\n' + "\n".join(map(json.dumps, log[2:])) + "\n")
        (train / "screen.json").write_text(json.dumps(dict(commit="c" * 40)))
        for folder, stamps in ((train, ("20261229-010203", "20261229-050607")), (evaluation, ("20261229-080910",))):
            for stamp in stamps:
                (folder / f"launch-{stamp}.json").write_text(json.dumps(dict(started=stamp)))
        (result / "predictions.jsonl").write_bytes(
            "".join(json.dumps(dict(ex=i < correct, peak_vram_bytes=3 * 2**30, tokens_out=i)) + "\n" for i in range(n)).encode() + torn)
        (result / "metrics.json").write_text(json.dumps(dict(n=n, ex=metrics_ex or 100.0 * correct / n)))
        (result / "meta.json").write_text(json.dumps(
            dict(torch="T-meta", gpu="G-meta", max_new_tokens=600, runtime=dict(python="P-meta", colab_release="R-meta"))))
        (result / "cost.json").write_text("{}")


class RunAllTests(NotebookHarness):
    def test_a_wrong_runtime_stops_before_drive_and_clone(self):
        for wrong in (dict(torch="2.9.0+cu126"), dict(python="3.13.1"), dict(gpu="Tesla P100"), dict(gpu="")):
            with self.subTest(wrong):
                passed, output = self.run_all(**wrong)
                self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
                self.assertStopped(output, "2026.07|T4")
                self.assertLess(output.index("m3-m32-control-seed42"), output.index("DỪNG"))
                self.assertIn(self.commit, output)

    def test_an_invisible_data_folder_stops_before_the_clone(self):
        (self.root / "data").rmdir()
        passed, output = self.run_all()
        self.assertEqual((passed, self.repo.exists()), (0, False))
        self.assertStopped(output, "Text2SQL_Colab/data")

    def test_order_and_report_on_success(self):
        self.write_results()
        passed, output = self.run_all()
        self.assertEqual(passed, 5, output)
        self.assertEqual(self.calls(), ["--screen check20", "--screen control"])
        self.assertEqual(self.drive.flushed, 1)
        marks = [output.index(mark) for mark in ("CHECK20_OK", "20 BƯỚC ĐẠT", "SCREEN_DONE", "Người chạy:", "HOÀN TẤT")]
        self.assertEqual(marks, sorted(marks))
        for line in ("Runtime và GPU: R-meta, Python P-meta, torch T-meta, G-meta", "Commit: " + "c" * 40,
                     "Số câu train dùng / bỏ: 6690 / 949", "Số bước đã train: 837", "Kết quả cal-A 662: 300 câu đúng / 662",
                     "Bộ nhớ GPU cao nhất: train 5.00 GiB, chấm 3.00 GiB", "Người chạy: (tự điền)"):
            self.assertIn(line, output)
        self.assertRegex(output, r"20261229-010203 / \d{8}-\d{6} .*chạy lại 1 lần")
        self.assertNotIn("DỪNG", output)

    def test_a_failed_check20_never_starts_the_control(self):
        # The last case exits with 0 but without the final line.
        for answer in (["CHECK20_FAILED: rows", 1], ["CHECK20_OK m3", 1], ["nothing", 0]):
            with self.subTest(answer):
                (self.work / "calls.txt").unlink(missing_ok=True)
                passed, output = self.run_all(dict(PASS, check20=answer))
                self.assertEqual((passed, self.calls()), (2, ["--screen check20"]))
                self.assertStopped(output, "m3-m32-check20-seed42 .*gửi Leader")

    def test_a_failed_control_gives_no_report(self):
        passed, output = self.run_all(dict(PASS, control=["Traceback", 1]))
        self.assertEqual((passed, self.drive.flushed), (3, 0))
        self.assertStopped(output, "m3-m32-control-seed42 .*gửi Leader")
        self.assertNotIn("Người chạy", output)

    def test_run_all_after_a_cut_repeats_the_same_commands(self):
        self.write_results()
        self.assertEqual(self.run_all(dict(PASS, control=["cut", 1]))[0], 3)
        self.assertEqual(self.run_all()[0], 5)
        self.assertEqual(self.calls(), ["--screen check20", "--screen control"] * 2)

    def test_a_changed_clone_is_refused(self):
        self.assertEqual(self.run_all(dict(PASS, check20=["cut", 1]))[0], 2)
        (self.repo / "extra.txt").write_text("x")
        passed, output = self.run_all()
        self.assertEqual((passed, len(self.calls())), (1, 1))
        self.assertStopped(output, "Disconnect and delete runtime")

    def test_a_fresh_owner_tells_how_long_to_wait(self):
        folder = self.work / "run"
        folder.mkdir()
        (folder / "owner.json").write_text(json.dumps(dict(session="other", launch="x", heartbeat=1000.0)))
        with patch.object(run_owner, "SESSION_FILE", self.work / "session"), patch.object(run_owner.time, "time", lambda: 1300.0), \
                self.assertRaises(SystemExit) as refusal, run_owner.owned([folder]):
            pass
        output = self.run_all(dict(PASS, check20=[str(refusal.exception), 1]))[1]  # The real message of the guard.
        self.assertStopped(output, "chờ 16 phút, rồi Run all lại")

    def test_the_stop_button_kills_the_whole_training(self):
        import psutil
        pids = []

        def press_stop(*args, **kwargs):
            if str(args[0]).startswith("PID"):
                pids.append(int(args[0].split()[1]))
                raise KeyboardInterrupt
            print(*args, **kwargs)
        self.namespace["print"] = press_stop
        started = time.monotonic()
        passed, output = self.run_all(dict(PASS, check20=["HANG", 0]))
        self.assertLess(time.monotonic() - started, 30)  # The fake training sleeps for 60 s.
        self.assertEqual((passed, self.calls()), (2, ["--screen check20"]))
        self.assertStopped(output, "Disconnect and delete runtime, rồi Run all lại .*20 phút")
        psutil.wait_procs([psutil.Process(pid) for pid in pids if psutil.pid_exists(pid)], timeout=10)
        self.assertFalse(psutil.pid_exists(pids[0]))

    def test_progress_lines_come_from_the_result_files(self):
        self.write_results()
        partial = self.root / "runs" / "m5-eval-m32-control-seed42" / "cal_a662" / "sprime" / "generations.partial.jsonl"
        partial.write_text('{"a": 1}\n{"a": 2}\n{"a"')
        self.run_all()
        ticks, out = iter([False, True]), io.StringIO()
        with contextlib.redirect_stdout(out):
            self.namespace["watch"]("control", 838, types.SimpleNamespace(wait=lambda seconds: next(ticks)))
        self.assertIn("train: bước 2/838 | chấm: 2/662 câu", out.getvalue())

    def test_a_lost_run_tells_to_close_or_wait(self):
        folder, lost = self.work / "run", []
        folder.mkdir()
        owner = folder / "owner.json"
        environment = {run_owner.ENV: json.dumps(dict(launch="mine", folders=[str(folder)]))}
        for content in (dict(session="s", launch="other", heartbeat=time.time()),  # A newer launch.
                        dict(session="s", launch="mine", heartbeat=0), "torn",  # Silent for long; unreadable.
                        dict(session="s", launch="mine", heartbeat=time.time(), released=True)):
            owner.write_text(json.dumps(content))
            with patch.dict(os.environ, environment), self.assertRaises(run_owner.OwnershipLost) as error:
                run_owner.check_owner(wait_s=0)
            lost.append(str(error.exception))
        self.assertEqual(len({text[:25] for text in lost}), 4, lost)
        for text in lost:
            for line in (f"src.training.run_owner.OwnershipLost: {text}", f"\x1b[0;31mOwnershipLost\x1b[0m: {text}"):
                with self.subTest(line):
                    output = self.run_all(dict(PASS, check20=[line, 1]))[1]
                    self.assertStopped(output, "tắt máy này.*chờ 20 phút, rồi Run all lại")
        output = self.run_all(dict(PASS, check20=[f"heartbeat: {lost[2]}\nCUDA out of memory", 1]))[1]
        self.assertStopped(output, "gửi Leader")

    def check20_answer(self, resumed_loss):
        """Final text and exit code of the real run_check20 on a log whose resumed launch has these losses."""
        launches = [{10: 0.5, 11: 0.4, 12: 0.3}, {**resumed_loss, 20: 0.1}]
        log = [row for losses in launches for row in (
            dict(event="config", config=dict(examples=6697, dropped_overlength=942)),
            *(dict(step=step, loss=loss, optimizer_updated=True) for step, loss in losses.items()))]
        out = io.StringIO()
        with patch.multiple(rs, claim_run=lambda *a: contextlib.nullcontext(), read_metrics=lambda out: log,
                            finished_checkpoint=lambda *a: Path("checkpoint-20")), contextlib.redirect_stdout(out):
            try:
                rs.run_check20(rs.screen_config("check20"), self.work / "none", {"commit": "c", "code_hash": "h"},
                               lambda *a: None)
            except SystemExit as exc:
                return [str(exc), 1]
        return [out.getvalue().strip(), 0]

    def test_the_real_check20_endings(self):
        for resumed, start, passed, pattern in (({11: 0.4, 12: 0.3}, "CHECK20_OK m3-m32-check20-seed42: ", 5, None),
                                                ({11: 0.4, 12: 0.9}, "CHECK20_FAILED: loss", 2, "không xoá gì.*gửi Leader"),
                                                ({11: 0.4}, "CHECK20_INCOMPLETE: ", 2, "Bấm Run all lại.*hai lần .*gửi Leader")):
            with self.subTest(start):
                answer = self.check20_answer(resumed)
                self.assertTrue(answer[0].startswith(start) or f"\n{start}" in answer[0], answer)
                if pattern is None:
                    self.assertIn("loss before / after the resume: step 11 0.400000 / 0.400000", answer[0])
                    self.write_results()
                result = self.run_all(dict(PASS, check20=answer))
                self.assertEqual(result[0], passed, result[1])
                if pattern:
                    self.assertStopped(result[1], pattern)

    def test_an_unreadable_drive_asks_for_run_all_again(self):
        text = str(rs.drive_unreadable(Path("checkpoint-10"), OSError(5, "Input/output error")))
        for screen, passed in (("check20", 2), ("control", 3)):
            result = self.run_all(dict(PASS, **{screen: [text, 1]}))
            self.assertEqual(result[0], passed)
            self.assertStopped(result[1], "Bấm Run all lại, không cần chờ")

    def test_folders_set_aside_change_neither_report_nor_progress(self):
        def report_and_progress():
            output, ticks, out = self.run_all()[1], iter([False, True]), io.StringIO()
            with contextlib.redirect_stdout(out):
                self.namespace["watch"]("control", 838, types.SimpleNamespace(wait=lambda seconds: next(ticks)))
            return output, out.getvalue()
        self.write_results()
        train = self.root / "runs" / "m3-m32-control-seed42" / "train" / "sft_jepa_3b"
        sprime = self.root / "runs" / "m5-eval-m32-control-seed42" / "cal_a662" / "sprime"
        before = report_and_progress()
        self.assertIn("300 câu đúng / 662", before[0])
        for path in (train / "checkpoint-800", sprime):
            for label in ("damaged", "replaced"):
                aside = path.with_name(f".{label}-{path.name}-20261229T010203Z")
                aside.mkdir()
                for name in ("metrics.jsonl", "predictions.jsonl", "generations.partial.jsonl", "launch-20250101-000000.json"):
                    (aside / name).write_text('{"ex": true, "step": 5, "peak_vram_bytes": 99999999999}\n')
        (sprime / ".damaged-predictions.jsonl-20261229T010203Z").write_text('{"ex": true}\n')
        self.assertEqual(report_and_progress(), before)

    def test_another_commit_in_a_clean_clone_is_refused(self):
        self.run_all(dict(PASS, check20=["cut", 1]))
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm",
                        "other", "--allow-empty"], check=True)
        real = subprocess.run

        def without_checkout(command, **kwargs):
            return real(["git", "--version"] if "checkout" in command else command, **kwargs)
        with patch("subprocess.run", without_checkout):
            passed, output = self.run_all()
        self.assertEqual((passed, len(self.calls())), (1, 1))
        self.assertStopped(output, "Disconnect and delete runtime")

    def test_a_cell_started_by_hand_cannot_skip_a_failed_one(self):
        self.write_results()
        self.assertEqual(self.run_all(dict(PASS, check20=["CHECK20_FAILED", 1]))[0], 2)
        for start in (3, 4):  # The control, the report.
            passed, output = self.run_all(start=start)
            self.assertEqual((passed, self.calls()), (0, ["--screen check20"]))
            self.assertStopped(output, "ô phía trên chưa đạt")
        self.assertEqual(self.run_all(gpu="")[0], 0)
        for start in (1, 2, 3, 4):
            passed, output = self.run_all(start=start)
            self.assertEqual((passed, self.calls()), (0, ["--screen check20"]))
            self.assertStopped(output, "ô phía trên chưa đạt")

    def test_a_failed_mount_stops_before_the_clone(self):
        passed, output = self.run_all(drive_error="mount")
        self.assertEqual((passed, self.repo.exists()), (0, False))
        self.assertStopped(output, "chưa kết nối được Drive .mount failed")

    def test_a_failed_flush_is_not_reported_as_done(self):
        self.write_results()
        passed, output = self.run_all(drive_error="flush_and_unmount")
        self.assertEqual(passed, 4)
        self.assertStopped(output, "chưa lưu hết lên Drive .flush_and_unmount failed")
        self.assertNotIn("HOÀN TẤT", output)

    def test_incomplete_results_give_no_report(self):
        torn = '{"pred_sql": "ế'.encode()[:-1]  # Cut inside a UTF-8 character.
        self.write_results(correct=0, n=661, torn=torn)  # EX is 0 for both sizes: only the count shows it.
        passed, output = self.run_all()
        self.assertEqual(passed, 4)
        self.assertStopped(output, "thiếu câu")
        self.assertNotIn("Người chạy", output)

    def test_a_line_torn_inside_a_character_is_skipped(self):
        self.write_results(torn='{"pred_sql": "ế'.encode()[:-1])
        passed, output = self.run_all()
        self.assertEqual(passed, 5, output)
        self.assertIn("300 câu đúng / 662", output)

    def test_results_that_disagree_give_no_report(self):
        self.write_results(metrics_ex=50.0)
        passed, output = self.run_all()
        self.assertEqual((passed, self.drive.flushed), (4, 0))
        self.assertStopped(output, "không khớp")
        self.assertNotIn("câu đúng / 662", output)


if __name__ == "__main__":
    unittest.main()
