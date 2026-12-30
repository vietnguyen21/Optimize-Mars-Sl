"""T99, T98 phase B2: the run-all notebooks of the screens, run with the fake run_screen.py of the T97 test (no Colab, no GPU)."""
import ast
import contextlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

from scripts.colab import run_screen as rs
from tests import test_m32_notebook as t97
from tests.test_screens import save_valid_checkpoint, tree, write_results

FOLDER = t97.NOTEBOOK.parent
NOTEBOOKS = {"cosine": "M32_THANH_COSINE.ipynb", "rank64": "M32_DUC_RANK64.ipynb", "chat": "M32_HOANG_CHAT.ipynb",
             "epoch2": "M32_DUC_EPOCH2.ipynb", "schema": "M32_VIET_SCHEMA.ipynb", "trace": "M32_TRANG_TRACE.ipynb",
             "len3072": "M32_THU_LEN3072.ipynb"}
CONTROLS = {43: "M32_THANH_CONTROL43.ipynb", 44: "M32_TINH_CONTROL44.ipynb"}
CODE = "CHUA_DIEN"  # COMMIT of the notebooks of phase B2 and of the controls; the Leader writes the commit there and here after qa.
UNSET = "CHUA_DIEN"
GB = 2**30
# The only lines a shared cell may have on top of the T97 notebook.
PHASE_B = ("if not re.fullmatch('[0-9a-f]{40}', COMMIT): stop(", "if any(re.search(r'CUDA (error: )?out of memory'",
           "stop(f'hết bộ nhớ GPU ở m3-m32-{screen}-seed42. ", "cap = meta.get(", "at_cap = sum(", "Số câu trả lời chạm trần")
EXTRA = {
    "cosine": ("rates = [", "rate = f'", "Learning rate lớn nhất / cuối: {rate}"),
    "rank64": ("if any(re.search(r'CUDA (error: )?out of memory'", "stop(f'hết bộ nhớ GPU ở m3-m32-{screen}-seed42: "),
    "chat": (),
    "epoch2": (),
    "schema": PHASE_B,
    "trace": PHASE_B,
    "len3072": PHASE_B,
    "control": PHASE_B[:1],
}
# One more cell before the run cell: the name it passes and its first line.
OWN_CELL = {"rank64": ("disk", "# 3. Free space"), "epoch2": ("control", "# 3. The control must be finished")}


def shared_cells(name, seed=42):
    """Machine, code, run and report cell of the T97 notebook, rewritten for a screen that has no check20."""
    machine, code, check20, control, report = t97.code_cells()
    own, steps = OWN_CELL.get(name), rs.screen_config(name)["max_steps"]
    more = bool(own)
    # epoch2 counts its steps from the 838 of the control.
    progress = [("{done[-1] if done else 0}", "{done[-1] if done else 838}")] if name == "epoch2" else []
    total = [("{end.get('optimizer_steps', FILL)}",
              "{end.get('optimizer_steps', FILL)} (tính cả 838 bước của bản đối chứng)")] if name == "epoch2" else []

    mode = [("/sprime/generations", "/sprime_rich/generations")] if name == "schema" else []
    command = [("'--screen', screen]", f"'--seed', '{seed}', '--screen', screen]")] if seed != 42 else []
    title = f"The control with seed {seed}" if seed != 42 else f"The {name} screen"
    done = f"bản đối chứng seed {seed}" if seed != 42 else f"lần thử {name}"
    result = [("'cal_a662/sprime'", "'cal_a662/sprime_rich'")] if name == "schema" else []

    def rewrite(source, *pairs):
        for old, new in pairs:
            assert source.count(old) == 1, f"the T97 notebook no longer holds once: {old}"
            source = source.replace(old, new)
        return source.replace("-m32-control-seed42", f"-m32-{name}-seed42").replace("-seed42", f"-seed{seed}")
    assert control.startswith("# 4. ") and "need('check20')\nrun('control', 838, 'SCREEN_DONE control')\n" in control
    helpers, call = check20.split("run('check20', ")
    assert len(call.splitlines()) == 2, "the T97 notebook does more than run check20 and print"
    return [
        rewrite(machine, ("m3-m32-check20-seed42, rồi ", "")),
        code,
        rewrite(helpers, ("# 3. The 20-step check", f"# {3 + more}. {title}: training, then cal-A 662"),
                ("log thiếu bước cần so, hoặc Drive", "Drive"), *progress, *mode, *command,
                *([("need('code')", f"need('{own[0]}')")] if own else []))
        + f"run('{name}', {steps}, 'SCREEN_DONE {name}')\nprint('\\nĐã train và chấm xong {done}. Chờ ô cuối.')",
        rewrite(report, ("# 5. ", f"# {4 + more}. "), ("need('control')", f"need('{name}')"), *total, *result),
    ]


class ScreenNotebookChecks:
    """Every test of this class runs once per notebook."""
    ready = "20 bước đạt"  # The news the member waits for.
    pinned, private = t97.COMMIT, "|token|m32-control"

    def setUp(self):
        self.notebook = FOLDER / (NOTEBOOKS[self.screen] if self.seed == 42 else CONTROLS[self.seed])
        self.command = f"--screen {self.screen}" if self.seed == 42 else f"--seed {self.seed} --screen {self.screen}"
        self.plan = {self.screen: [f"SCREEN_DONE {self.screen} results", 0]}
        self.cell_count = 4 + (self.screen in OWN_CELL)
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
        self.assertEqual(re.findall(r"\b[0-9a-f]{40}\b", raw), [self.pinned] if self.pinned != UNSET else [])
        self.assertEqual(re.findall(r"^COMMIT = '(\w+)'", t97.code_cells(self.notebook)[0], re.M), [self.pinned])
        self.assertNotRegex(raw.lower(), r"bird.?dev|test\.jsonl|[\w.]+@[\w.]+|hf_|m32-check20" + self.private)
        self.assertEqual(set(re.findall(r"m32-([a-z0-9]+-seed\d+)", raw)), {f"{self.screen}-seed{self.seed}"})
        text = "".join(notebook["cells"][0]["source"])
        for part in ("20 phút", "2026.07", "T4", "DỪNG", "HOÀN TẤT", self.ready,
                     "Exception ignored in atexit callback", "watch_fd_thread", "STAGE_SFT_DONE"):
            self.assertIn(part, text)

    def test_shared_cells_equal_the_t97_notebook(self):
        cells, extra = t97.code_cells(self.notebook), list(EXTRA[self.screen])
        t97_commit_line = f"COMMIT = '{t97.COMMIT}'"  # test_file checks the commit itself.
        if self.screen in OWN_CELL:
            self.assertTrue(cells.pop(2).startswith(OWN_CELL[self.screen][1]))
        for cell, shared in zip(cells, shared_cells(self.screen, self.seed), strict=True):
            kept = []
            for line in cell.split("\n"):
                if extra and line.strip().startswith(extra[0]):
                    extra.pop(0)
                else:
                    kept.append(t97_commit_line if line.startswith("COMMIT = ") else line)
            self.assertEqual("\n".join(kept), shared)
        self.assertEqual(extra, [])

    def test_a_wrong_runtime_stops_before_drive_and_clone(self):
        for wrong in (dict(torch="2.9.0+cu126"), dict(python="3.13.1"), dict(gpu="Tesla P100"), dict(gpu="")):
            with self.subTest(wrong):
                passed, output = self.run_all(**wrong)
                self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
                self.assertStopped(output, "2026.07|T4")
                self.assertTrue(output.startswith(f"Run id   : m3-m32-{self.screen}-seed{self.seed} "
                                                  f"(chấm: m5-eval-m32-{self.screen}-seed{self.seed})\n"), output)

    def test_order_and_report_on_success(self):
        self.write_results()
        passed, output = self.run_all()
        self.assertEqual(passed, self.cell_count, output)
        self.assertEqual((self.calls(), self.drive.flushed), ([self.command], 1))
        marks = [output.index(mark) for mark in ("Run id   :", "SCREEN_DONE", "Người chạy:", "HOÀN TẤT")]
        self.assertEqual(marks, sorted(marks))
        for line in (f"Run id: m3-m32-{self.screen}-seed{self.seed} (chấm: m5-eval-m32-{self.screen}-seed{self.seed})",
                     "Runtime và GPU: R-meta, Python P-meta, torch T-meta, G-meta", "Commit: " + "c" * 40,
                     "Số câu train dùng / bỏ: 6690 / 949", "Số bước đã train: 837", "Kết quả cal-A 662: 300 câu đúng / 662",
                     "Bộ nhớ GPU cao nhất: train 5.00 GiB, chấm 3.00 GiB"):
            self.assertIn(line, output)
        self.assertEqual("Learning rate" in output, self.screen == "cosine")
        self.assertNotIn("DỪNG", output)

    def test_the_real_final_line_is_the_one_expected(self):
        out = io.StringIO()
        with patch.multiple(rs, claim_run=lambda *a: contextlib.nullcontext(), finished_checkpoint=lambda *a: Path("c"),
                            control_checkpoint=lambda *a: Path("c"),
                            evaluate_checkpoint=lambda *a: Path("results")), contextlib.redirect_stdout(out):
            rs.run_screen(self.screen, rs.screen_config(self.screen, self.seed), self.work, dict(commit="c", code_hash="h"), None, None)
        self.write_results()
        self.assertEqual(self.run_all({self.screen: [out.getvalue(), 0]})[0], self.cell_count)

    def test_every_failure_stops_without_a_report_and_run_all_repeats_the_command(self):
        self.write_results()
        lost = "src.training.run_owner.OwnershipLost: STOPPED: a newer launch now runs x."
        refused = "REFUSED: another session is running x (last heartbeat 4 min ago). If it was cut, wait 17 minutes and run"
        for answer, pattern in ((["Traceback", 1], f"m3-m32-{self.screen}-seed{self.seed} .*gửi Leader"),
                                (["nothing", 0], "gửi Leader"), ([f"SCREEN_DONE {self.screen}", 1], "gửi Leader"),
                                (["SCREEN_DONE other results", 0], "gửi Leader"),
                                ([refused, 1], "chờ 17 phút, rồi Run all lại"), ([lost, 1], "chờ 20 phút, rồi Run all lại"),
                                ([str(rs.drive_unreadable(Path("c"), OSError(5, "x"))), 1], "vì Drive không đọc được")):
            with self.subTest(answer):
                passed, output = self.run_all({self.screen: answer})
                self.assertEqual((passed, self.drive.flushed), (self.cell_count - 2, 0))
                self.assertStopped(output, pattern)
                self.assertNotIn("Người chạy", output)
        self.assertEqual(self.run_all()[0], self.cell_count)
        self.assertEqual(self.calls(), [self.command] * 8)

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


class OpenCommitChecks(ScreenNotebookChecks):
    """A notebook whose commit the Leader fills in."""
    ready, pinned, private = "một điểm", CODE, "|secret|access|m32-control"

    def run_all(self, *args, unset=False, **kwargs):
        with patch.object(t97, "COMMIT", CODE), patch.object(self, "commit", UNSET if unset else self.commit):
            return super().run_all(*args, **kwargs)

    def write_results(self, *args, **kwargs):
        with patch.object(self, "schema_mode", rs.screen_config(self.screen)["schema_mode"]):
            super().write_results(*args, **kwargs)

    def test_nothing_starts_without_a_commit(self):
        passed, output = self.run_all(unset=True)
        self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
        self.assertStopped(output, "chưa điền COMMIT")


class PhaseBChecks(OpenCommitChecks):
    """The notebooks of T98 phase B2: an out-of-memory error that can be resumed, answers at the cap."""

    def test_out_of_memory_stops_and_run_all_goes_on(self):
        self.write_results()
        # The first line as nbconvert prints it for an error in the kernel of Notebook 02.
        for line in ("\x1b[1;31mOutOfMemoryError\x1b[0m: CUDA out of memory. Tried to allocate 20.00 MiB.",
                     "RuntimeError: CUDA error: out of memory"):
            passed, output = self.run_all({self.screen: [f"{line}\nSTAGE_SFT_FAILED", 1]})
            self.assertEqual((passed, self.drive.flushed), (2, 0))
            self.assertStopped(output, "hết bộ nhớ GPU.*Bấm Run all lại để chạy tiếp từ bản lưu.*hai lần.*gửi Leader")
        self.assertEqual(self.run_all()[0], 4)
        self.assertEqual(self.calls(), [f"--screen {self.screen}"] * 3)

    def test_answers_at_the_cap_come_from_the_result_files(self):
        self.write_results()  # 662 answers of 0 to 661 tokens, cap 600.
        self.assertIn("\nSố câu trả lời chạm trần 600 token: 62 / 662\n", self.run_all()[1])

    def test_progress_and_steps_are_those_of_the_screen(self):
        self.write_results()
        self.run_all()
        config, runs = rs.screen_config(self.screen), self.root / "runs"
        (rs.results_dir(self.screen, config, self.root) / "generations.partial.jsonl").write_text("{}\n{}\n")
        ticks, out = iter([False, True]), io.StringIO()
        with contextlib.redirect_stdout(out):
            self.namespace["watch"](self.screen, config["max_steps"], types.SimpleNamespace(wait=lambda seconds: next(ticks)))
        self.assertIn(f"train: bước 2/{config['max_steps']} | chấm: 2/662 câu", out.getvalue())
        self.assertIn(f"run('{self.screen}', {config['max_steps']}, ", t97.code_cells(self.notebook)[2])
        self.assertIn(f"{config['max_steps']} bước", "".join(t97.cells(self.notebook)[0]["source"]))
        self.assertEqual({p.name for p in runs.iterdir()}, {f"m3-m32-{self.screen}-seed42", f"m5-eval-m32-{self.screen}-seed42"})


class SchemaTests(PhaseBChecks, t97.NotebookHarness):
    screen = "schema"


class TraceTests(PhaseBChecks, t97.NotebookHarness):
    screen = "trace"


class Len3072Tests(PhaseBChecks, t97.NotebookHarness):
    screen = "len3072"


class ControlSeedChecks(OpenCommitChecks):
    """The notebooks of T97-S: the control of the T97 notebook with another seed, without the 20-step check."""
    screen, private = "control", "|token|secret|access"

    def test_progress_reads_the_folder_of_the_seed(self):
        self.write_results()
        self.run_all()
        ticks, out = iter([False, True]), io.StringIO()
        with contextlib.redirect_stdout(out):
            self.namespace["watch"]("control", 838, types.SimpleNamespace(wait=lambda seconds: next(ticks)))
        self.assertIn("train: bước 2/838", out.getvalue())
        self.assertIn(f"seed {self.seed}", "".join(t97.cells(self.notebook)[0]["source"]))

    def test_the_command_is_accepted_by_the_real_parser(self):
        self.write_results()
        self.run_all()
        with patch.object(sys, "argv", ["run_screen.py", *self.calls()[0].split(), "--cpu-check"]), \
                patch.object(rs, "cpu_check") as check:
            rs.main()
        check.assert_called_once_with("control", self.seed)


class Control43Tests(ControlSeedChecks, t97.NotebookHarness):
    seed = 43


class Control44Tests(ControlSeedChecks, t97.NotebookHarness):
    seed = 44


class Epoch2Tests(ScreenNotebookChecks, t97.NotebookHarness):
    """The clone holds the real modules, so the check of the control is the one of run_screen.py; only its main is fake."""
    screen, ready = "epoch2", "Tình đã báo bản đối chứng"
    code = {name: (t97.NOTEBOOK.parents[2] / name).read_text("utf-8") for name in (
        ".gitignore", "scripts/colab/run_screen.py", "scripts/colab/run_stage.py", "src/__init__.py",
        "src/training/__init__.py", "src/training/checkpoint_sync.py", "src/training/run_owner.py")}
    code["scripts/colab/run_screen.py"] = "\n    ".join(
        ["if __name__ == '__main__':", *t97.FAKE_RUNNER.splitlines()]) + "\n" + code["scripts/colab/run_screen.py"]

    def setUp(self):
        super().setUp()
        same = self.work / "same"  # A clone, because a checkout can change the line ends that the code hash covers.
        subprocess.run(["git", "clone", "-q", str(self.origin), str(same)], check=True)
        self.provenance = dict(rs.code_provenance(same), commit=self.commit)
        self.control = self.root / "runs" / "m3-m32-control-seed42"
        self.finish(self.root, "control", 838)
        self.trace()

    def finish(self, root, name, steps):
        save_valid_checkpoint(rs.training_dir(root, name), steps)
        with (rs.training_dir(root, name) / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(dict(event="finished", optimizer_steps=steps)) + "\n")

    def trace(self, **changes):
        record = rs.launch_record("control", rs.screen_config("control"), self.provenance)
        (self.control / "screen.json").write_text(json.dumps(dict(record, **changes)))

    def assertRefused(self, pattern):
        before = tree(self.root)
        passed, output = self.run_all()
        self.assertEqual((passed, self.calls(), tree(self.root)), (2, [], before), output)
        self.assertStopped(output, "bản đối chứng của Tình.*chưa train gì.*" + pattern)
        self.assertStopped(self.run_all(start=3)[1], "ô phía trên chưa đạt")

    def test_a_control_that_is_not_finished_tells_to_wait(self):
        out = rs.training_dir(self.root, "control")
        wait = "Chờ Tình báo .*Run all lại"
        (out / "checkpoint-838" / "training_state.pt").write_text("tor")  # Damaged.
        self.assertRefused(wait)
        (out / "checkpoint-838" / "COMPLETE").unlink()
        self.assertRefused(wait)
        shutil.rmtree(out)  # Cut after a save.
        save_valid_checkpoint(out, 800)
        (out / "metrics.jsonl").write_text('{"step": 838}\n')
        self.assertRefused(wait)
        shutil.rmtree(self.root / "runs")  # Never started.
        self.assertRefused(wait)
        self.assertFalse((self.root / "runs").exists())

    def test_a_control_of_other_code_is_refused(self):
        for changes in (dict(commit="c" * 40), dict(code_hash="h"),
                        dict(config=dict(rs.screen_config("control"), lora_rank=8))):
            with self.subTest(changes):
                self.trace(**changes)
                self.assertRefused("gửi Leader và chờ")
        (self.control / "screen.json").write_text("{torn")
        self.assertRefused("Run all lại một lần")
        (self.control / "screen.json").unlink()
        self.assertRefused("gửi Leader và chờ")

    def test_an_unreadable_control_asks_for_run_all_again(self):
        real, text = subprocess.run, str(rs.drive_unreadable(Path("checkpoint-838"), OSError(5, "Input/output error")))

        def run(command, **kwargs):
            return subprocess.CompletedProcess(command, 1, "", text) if "-c" in command else real(command, **kwargs)
        with patch("subprocess.run", run):
            self.assertRefused("Run all lại một lần")

    def test_the_check_needs_no_installed_package(self):
        # -S hides site-packages: the pinned packages are installed later, by run_screen.py.
        self.write_results()
        real, isolated = subprocess.run, []

        def run(command, **kwargs):
            if "-c" in command:
                isolated.append(command)
                command = [command[0], "-S", *command[1:]]
            return real(command, **kwargs)
        with patch("subprocess.run", run):
            passed, output = self.run_all()
        self.assertEqual((passed, len(isolated)), (5, 1), output)
        self.assertIn("CONTROL_OK", output)

    def test_fresh_start_resume_and_finished(self):
        """The output of the real run_screen, in a copy of the folder, goes through the notebook."""
        drive, before, seen = self.work / "copy", tree(self.control), []
        shutil.copytree(self.root, drive)

        def answer(train, evaluate=None):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                try:
                    rs.run_screen("epoch2", rs.screen_config("epoch2"), drive, self.provenance, train, evaluate)
                except RuntimeError as cut:
                    return [f"{out.getvalue()}RuntimeError: {cut}", 1]
            return [out.getvalue(), 0]

        def cut(run_id, env):
            seen.append((run_id, env["MAX_STEPS"], env.get("RESUME_FROM_CHECKPOINT")))
            save_valid_checkpoint(rs.training_dir(drive, "epoch2"), 900)
            raise RuntimeError("cut")

        def rest(run_id, env):
            seen.append((run_id, env["MAX_STEPS"], env.get("RESUME_FROM_CHECKPOINT")))
            self.finish(drive, "epoch2", 1676)
        answers = [answer(cut), answer(rest, lambda args: write_results(Path(args[1], "cal_a662", "sprime"))), answer(None)]
        source = rs.training_dir(drive, "control") / "checkpoint-838"
        self.assertEqual(seen, [("m3-m32-epoch2-seed42", "1676", str(source)), ("m3-m32-epoch2-seed42", "1676", None)])
        self.write_results()
        for real, passed, text in zip(answers, (3, 5, 5), (f"training, from {source}", "resuming the newest checkpoint",
                                                          "SCREEN_DONE epoch2"), strict=True):
            result = self.run_all(dict(epoch2=real))
            self.assertEqual(result[0], passed, result[1])
            self.assertIn(text, result[1])
        self.assertNotIn("training", answers[2][0])
        self.assertIn("Số bước đã train: 837 (tính cả 838 bước của bản đối chứng)\n", result[1])
        self.assertEqual((tree(self.control), tree(drive / "runs" / self.control.name)), (before, before))

    def test_progress_counts_from_the_control(self):
        self.write_results()
        self.run_all()
        log, lines = rs.training_dir(self.root, "epoch2") / "metrics.jsonl", []
        for rows in ("", '{"event": "config"}\n', '{"event": "config"}\n{"step": 839}\n{"step": 8'):
            log.write_text(rows)
            ticks, out = iter([False, True]), io.StringIO()
            with contextlib.redirect_stdout(out):
                self.namespace["watch"]("epoch2", 1676, types.SimpleNamespace(wait=lambda seconds: next(ticks)))
            lines.append(re.search(r"bước \d+/\d+", out.getvalue())[0])
        self.assertEqual(lines, ["bước 838/1676", "bước 838/1676", "bước 839/1676"])


if __name__ == "__main__":
    unittest.main()
