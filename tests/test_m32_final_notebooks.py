"""T104: the run-all notebooks of the final recipe, run with the fake run_screen.py of the T97 test (no Colab, no GPU)."""
import ast
import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from scripts.colab import run_screen as rs
from tests import test_m32_notebook as t97
from tests.test_screens import tree

FOLDER = t97.NOTEBOOK.parent
MODEL = FOLDER / "M32_THANH_CONTROL43.ipynb"
RUNS = {"TRANG": ("jepa", 42), "THANH": ("jepa", 43), "TINH": ("jepa", 44),
        "VIET": ("nojepa", 42), "THU": ("nojepa", 43), "DUC": ("nojepa", 44)}
COMMIT = re.compile(r"^COMMIT = '([0-9a-f]{40}|)'$", re.M)


def path(name):
    return FOLDER / f"M32_FINAL_{name}.ipynb"


class FinalNotebookFiles(unittest.TestCase):
    def test_six_files_that_differ_only_in_arm_and_seed(self):
        self.assertEqual({p.name for p in FOLDER.glob("M32_FINAL_*")}, {path(name).name for name in RUNS})
        texts = set()
        for name, (arm, seed) in RUNS.items():
            text = path(name).read_text("utf-8")
            self.assertEqual(set(re.findall(r"final-(\w+)-seed(\d+)", text)), {(arm, str(seed))})
            for old, new in ((f"bản {'không ' * (arm == 'nojepa')}có JEPA", "ARM"), (f"cuối, {'không ' * (arm == 'nojepa')}có JEPA", "ARM"),
                             (f"final-{arm}", "ARM"), (f"recipe, {arm}", "ARM"), (f"ARM{seed}-", "ID-"),
                             (f"seed{seed}", "SEED"), (f"seed {seed}", "SEED"), (f"'--seed', '{seed}'", "SEED")):
                self.assertIn(old, text)
                text = text.replace(old, new)
            texts.add(text)
        self.assertEqual(len(texts), 1)

    def test_cells_and_text(self):
        for name in RUNS:
            raw = path(name).read_text("utf-8")
            notebook, model = json.loads(raw), json.loads(MODEL.read_text("utf-8"))
            self.assertEqual({k: v for k, v in notebook.items() if k != "cells"}, {k: v for k, v in model.items() if k != "cells"})
            self.assertEqual(len({cell["id"] for cell in notebook["cells"]}), 5)
            for cell in notebook["cells"][1:]:
                ast.parse("".join(cell["source"]))
                self.assertEqual((cell["cell_type"], cell["outputs"], cell["execution_count"]), ("code", [], None))
            self.assertRegex(t97.code_cells(path(name))[0], COMMIT)
            self.assertNotRegex(raw.lower(), r"bird.?dev|test\.jsonl|[\w.]+@[\w.]+|hf_|token|secret|control|-m32-")
            text = "".join(notebook["cells"][0]["source"])
            self.assertNotRegex(text.lower(), rf"\b({'|'.join([*rs.FACTORS, *rs.DIAGNOSTICS])}|rank|bước \d|\d+ bước)\b|%|giờ, chấm")
            for part in ("20 phút", "2026.07", "T4", "DỪNG", "HOÀN TẤT", "Thời gian: **chưa biết**", "watch_fd_thread", "STAGE_SFT_DONE"):
                self.assertIn(part, text)

    def test_the_other_lines_equal_the_notebook_of_the_control(self):
        """Lines of the control notebook that are missing here, by cell: only those about run, steps and result folder."""
        changed = [r"COMMIT = |print\('Run id ", r"$^",
                   r"# 3\. |def (watch|run)\(|  +(done|scored) = |  +print\(f'\.\.\. |  +p = |  +threading\.Thread|  +stop\(f'm3-|run\(|print\('\\n",
                   r"need\(|def load|    try: return json|    except \(OSError, ValueError\): return \{\}|run_dir, |result = |Run id: "]
        for name in RUNS:
            for old, new, allowed in zip(t97.code_cells(MODEL), t97.code_cells(path(name)), changed, strict=True):
                for line in set(old.split("\n")) - set(new.split("\n")):
                    self.assertRegex(line, f"^({allowed})")


class FinalNotebookChecks:
    """Every test of this class runs once per notebook."""

    def setUp(self):
        self.notebook, self.screen = path(self.name), f"final-{self.arm}"
        self.run_id, self.eval_id = (f"{stage}-final-{self.arm}-seed{self.seed}" for stage in ("m3", "m5-eval"))
        self.command = f"--seed {self.seed} --screen {self.screen}"
        self.plan = {self.screen: [f"SCREEN_DONE {self.screen} results", 0]}
        super().setUp()

    def run_all(self, *args, unset=False, **kwargs):
        line = COMMIT.search(t97.code_cells(self.notebook)[0])[0]
        with patch.object(t97, "COMMIT", line), patch.object(self, "commit", f"COMMIT = '{'' if unset else self.commit}'"):
            return super().run_all(*args, **kwargs)

    def write_results(self, **config):
        """The result files of the T97 test under the run ids of this notebook."""
        config = dict(dict(schema_mode="sprime", max_steps=1234), **config)
        with patch.object(self, "schema_mode", config["schema_mode"]):
            super().write_results()
        for stage, run_id in (("m3", self.run_id), ("m5-eval", self.eval_id)):
            (self.root / "runs" / f"{stage}-m32-{self.screen}-seed{self.seed}").rename(self.root / "runs" / run_id)
        (self.root / "runs" / self.run_id / "screen.json").write_text(json.dumps(dict(commit="c" * 40, config=config)))

    def test_nothing_starts_without_a_commit(self):
        passed, output = self.run_all(unset=True)
        self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
        self.assertStopped(output, "chưa điền COMMIT")

    def test_a_wrong_runtime_stops_before_drive_and_clone(self):
        for wrong in (dict(torch="2.9.0+cu126"), dict(python="3.13.1"), dict(gpu="Tesla P100"), dict(gpu="")):
            passed, output = self.run_all(**wrong)
            self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
            self.assertStopped(output, "2026.07|T4")
            self.assertTrue(output.startswith(f"Run id   : {self.run_id} (chấm: {self.eval_id})\n"), output)

    def test_order_and_report_on_success(self):
        for mode in ("sprime", "sprime_rich"):  # The result folder follows the configuration of the run.
            with self.subTest(mode):
                self.write_results(schema_mode=mode)
                passed, output = self.run_all()
                self.assertEqual((passed, self.calls().pop(), self.drive.flushed), (4, self.command, 1), output)
                for line in (f"Run id: {self.run_id} (chấm: {self.eval_id})", "Commit: " + "c" * 40, "Số bước đã train: 837",
                             "Runtime và GPU: R-meta, Python P-meta, torch T-meta, G-meta", "Kết quả cal-A 662: 300 câu đúng / 662",
                             "Bộ nhớ GPU cao nhất: train 5.00 GiB, chấm 3.00 GiB", "HOÀN TẤT"):
                    self.assertIn(line, output)
                self.assertNotIn("DỪNG", output)
                for run_id in (self.run_id, self.eval_id):
                    (self.root / "runs" / run_id).rename(self.root / f"{mode}-{run_id}")

    def test_progress_reads_steps_and_folder_from_the_run(self):
        self.write_results(schema_mode="sprime_rich")
        self.run_all()
        screen_json = self.root / "runs" / self.run_id / "screen.json"
        (self.root / "runs" / self.eval_id / "cal_a662" / "sprime_rich" / "generations.partial.jsonl").write_text("{}\n{}\n")

        def watch():
            ticks, out = iter([False, True]), io.StringIO()
            with contextlib.redirect_stdout(out):
                self.namespace["watch"](self.screen, types.SimpleNamespace(wait=lambda seconds: next(ticks)))
            return out.getvalue()
        self.assertIn("train: bước 2/1234 | chấm: 2/662 câu", watch())
        screen_json.unlink()  # Before run_screen.py has written it.
        self.assertIn("train: bước 2/?\n", watch())

    def test_the_real_final_line_and_command(self):
        out = io.StringIO()
        config = rs.screen_config(self.screen, self.seed, rs.CPU_RECIPE)
        with patch.multiple(rs, claim_run=lambda *a: contextlib.nullcontext(), finished_checkpoint=lambda *a: Path("c"),
                            evaluate_checkpoint=lambda *a: Path("results")), contextlib.redirect_stdout(out):
            rs.run_screen(self.screen, config, self.work, dict(commit="c", code_hash="h"), None, None)
        self.write_results()
        self.assertEqual(self.run_all({self.screen: [out.getvalue(), 0]})[0], 4)
        with patch.object(sys, "argv", ["run_screen.py", *self.calls()[0].split(), "--cpu-check"]), patch.object(rs, "cpu_check") as check:
            rs.main()
        check.assert_called_once_with(self.screen, self.seed)

    def test_every_failure_stops_without_a_report(self):
        self.write_results()
        with tempfile.TemporaryDirectory() as tmp, patch.object(rs, "RECIPE", Path(tmp, "recipe.json")):
            rs.RECIPE.write_text('{"state": "locked", "factors": []}')
            with self.assertRaises(SystemExit) as locked:
                rs.screen_config(self.screen, self.seed)
        refused = "REFUSED: another session is running x (last heartbeat 4 min ago). If it was cut, wait 17 minutes and run"
        before = tree(self.root)
        for answer, pattern in (([str(locked.exception), 1], f"{self.run_id} .*gửi Leader"), (["nothing", 0], "gửi Leader"),
                                ([f"SCREEN_DONE {self.screen}", 1], "gửi Leader"), ([refused, 1], "chờ 17 phút, rồi Run all lại"),
                                (["OwnershipLost: STOPPED: a newer launch now runs x.", 1], "chờ 20 phút, rồi Run all lại"),
                                ([str(rs.drive_unreadable(Path("c"), OSError(5, "x"))), 1], "vì Drive không đọc được")):
            with self.subTest(answer):
                passed, output = self.run_all({self.screen: answer})
                self.assertEqual((passed, self.drive.flushed), (2, 0))
                self.assertStopped(output, pattern)
                self.assertNotIn("Người chạy", output)
        self.assertEqual((self.calls(), tree(self.root)), ([self.command] * 6, before))

    def test_a_cell_started_by_hand_cannot_skip_a_failed_one(self):
        self.assertEqual(self.run_all(gpu="")[0], 0)
        for start in (1, 2, 3):
            passed, output = self.run_all(start=start)
            self.assertEqual((passed, self.calls()), (0, []))
            self.assertStopped(output, "ô phía trên chưa đạt")


for _name, (_arm, _seed) in RUNS.items():
    globals()[f"Final{_name.title()}Tests"] = type(f"Final{_name.title()}Tests", (FinalNotebookChecks, t97.NotebookHarness),
                                                   dict(name=_name, arm=_arm, seed=_seed, __module__=__name__))

if __name__ == "__main__":
    unittest.main()
