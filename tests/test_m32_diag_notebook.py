"""T97: the run-all notebook of the two control diagnostics, run with the real run_diagnostic and a fake evaluation."""
import ast
import contextlib
import inspect
import io
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import types
import unittest
from unittest.mock import patch

import scripts
from scripts.colab import run_screen as rs
from tests import test_m32_notebook as t97
from tests import test_m32_screen_notebooks as screens
from tests import test_screens as t98
from tests.test_screens import save_valid_checkpoint, tree

NOTEBOOK = t97.NOTEBOOK.with_name("M32_LEADER_DIAG.ipynb")
EPOCH2 = t97.NOTEBOOK.with_name(screens.NOTEBOOKS["epoch2"])
IDS = sorted(random.Random(42).sample(range(662), 300))
FP16, GOLD = "m5-eval-m32-fp16-seed42/cal_a300/sprime_fp16", "m5-eval-m32-gold_tables-seed42/cal_a300/gold_tables"
CONTROL_RIGHT = [i for i in range(662) if i % 3 == 0]


def fake_evaluate(args, right, cut, commit):
    """Leaves the files of scripts/eval_generator_only.py; `right`: lines answered right, `cut`: stop after so many."""
    import json, random  # noqa: E401  The source of this function also runs inside the clone.
    from pathlib import Path
    o = dict(zip(args[::2], args[1::2]))
    out = Path(o["--run-dir"], o["--split"], o["--schema-mode"] + ("_fp16" if o["--base-weights"] == "fp16" else ""))
    out.mkdir(parents=True, exist_ok=True)
    lines = range(662) if o["--split"] == "cal_a662" else sorted(random.Random(42).sample(range(662), 300))
    meta = dict(schema_mode=o["--schema-mode"], dtype=o["--base-weights"], checkpoint=o["--checkpoint"], commit=commit,
                seed=int(o["--seed"]), prompt_format=o["--prompt-format"], max_prompt_length=int(o["--max-prompt-length"]),
                max_new_tokens=int(o["--max-new-tokens"]), decoding="greedy", retrieval_dev_sha256="d", lora_rank=16,
                torch="T-meta", gpu="G-meta", runtime=dict(python="P-meta", colab_release="R-meta"))
    (out / "meta.json").write_text(json.dumps(meta))
    partial = out / "generations.partial.jsonl"
    done = len(partial.read_text().splitlines()) if partial.exists() else 0
    print(f"FAKE resumes after {done}", flush=True)
    with partial.open("a") as f:
        for i in lines[done:cut]:
            f.write(json.dumps(dict(question_id=f"retrieval_dev:{i}")) + "\n")
    if cut:
        raise SystemExit("cut")
    answers = [dict(question_id=f"retrieval_dev:{i}", ex=i in right, pred_sql="SELECT secret") for i in lines]
    (out / "predictions.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    n = len(answers)
    (out / "metrics.json").write_text(json.dumps(dict(n=n, ex=100.0 * sum(a["ex"] for a in answers) / n)))
    (out / "cost.json").write_text("{}")


# Replaces only main() of run_screen.py: no Drive mount, no GPU check and no model.
RUNNER = inspect.getsource(fake_evaluate) + '''

if __name__ == "__main__":
    name, work = sys.argv[-1], Path(__file__).resolve().parents[4]
    with (work / "calls.txt").open("a") as f:
        f.write(" ".join(sys.argv[1:]) + "\\n")
    text, code, right, cut = json.loads((work / "plan.json").read_text())[name]
    if text is not None:
        print(text)
        sys.exit(code)
    found = code_provenance()
    run_diagnostic(name, screen_config(name), work / "content/drive/MyDrive/Text2SQL_Colab", found,
                   lambda args: fake_evaluate(args, right, cut, found["commit"]))
'''


def runs(right=(), cut=None):
    return [None, 0, list(right), cut]


def prints(text, code):
    return [text, code, [], None]


class NotebookFileTests(unittest.TestCase):
    def test_file(self):
        raw = NOTEBOOK.read_text("utf-8")
        notebook, model = json.loads(raw), json.loads(EPOCH2.read_text("utf-8"))
        self.assertEqual({k: v for k, v in notebook.items() if k != "cells"},
                         {k: v for k, v in model.items() if k != "cells"})
        self.assertEqual([cell["cell_type"] for cell in notebook["cells"]], ["markdown"] + ["code"] * 6)
        self.assertEqual(len({cell["id"] for cell in notebook["cells"]}), 7)
        for cell in notebook["cells"][1:]:
            ast.parse("".join(cell["source"]))
            self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
        self.assertEqual(re.findall(r"\b[0-9a-f]{40}\b", raw), [t97.COMMIT])
        self.assertNotRegex(raw.lower(), r"bird.?dev|test\.jsonl|[\w.]+@[\w.]+|hf_|token(?!s')")
        self.assertEqual(set(re.findall(r"m32-([a-z0-9_]+)-seed42", raw)), {"control", "fp16", "gold_tables"})

    def test_text_for_the_runner(self):
        text = "".join(t97.cells(NOTEBOOK)[0]["source"])
        for part in ("20 phút", "2026.07", "T4", "DỪNG", "HOÀN TẤT", "Không train", "**ước tính**: khoảng 1,7 giờ",
                     "watch_fd_thread", "vô hại", "chỉ để giải thích lỗi, không dùng để chọn lần thử nào", "cận trên"):
            self.assertIn(part, text)
        for line in text.splitlines():
            if "gold_tables" in line:
                self.assertIn("oracle", line)

    def test_shared_code_equals_the_epoch2_notebook(self):
        cells, model = t97.code_cells(NOTEBOOK), t97.code_cells(EPOCH2)

        def without_run_ids(source):
            return [line for line in source.splitlines() if not line.startswith("print('Run id ")]
        self.assertEqual(without_run_ids(cells[0]), without_run_ids(model[0]))
        self.assertEqual(cells[1], model[1])

        def functions(source):
            return {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef)}
        mine, theirs = functions(cells[3]), functions(model[3])
        self.assertEqual(mine["rows"], theirs["rows"])
        shared = theirs["run"]
        for old, new in (("run(screen, steps, ok)", "run(screen, folder, ok)"), ("(screen, steps, finished)", "(screen, folder, finished)"),
                         ("no training behind", "no process behind"), ("f'm3-m32-", "f'm5-eval-m32-"),
                         ("('CHECK20_INCOMPLETE: ', 'STOPPED: Drive could not be read')", "'STOPPED: Drive could not be read'")):
            self.assertEqual(shared.count(old), 1, old)
            shared = shared.replace(old, new)
        self.assertEqual(mine["run"], shared)


class RunAllTests(t97.NotebookHarness):
    """The clone holds the real modules; Drive, the machine and the generation are simulated."""
    notebook, screen = NOTEBOOK, "control"
    plan = {"fp16": runs(IDS[:150]), "gold_tables": runs(IDS[:200])}
    code = dict(screens.Epoch2Tests.code)
    code["scripts/colab/run_screen.py"] = (t97.NOTEBOOK.parents[2] / "scripts/colab/run_screen.py").read_text("utf-8").replace(
        '\nif __name__ == "__main__":\n    main()\n', "\n" + RUNNER)
    finish, trace = screens.Epoch2Tests.finish, screens.Epoch2Tests.trace

    def setUp(self):
        super().setUp()
        same = self.work / "same"  # A clone, because a checkout can change the line ends that the code hash covers.
        subprocess.run(["git", "clone", "-q", str(self.origin), str(same)], check=True)
        self.provenance = dict(rs.code_provenance(same), commit=self.commit)
        self.runs = self.root / "runs"
        self.control, self.scored = self.runs / "m3-m32-control-seed42", self.runs / "m5-eval-m32-control-seed42"
        self.finish(self.root, "control", 838)
        self.trace()
        with contextlib.redirect_stdout(io.StringIO()):
            fake_evaluate(rs.evaluation_args("control", rs.screen_config("control"), self.root,
                                             rs.training_dir(self.root, "control") / "checkpoint-838"),
                          CONTROL_RIGHT, None, self.commit)
        self.before = self.control_files()

    def control_files(self):
        return tree(self.control), tree(self.scored)

    def edit(self, path, change):
        value = json.loads(path.read_text())
        change(value)
        path.write_text(json.dumps(value))

    def test_order_report_and_untouched_control(self):
        passed, output = self.run_all()
        self.assertEqual(passed, 6, output)
        self.assertEqual((self.calls(), self.drive.flushed), (["--screen fp16", "--screen gold_tables"], 1))
        self.assertEqual(self.control_files(), self.before)
        self.assertEqual({p.name for p in self.runs.iterdir()}, {self.control.name, self.scored.name, *(
            f"m5-eval-m32-{name}-seed42" for name in rs.DIAGNOSTICS)})  # No training folder.
        marks = [output.index(mark) for mark in ("CONTROL_OK", "DIAGNOSTIC_DONE fp16", "ORACLE: mọi con số",
                                                 "DIAGNOSTIC_DONE gold_tables", "Người chạy:", "HOÀN TẤT")]
        self.assertEqual(marks, sorted(marks))
        self.assertNotIn("DỪNG", output)
        for text in ("secret", "SELECT"):
            self.assertNotIn(text, output)

    def test_report_numbers(self):
        output = self.run_all()[1]
        report = output[output.index("Người chạy:"):]
        right = sum(i in CONTROL_RIGHT for i in IDS)
        self.assertNotIn(right, (0, 150, 200, len(CONTROL_RIGHT)))
        self.assertNotIn(f"{len(CONTROL_RIGHT)} câu", report)  # Not the count on all 662 questions.
        machine = f"Máy: commit {self.commit}, runtime R-meta, Python P-meta, torch T-meta, G-meta"
        for line in ("(n = 300)", f"Kết quả: {right} câu đúng / 300, EX {right / 3:.2f} %\n",
                     f"Kết quả: 150 câu đúng / 300, EX 50.00 %; {150 - right:+d} câu so với",
                     f"Kết quả oracle: 200 câu đúng / 300, EX 66.67 %; oracle {200 - right:+d} câu so với",
                     "Cách chấm: schema sprime, trọng số nền nf4\n",
                     "Cách chấm: schema sprime, trọng số nền fp16. Cùng schema với đối chứng, chỉ khác trọng số nền.",
                     "Cách chấm: schema gold_tables, trọng số nền nf4. KHÁC schema với đối chứng: thay sprime bằng",
                     "không dùng để chọn lần thử nào", *(f"run m5-eval-m32-{name}-seed42" for name in ("control", "fp16", "gold_tables"))):
            self.assertIn(line, report)
        self.assertEqual(report.count(machine), 3)
        for line in report.splitlines():
            if re.search(r"m5-eval-m32-gold_tables|200 câu|66\.67", line):
                self.assertRegex(line, "(?i)oracle")

    def test_control_is_matched_by_question_id_not_by_position(self):
        path = self.scored / "cal_a662/sprime/predictions.jsonl"
        first = self.run_all()[1]
        path.write_text("".join(reversed(path.read_text().splitlines(keepends=True))))
        second = self.run_all()[1]
        self.assertEqual(first[first.index("Người chạy:"):], second[second.index("Người chạy:"):])

    def test_a_failed_fp16_never_starts_gold_tables(self):
        refused = "REFUSED: another session is running x (last heartbeat 4 min ago). If it was cut, wait 17 minutes and run"
        for answer, pattern in ((prints("Traceback", 1), "m5-eval-m32-fp16-seed42 .*gửi Leader"), (prints("nothing", 0), "gửi Leader"),
                                (prints("DIAGNOSTIC_DONE fp16", 1), "gửi Leader"),
                                (prints("DIAGNOSTIC_DONE gold_tables", 0), "gửi Leader"),
                                (prints(refused, 1), "chờ 17 phút, rồi Run all lại"),
                                (prints("x.OwnershipLost: STOPPED: a newer launch now runs x.", 1), "chờ 20 phút, rồi Run all lại"),
                                (prints(str(rs.drive_unreadable(Path("c"), OSError(5, "x"))), 1), "vì Drive không đọc được")):
            with self.subTest(answer):
                (self.work / "calls.txt").unlink(missing_ok=True)
                passed, output = self.run_all(dict(self.plan, fp16=answer))
                self.assertEqual((passed, self.calls(), self.drive.flushed), (3, ["--screen fp16"], 0))
                self.assertStopped(output, pattern)
                self.assertNotIn("Người chạy", output)

    def test_a_failed_gold_tables_gives_no_report(self):
        passed, output = self.run_all(dict(self.plan, gold_tables=prints("Traceback", 1)))
        self.assertEqual((passed, self.drive.flushed), (4, 0))
        self.assertStopped(output, "m5-eval-m32-gold_tables-seed42 .*gửi Leader")
        self.assertNotIn("Người chạy", output)

    def test_run_all_resumes_the_unfinished_and_keeps_the_finished(self):
        self.assertEqual(self.run_all(dict(self.plan, fp16=runs(cut=120)))[0], 3)
        passed, output = self.run_all(dict(self.plan, gold_tables=runs(cut=50)))
        self.assertEqual(passed, 4, output)
        self.assertIn("FAKE resumes after 120", output)
        kept = tree(self.runs / FP16)
        passed, output = self.run_all(dict(self.plan, fp16=runs(cut=1)))  # An evaluation of fp16 would fail now.
        self.assertEqual(passed, 6, output)
        self.assertEqual(re.findall(r"FAKE resumes after \d+", output), ["FAKE resumes after 50"])
        self.assertEqual((tree(self.runs / FP16), self.control_files()), (kept, self.before))
        self.assertIn("150 câu đúng / 300", output)

    def assertRefused(self, pattern):
        before = tree(self.root)
        passed, output = self.run_all()
        self.assertEqual((passed, self.calls(), tree(self.root)), (2, [], before), output)
        self.assertStopped(output, "bản đối chứng.*chưa chấm gì.*" + pattern)

    def test_a_control_that_is_not_finished_stops_before_the_run(self):
        out = rs.training_dir(self.root, "control")
        (out / "checkpoint-838" / "training_state.pt").write_text("tor")  # Damaged.
        self.assertRefused("gửi Leader")
        shutil.rmtree(out)  # Cut after a save.
        save_valid_checkpoint(out, 800)
        (out / "metrics.jsonl").write_text('{"step": 838}\n')
        self.assertRefused("gửi Leader")

    def test_a_control_of_other_code_stops_before_the_run(self):
        for changes in (dict(commit="c" * 40), dict(code_hash="h"),
                        dict(config=dict(rs.screen_config("control"), lora_rank=8))):
            with self.subTest(changes):
                self.trace(**changes)
                self.assertRefused("gửi Leader và chờ")

    def test_a_control_without_its_scores_stops_before_the_run(self):
        path = self.scored / "cal_a662/sprime/predictions.jsonl"
        path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
        self.assertRefused("gửi Leader")
        path.unlink()
        self.assertRefused("gửi Leader")

    def test_the_check_needs_no_installed_package(self):
        # -S hides site-packages: the pinned packages are installed later, by run_screen.py.
        real, isolated = subprocess.run, []

        def run(command, **kwargs):
            if "-c" in command and "CONTROL_OK" in command[-2]:
                isolated.append(command)
                command = [command[0], "-S", *command[1:]]
            return real(command, **kwargs)
        with patch("subprocess.run", run):
            passed, output = self.run_all()
        self.assertEqual((passed, len(isolated)), (6, 1), output)

    def test_missing_ids_in_the_control_give_no_report(self):
        path = self.scored / "cal_a662/sprime/predictions.jsonl"
        path.write_text(path.read_text().replace(f'"retrieval_dev:{IDS[7]}"', '"retrieval_dev:9999"'))
        passed, output = self.run_all()
        self.assertEqual((passed, self.drive.flushed), (5, 0))
        self.assertStopped(output, "không cùng 300 question_id")
        self.assertNotIn("Người chạy", output)

    def test_a_diagnostic_that_differs_in_more_than_its_factor_gives_no_report(self):
        self.run_all()
        for path, key, value, pattern in (
                (self.scored / "cal_a662/sprime/meta.json", "schema_mode", "full", "fp16 .*khác ở: schema_mode, dtype"),
                (self.runs / FP16 / "meta.json", "dtype", "nf4", "fp16 .*không mục nào"),
                (self.runs / FP16 / "meta.json", "commit", "c", "fp16 .*khác ở: dtype, commit"),
                (self.runs / GOLD / "meta.json", "prompt_format", "v2chat", "gold_tables .*khác ở: schema_mode, prompt_format")):
            with self.subTest(key=key):
                saved = path.read_text()
                self.edit(path, lambda meta: meta.update({key: value}))
                passed, output = self.run_all()
                self.assertEqual(passed, 5, output)
                self.assertStopped(output, pattern)
                self.assertNotIn("Người chạy", output)
                path.write_text(saved)

    def test_scores_that_disagree_give_no_report(self):
        self.run_all()
        for folder in (FP16, GOLD, "m5-eval-m32-control-seed42/cal_a662/sprime"):
            with self.subTest(folder):
                path = self.runs / folder / "metrics.json"
                saved = path.read_text()
                self.edit(path, lambda metrics: metrics.update(ex=1.0))
                passed, output = self.run_all()
                self.assertEqual(passed, 5, output)
                self.assertStopped(output, f"{folder.split('/')[0]} không khớp")
                path.write_text(saved)

    def test_a_wrong_runtime_stops_before_drive_and_clone(self):
        for wrong in (dict(torch="2.9.0+cu126"), dict(python="3.13.1"), dict(gpu="Tesla P100"), dict(gpu="")):
            with self.subTest(wrong):
                passed, output = self.run_all(**wrong)
                self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
                self.assertStopped(output, "2026.07|T4")

    def test_a_cell_started_by_hand_cannot_skip_a_failed_one(self):
        self.assertEqual(self.run_all(gpu="")[0], 0)
        for start in range(1, 6):
            passed, output = self.run_all(start=start)
            self.assertEqual((passed, self.calls()), (0, []))
            self.assertStopped(output, "ô phía trên chưa đạt")
        self.assertEqual(self.run_all(dict(self.plan, fp16=prints("Traceback", 1)))[0], 3)
        for start in (4, 5):
            passed, output = self.run_all(start=start)
            self.assertEqual((passed, self.calls()), (0, ["--screen fp16"]))
            self.assertStopped(output, "ô phía trên chưa đạt")

    def test_progress_comes_from_the_partial_file(self):
        self.run_all(dict(self.plan, gold_tables=runs(cut=50)))
        for name, folder, count in (("fp16", "sprime_fp16", 300), ("gold_tables", "gold_tables", 50)):
            ticks, out = iter([False, True]), io.StringIO()
            with contextlib.redirect_stdout(out):
                self.namespace["watch"](name, folder, types.SimpleNamespace(wait=lambda seconds: next(ticks)))
            self.assertIn(f"đã sinh {count}/300 câu", out.getvalue())
            self.assertIn(f"run('{name}', '{folder}', ", "\n".join(t97.code_cells(NOTEBOOK)))


class RealEvaluationTests(unittest.TestCase):
    """The real eval_generator_only.py on a tiny database writes what the report reads."""
    _unload = staticmethod(t98.TestEvaluationOptions._unload)
    setUp, write, evaluate = (getattr(t98.TestEvaluationOptions, name) for name in ("setUp", "write", "evaluate"))

    @classmethod
    def setUpClass(cls):
        # _unload leaves the module as an attribute of the package; the next class would get that old copy.
        def forget():
            vars(scripts).pop("eval_generator_only", None)
        forget()
        cls.addClassCleanup(forget)
        t98.TestEvaluationOptions.setUpClass.__func__(cls)

    def test_meta_keys_folders_and_ids(self):
        report = t97.code_cells(NOTEBOOK)[-1]
        keys = ast.literal_eval(re.search(r"^SAME = (\(.*?\))$", report, re.M | re.S)[1])
        for run, options, folder, mode in (
                ("control", dict(split="cal_a662", mode="sprime"), "cal_a662/sprime", "sprime"),
                ("fp16", dict(mode="sprime"), "cal_a300/sprime_fp16", "sprime"),
                ("gold_tables", dict(mode="gold_tables"), "cal_a300/gold_tables", "gold_tables")):
            with self.subTest(run):
                _, meta, found = self.evaluate(run, *(["--base-weights", "fp16"] if run == "fp16" else []), **options)
                self.assertEqual((found, meta["schema_mode"]), (folder, mode))
                self.assertIn(f"result('{run}', '{folder}', ", report)
                self.assertLessEqual({*keys, "runtime"}, set(meta))
                lines = (self.root / run / folder / "predictions.jsonl").read_text().splitlines()
                self.assertEqual([json.loads(line)["question_id"] for line in lines],
                                 [f"retrieval_dev:{i}" for i in (range(662) if run == "control" else IDS)])


if __name__ == "__main__":
    unittest.main()
