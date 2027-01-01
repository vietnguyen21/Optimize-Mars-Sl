"""T105 phase B: run_spider.py on a simulated Drive with synthetic questions, a lexical retriever and a fake generator."""
import ast
import contextlib
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_retrieval, export_s_prime, prepare_spider
from scripts.colab import run_spider as rs
from src.training import environment, run_owner
from tests import test_m32_notebook as t97
from tests import test_spider
from tests.test_screens import tree

SCHEMA = "CREATE TABLE item(id INTEGER, name TEXT); INSERT INTO item VALUES (1, 'a'), (2, 'b'); CREATE TABLE other(x);"
TEST_ROWS = [("zoo", "How many items?", "SELECT count(*) FROM item"), ("farm", "Names of items", "SELECT name FROM item"),
             ("zoo", "All item names", "SELECT name FROM item ORDER BY id")]
DEV_ROWS = [(f"dev{i:02}", f"Smoke question {i}", f"SELECT name FROM item WHERE id > {i}") for i in range(20)]
ROWS = {"spider_test": TEST_ROWS, "spider_smoke": DEV_ROWS}
GOLD = {question: sql for rows in ROWS.values() for _, question, sql in rows}
PROVENANCE = dict(commit="c" * 40, dirty=False, code_hash="h" * 64)
RUNTIME = dict(python=rs.platform.python_version(), torch=str(torch.__version__), colab_release=None)
STEPS = [("export_s_prime.py", "spider_test"), ("export_s_prime.py", "spider_smoke"),
         ("eval_retrieval.py", "spider_test"), ("eval_retrieval.py", "spider_smoke"), ("count_prompts", None),
         ("b4", "spider_smoke"), ("b1", "spider_smoke"), ("b4", "spider_test"), ("b1", "spider_test"), ("score_arms", None)]

NOTEBOOK = t97.NOTEBOOK.parent / "M32_TINH_SPIDER.ipynb"


class Cut(Exception):
    """A session that ends."""


class RunnerCase(test_spider.EvaluationCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.root, self.local = self.work / "drive", self.work / "local"
        self.adapter, retriever = self.root / rs.CONFIG["adapter"], self.root / rs.CONFIG["retriever"]
        for folder in (self.adapter, retriever, self.root / "data" / "spider"):
            folder.mkdir(parents=True)
        (self.adapter / "adapter_model.safetensors").write_bytes(b"adapter")
        (self.adapter / "adapter_config.json").write_text('{"r": 16}')
        (self.adapter / "prompt_format.txt").write_text("v2\n")
        (retriever / "model.safetensors").write_bytes(b"retriever")
        (self.root / "data" / "train.jsonl").write_text('{"db_id": "bird", "question": "Something else"}\n')
        self.write_zip()
        pins = {split: (len(rows), len({row[0] for row in rows}), hashlib.sha256(test_spider.expected_file(rows)).hexdigest())
                for split, rows in ROWS.items()}
        self.calls, self.prompts, self.generated = [], [], Counter()
        self.answer = lambda arm, question: GOLD[question] if arm == "b4" else "SELECT 1"
        self.before = self.after = lambda step, args: None
        for patcher in (
                patch.object(prepare_spider, "ZIP_SHA256", prepare_spider.sha256_file(self.root / rs.CONFIG["zip"])),
                patch.dict(prepare_spider.SPIDER_SPLITS, pins),
                patch.dict(rs.CONFIG, train_sha256=rs.digest(self.root / "data" / "train.jsonl"),
                           adapter_sha256=rs.digest(self.adapter / "adapter_model.safetensors")),
                patch.object(run_owner, "SESSION_FILE", self.work / "session"),
                # Without a model the retriever ranks by words; the label stays that of the checkpoint.
                *(patch.object(module, "load_embedding_model", lambda checkpoint, lexical: (None, str(checkpoint)))
                  for module in (export_s_prime, eval_retrieval)),
                patch.object(self.script, "code_provenance", lambda: PROVENANCE),
                patch("src.training.runtime.load_causal_model", lambda *args, **kwargs: (None, None))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_zip(self):
        test_spider.make_database(self.work / "one.sqlite", SCHEMA)
        with zipfile.ZipFile(self.root / rs.CONFIG["zip"], "w") as archive:
            for name, rows, folder in (("test", TEST_ROWS, "test_database"), ("dev", DEV_ROWS, "database")):
                archive.writestr(f"spider_data/{name}.json", json.dumps([dict(db_id=d, question=q, query=s) for d, q, s in rows]))
                for db_id in {row[0] for row in rows}:
                    archive.write(self.work / "one.sqlite", f"spider_data/{folder}/{db_id}/{db_id}.sqlite")
            archive.writestr("spider_data/test_gold.sql", "".join(f"{s}\t{d}\n" for d, _, s in TEST_ROWS))

    def run_step(self, name, *args):
        """The real scripts in this process; only the two models are fake."""
        options = dict(zip(args[::2], args[1::2])) if args[0].startswith("--") else {}
        split = options.get("--split") or Path(options.get("--data_path", "")).stem or None
        step = (options.get("--baseline", name), split)
        self.before(step, args)
        self.calls.append(step)
        if name in ("export_s_prime.py", "eval_retrieval.py"):
            module = export_s_prime if name == "export_s_prime.py" else eval_retrieval
            with patch.object(sys, "argv", [name, *args]):
                module.main()
        elif name == "eval_generator_only.py":
            def generate(question, schema, evidence):
                self.before((step, question), args)
                self.prompts.append((question, schema, evidence))
                self.generated[(*step, question)] += 1
                return dict(sql=self.answer(step[0], question), tokens_in=5, tokens_out=3, overlength=False)
            with patch.object(self.script, "make_hf_generate_fn", lambda *a: generate):
                self.script.run_eval_generator_only(self.script.parse_args([*args, "--device", "cuda:0"]))
        else:
            tokenizer = types.SimpleNamespace(encode=lambda text, add_special_tokens: text.split())
            getattr(rs, name)(*args, **(dict(tokenizer=tokenizer) if name == "count_prompts" else {}))
        self.after(step, args)

    def launch(self, provenance=PROVENANCE, runtime=RUNTIME):
        """Returns the output and the error that ended the command, if any."""
        self.calls.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                rs.run_spider(self.root, self.local, provenance, runtime, self.run_step)
            except (Cut, SystemExit, run_owner.OwnershipLost) as error:
                return out.getvalue(), error
        return out.getvalue(), None

    def run_dir(self, arm):
        return self.root / "runs" / rs.ARMS[arm]

    def stored(self):
        """Everything a rerun must leave alone; owner.json is the heartbeat."""
        return {name: sha for name, sha in tree(self.root).items() if not name.endswith("owner.json")}

    def assertStops(self, pattern, calls=None):
        output, error = self.launch()
        self.assertIsInstance(error, SystemExit, output)
        self.assertRegex(str(error), pattern)
        self.assertNotIn("SPIDER_DONE", output)
        if calls is not None:
            self.assertEqual(self.calls, calls)

    def cut_at(self, moment, target):
        def cut(step, args):
            if step == target:
                setattr(self, moment, lambda step, args: None)
                raise Cut
        setattr(self, moment, cut)


class FlowTests(RunnerCase):
    def test_fresh_run_then_finished(self):
        inputs = self.stored()
        output, error = self.launch()
        self.assertIsNone(error)
        self.assertEqual(self.calls, STEPS)
        sprime = self.root / "runs" / rs.SPRIME_RUN
        self.assertEqual(output.splitlines()[-1], f"SPIDER_DONE {sprime / 'scores.json'}")
        self.assertEqual(inputs, {name: sha for name, sha in self.stored().items() if name in inputs})
        self.assertEqual({path.name for path in (self.root / "runs").iterdir() if path.name.startswith("m7-")},
                         {rs.SPRIME_RUN, *rs.ARMS.values()})
        record = json.loads((sprime / "sprime.json").read_text())
        self.assertEqual((record["commit"], record["device"], record["retriever"], record["top_k"]),
                         (PROVENANCE["commit"], "cpu", str(self.root / rs.CONFIG["retriever"]), 25))
        self.assertEqual({split: entry["sha256"] for split, entry in record["files"].items()},
                         {split: rs.digest(rs.sprime_path(sprime, split)) for split in ROWS})
        launch = json.loads((sprime / "screen.json").read_text())
        self.assertEqual((launch["runtime"], launch["config"]["adapter_sha256"]), (RUNTIME, rs.CONFIG["adapter_sha256"]))
        scores = json.loads((sprime / "scores.json").read_text())
        self.assertEqual(scores["arms"]["b4"]["correct"], dict(ex=3, exec_eval=3, mars_row=3))
        self.assertEqual(scores["arms"]["b1"]["correct"], dict(ex=0, exec_eval=0, mars_row=0))
        self.assertEqual(scores["mcnemar"]["ex"]["n10"], 3)
        self.assertEqual(json.loads((sprime / "prompt_lengths.json").read_text())["spider_test"]["n"], 3)
        self.assertEqual(json.loads((sprime / "retrieval_metrics_spider_smoke.json").read_text())["n"], 20)
        # Each question once per arm, with the same prompt in both arms and no gold.
        self.assertEqual(set(self.generated.values()), {1})
        self.assertEqual(len(self.generated), 46)
        self.assertEqual(Counter(self.prompts), Counter({prompt: 2 for prompt in self.prompts}))
        self.assertNotIn("SELECT", repr(self.prompts))

        before = self.stored()
        output, error = self.launch()
        self.assertEqual((error, self.calls, self.stored()), (None, [], before))
        self.assertIn("SPIDER_DONE", output)

    def test_a_cut_around_every_step_resumes(self):
        for step in STEPS:
            for moment in ("before", "after"):
                with self.subTest(step=step, moment=moment):
                    shutil.rmtree(self.root / "runs" / rs.SPRIME_RUN, ignore_errors=True)
                    for arm in rs.ARMS:
                        shutil.rmtree(self.run_dir(arm), ignore_errors=True)
                    self.generated.clear()
                    self.cut_at(moment, step)
                    self.assertIsInstance(self.launch()[1], Cut)
                    kept, first = self.stored(), list(self.calls)
                    shutil.rmtree(self.local)  # A new machine.
                    self.assertIsNone(self.launch()[1])
                    self.assertEqual(kept, {name: sha for name, sha in self.stored().items() if name in kept})
                    self.assertEqual(set(self.generated.values()), {1})
                    repeated = set(first) & set(self.calls)  # Only work that had not reached Drive.
                    self.assertEqual(repeated, {s for s in STEPS[:2] if s in first and step in STEPS[:2]} |
                                     ({step} if moment == "after" and step[0] not in rs.ARMS else set()))

    def test_a_cut_between_two_answers_keeps_the_stored_ones(self):
        for step, question in ((STEPS[5], DEV_ROWS[7][1]), (STEPS[8], TEST_ROWS[1][1])):
            self.cut_at("before", (step, question))
            self.assertIsInstance(self.launch()[1], Cut)
        self.assertIsNone(self.launch()[1])
        self.assertEqual((set(self.generated.values()), len(self.generated)), ({1}, 46))

    def test_a_cut_while_s_prime_is_stored(self):
        real, placed = rs.place, []

        def place(source, target):
            if len(placed) == 2:
                raise Cut
            placed.append(target.name)
            real(source, target)
        with patch.object(rs, "place", place):
            self.assertIsInstance(self.launch()[1], Cut)
        sprime = self.root / "runs" / rs.SPRIME_RUN
        self.assertEqual(placed, ["s_prime_spider_test.jsonl", "s_prime_spider_smoke.jsonl"])
        self.assertFalse((sprime / "sprime.json").exists())
        self.assertIsNone(self.launch()[1])  # The two files without a record are kept under another name.
        self.assertEqual(len(list(sprime.glob(".unrecorded-s_prime_*"))), 2)

    def test_torn_result_files_are_rebuilt_without_the_model(self):
        self.assertIsNone(self.launch()[1])
        for arm, name in (("b4", "metrics.json"), ("b1", "predictions.jsonl")):
            path = rs.results_dir(self.root, arm, "spider_test") / name
            path.write_bytes(path.read_bytes()[:-5])
        (self.root / "runs" / rs.SPRIME_RUN / "scores.json").unlink()
        self.assertIsNone(self.launch()[1])
        self.assertEqual(self.calls, STEPS[7:])
        self.assertEqual(set(self.generated.values()), {1})


class RefusalTests(RunnerCase):
    def test_another_session_is_refused(self):
        self.cut_at("before", STEPS[7])
        self.launch()
        for folder in (rs.SPRIME_RUN, *rs.ARMS.values()):
            path = self.root / "runs" / folder / "owner.json"
            kept = path.read_text()
            path.write_text(json.dumps(dict(session="other", launch="x", heartbeat=time.time())))
            self.assertStops("REFUSED: another session .* wait \\d+ minutes", [])
            path.write_text(kept)
        self.assertIsNone(self.launch()[1])

    def test_a_lost_run_writes_nothing_more(self):
        def steal(step, args):
            if step == STEPS[7]:
                (self.run_dir("b4") / "owner.json").write_text(json.dumps(dict(session="o", launch="x", heartbeat=time.time())))
        self.before = steal
        self.assertIsInstance(self.launch()[1], run_owner.OwnershipLost)
        self.assertFalse((rs.results_dir(self.root, "b4", "spider_test") / "predictions.jsonl").exists())

    def test_other_code_runtime_or_configuration_is_refused(self):
        self.cut_at("before", STEPS[7])
        self.launch()
        for change, name in ((dict(provenance=dict(PROVENANCE, commit="d" * 40)), "commit"),
                             (dict(provenance=dict(PROVENANCE, code_hash="x")), "code_hash"),
                             (dict(runtime=dict(RUNTIME, torch="2.9.0")), "runtime")):
            error = self.launch(**change)[1]
            self.assertRegex(str(error), f"started with another {name}")
            self.assertEqual(self.calls, [])
        with patch.dict(rs.CONFIG, max_new_tokens=512):
            self.assertStops("started with another config", [])

    def test_a_foreign_arm_folder_is_refused(self):
        self.run_dir("b1").mkdir()
        (self.run_dir("b1") / "launch-20270101-000000.json").write_text("{}")
        self.assertStops("SPIDER_STOP: an arm folder holds a run", [])
        self.assertFalse((self.root / "runs" / rs.SPRIME_RUN).exists())

    def test_wrong_or_missing_inputs(self):
        for name in (rs.CONFIG["zip"], "data/train.jsonl", f"{rs.CONFIG['adapter']}/adapter_model.safetensors",
                     f"{rs.CONFIG['retriever']}/model.safetensors"):
            path = self.root / name
            good = path.read_bytes()
            with self.subTest(name):
                path.unlink()
                self.assertStops(f"SPIDER_STOP: .*{path.name} is missing", [])
                if "retriever" not in name and "grounding" not in name:  # That hash is recorded, not pinned.
                    path.write_bytes(good + b"x")
                    self.assertStops("SPIDER_STOP: .*sha256", [])
            path.write_bytes(good)
        self.assertIsNone(self.launch()[1])

    def test_an_unreadable_drive_is_told_apart(self):
        def fail(path):
            raise OSError(5, "Input/output error")
        with patch.object(rs, "digest", fail):
            self.assertStops("^STOPPED: Drive could not be read", [])


class StopTests(RunnerCase):
    def test_a_bad_s_prime_stops_before_it_is_stored(self):
        def edit(change):
            def after(step, args):
                if step == STEPS[0]:
                    path = Path(args[args.index("--out_path") + 1])
                    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
                    path.write_text("".join(json.dumps(row) + "\n" for row in change(rows) or rows), "utf-8")
            return after
        gold = TEST_ROWS[2][2]
        for name, change, pattern in (
                ("missing row", lambda rows: rows[:-1], "2 rows that are not the 3 questions"),
                ("other order", lambda rows: [rows[1], rows[0], rows[2]], "in order"),
                ("wrong database", lambda rows: rows[1].update(db_id="zoo"), "names the database zoo, not farm"),
                ("unknown table", lambda rows: rows[0].update(tables=["item", "nope"]), "unknown table"),
                ("empty tables", lambda rows: rows[0].update(tables=[]), "empty table list"),
                ("new field", lambda rows: rows[0].update(SQL=gold), "has the fields"),
                ("hidden gold", lambda rows: rows[2]["columns"].append("x " + gold.replace(" ", "\t").lower()), "holds gold SQL"),
                ("other retriever", lambda rows: rows[0].update(retriever_checkpoint="lexical_ablation"), "another retriever")):
            with self.subTest(name):
                self.after = edit(change)
                for _ in range(2):  # Running it again changes nothing.
                    self.assertStops(f"SPIDER_STOP: .*{pattern}", STEPS[:1])
                self.assertEqual(list((self.root / "runs" / rs.SPRIME_RUN).glob("*s_prime*")), [])

    def test_a_changed_s_prime_file_stops(self):
        self.cut_at("before", STEPS[7])
        self.launch()
        path = rs.sprime_path(self.root / "runs" / rs.SPRIME_RUN, "spider_test")
        good = path.read_bytes()
        path.write_bytes(good.replace(b'"item"', b'"other"', 1))
        self.assertStops("SPIDER_STOP: .*changed after it was written", [])
        path.write_bytes(good)

        def change(step, args):  # Between the two arms.
            if step == STEPS[7]:
                path.write_bytes(good + b"\n")
        self.after = change
        self.assertStops("SPIDER_STOP: .*changed after it was written", [STEPS[7]])

    def test_a_failed_smoke_stops_every_time_before_the_test_set(self):
        numbers = {question: i for i, (_, question, _) in enumerate(DEV_ROWS)}

        def answers(empty, failing):
            return lambda question: "" if numbers[question] < empty else \
                "SELECT nope" if numbers[question] < empty + failing else "SELECT 1"
        for arm, calls, too_many in (("b4", STEPS[:6], 11), ("b1", STEPS[:7], 16)):  # 9 and 4 executing.
            for empty, failing in ((6, 0), (0, too_many)):
                with self.subTest(arm=arm, empty=empty, failing=failing):
                    bad = answers(empty, failing)
                    self.answer = lambda this, question: bad(question) if this == arm else "SELECT 1"
                    text = f"SPIDER_STOP: smoke of {arm}: 20 rows, {empty} empty, {20 - empty - failing} executing.*not touched"
                    self.assertStops(text, calls)
                    self.assertStops(text, [])  # The stored answers are judged again, not repeated.
                    for name in rs.ARMS:
                        self.assertFalse((self.run_dir(name) / "spider_test").exists())
                    for folder in (rs.SPRIME_RUN, *rs.ARMS.values()):
                        shutil.rmtree(self.root / "runs" / folder, ignore_errors=True)
        limits = dict(b4=answers(5, 5), b1=answers(5, 10))  # Exactly on the limits: 10 and 5 executing.
        self.answer = lambda arm, question: limits[arm](question) if question in numbers else "SELECT 1"
        output, error = self.launch()
        self.assertIsNone(error)
        for text in ("b4: 20 rows, 5 empty, 10 executing: passed", "b1: 20 rows, 5 empty, 5 executing: passed"):
            self.assertIn(text, output)

    def test_the_adapter_in_the_base_arm_stops_after_the_smoke(self):
        with patch.object(rs, "arm_checkpoint", lambda root, arm: str(root / rs.CONFIG["adapter"])):
            self.cut_at("after", STEPS[6])
            self.launch()
        self.assertStops("SPIDER_STOP: b1 on spider_smoke ran with another checkpoint, lora_rank", [])

    def test_a_smoke_with_fewer_rows_stops(self):
        self.cut_at("before", STEPS[7])
        self.launch()
        folder = rs.results_dir(self.root, "b4", "spider_smoke")
        lines = (folder / "predictions.jsonl").read_text("utf-8").splitlines()[:19]
        (folder / "predictions.jsonl").write_text("\n".join(lines) + "\n", "utf-8")
        metrics = json.loads((folder / "metrics.json").read_text())
        (folder / "metrics.json").write_text(json.dumps(dict(metrics, n=19)))
        self.assertStops("SPIDER_STOP: smoke of b4: 19 rows", [])

    def test_unequal_arms_stop(self):
        def change(split, arm, **values):
            path = rs.results_dir(self.root, arm, split) / "meta.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text("utf-8")), **values)))
        # After the smoke nothing of the test set may start, after the full run nothing is scored.
        for split, last in (("spider_smoke", 7), ("spider_test", 9)):
            self.cut_at("before", STEPS[last])
            self.launch()
            for values, pattern in ((dict(max_new_tokens=512), "another max_new_tokens"), (dict(torch="2.9.0"), "another torch"),
                                    (dict(runtime=dict(python="3.13")), "another runtime"), (dict(commit="d"), "another commit"),
                                    (dict(dtype="fp16"), "another dtype"), (dict(prompt_format="v1"), "another prompt_format"),
                                    (dict(sprime_file="x"), "another sprime_file"), (dict(gpu="Tesla P100"), "differ in gpu")):
                with self.subTest(split=split, values=values):
                    path = rs.results_dir(self.root, "b1", split) / "meta.json"
                    good = path.read_bytes()
                    change(split, "b1", **values)
                    self.assertStops(f"SPIDER_STOP: .*{pattern}", [])
                    path.write_bytes(good)
            adapter = str(self.root / rs.CONFIG["adapter"])
            for arm, values, pattern in (("b1", dict(checkpoint=adapter, lora_rank=16), "another checkpoint, lora_rank"),
                                         ("b4", dict(checkpoint=rs.CONFIG["generator"], lora_rank=None), "another checkpoint, lora_rank"),
                                         ("b4", dict(checkpoint=adapter + "-other"), "another checkpoint"),
                                         ("b4", dict(lora_rank=64), "another lora_rank")):
                with self.subTest(split=split, arm=arm, values=values):
                    path = rs.results_dir(self.root, arm, split) / "meta.json"
                    good = path.read_bytes()
                    change(split, arm, **values)
                    self.assertStops(f"SPIDER_STOP: {arm} on {split} ran with {pattern}\\.", [])
                    path.write_bytes(good)
        launch = next(self.run_dir("b4").glob("launch-*.json"))
        good = launch.read_bytes()
        launch.write_text('{"code_hash": "x"}')
        self.assertStops("b4 was launched with another code hash", [])
        launch.write_bytes(good)
        self.assertIsNone(self.launch()[1])
        self.assertEqual(self.calls, STEPS[9:])

    def test_scores_of_other_predictions_stop(self):
        self.assertIsNone(self.launch()[1])
        path = rs.results_dir(self.root, "b1", "spider_test") / "predictions.jsonl"
        path.write_bytes(path.read_bytes().replace(b"SELECT 1", b"SELECT 2"))
        self.assertStops("SPIDER_STOP: .*does not belong to the stored predictions", [])

    def test_a_mcnemar_overflow_scores_each_arm_alone(self):
        with patch.object(self.scorer, "mcnemar_exact_binomial", side_effect=OverflowError("too large")):
            output, error = self.launch()
        self.assertIsNone(error)
        scores = json.loads((self.root / "runs" / rs.SPRIME_RUN / "scores.json").read_text())
        self.assertEqual([scores["arms"][arm]["correct"]["ex"] for arm in rs.ARMS], [3, 0])
        self.assertIsNone(scores["mcnemar"])
        self.assertIn("not computed: 1,024 or more discordant pairs; each arm was scored alone", output)


class ColabTests(unittest.TestCase):
    def test_steps_run_in_their_own_process_after_one_installation(self):
        seen = []

        def run(command, **options):
            seen.append((command[1:], options.get("env", {})))
            return subprocess.CompletedProcess(command, 3 if "bad.py" in command[1] else 0)
        with patch("subprocess.run", run):
            step = rs.colab_run(Path("run"))
            self.assertEqual(seen, [])  # A finished run installs nothing.
            step("export_s_prime.py", "--x", "1")
            step("count_prompts", "a")
            with self.assertRaisesRegex(SystemExit, "^SPIDER_FAILED: bad.py ended with exit code 3"):
                step("bad.py")
        install, export, function, _ = seen
        self.assertIn("install_dependencies('.', 'evaluation')", install[0][1])
        self.assertEqual(export[0], [str(rs.REPO / "scripts" / "export_s_prime.py"), "--x", "1"])
        self.assertIn("from scripts.colab.run_spider import count_prompts; count_prompts(*sys.argv[1:])", function[0][1])
        for _, env in seen:
            self.assertEqual((env["GROUNDING_DEVICE"], env["MODEL_REVISION"], env["INSTALL_DEPS"]),
                             ("cpu", rs.CONFIG["model_revision"], "1"))

    def test_the_installed_profile_holds_both_sets_of_pins(self):
        pins = environment.requirements(environment.profile_path(rs.REPO, "evaluation"))
        for stage in ("grounding", "sft_jepa_3b"):
            for name, pin in environment.requirements(environment.profile_path(rs.REPO, stage)).items():
                self.assertEqual(str(pins[name]), str(pin))
        with patch.object(sys, "version_info", (3, 12, 13)):  # Runtime 2026.07.
            self.assertEqual(environment.validate_python_runtime("evaluation"), "2.5")

    def test_main_refuses_a_wrong_machine_and_a_dirty_tree(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "argv", ["run_spider.py", "--drive-root", tmp]), \
                patch.object(rs, "run_spider") as started, patch("torch.__version__", rs.CONTROL["torch"]), \
                patch("torch.cuda.is_available", lambda: True), patch("torch.cuda.get_device_name", lambda index: "Tesla T4"):
            with patch("torch.cuda.get_device_name", lambda index: "Tesla P100"), self.assertRaisesRegex(SystemExit, "Tesla T4"):
                rs.main()
            with patch("torch.__version__", "2.9.0+cu126"), self.assertRaisesRegex(SystemExit, "2026.07"):
                rs.main()
            with patch.object(rs, "code_provenance", lambda: dict(PROVENANCE, dirty=True)), \
                    self.assertRaisesRegex(SystemExit, "dirty"):
                rs.main()
            started.assert_not_called()
            with patch.object(rs, "code_provenance", lambda: PROVENANCE):
                rs.main()
            started.assert_called_once()


class NotebookTests(t97.NotebookHarness):
    """M32_TINH_SPIDER.ipynb with a fake run_spider.py, through the harness of the T97 test."""
    notebook, plan = NOTEBOOK, dict(spider=["SPIDER_STEP scores\nSPIDER_DONE scores.json", 0])
    code = {"scripts/colab/run_spider.py": t97.FAKE_RUNNER.replace("sys.argv[-1]", '"spider"')}
    pinned = re.search(r"^COMMIT = '(\w+)'", t97.code_cells(NOTEBOOK)[0], re.M)[1]

    def run_all(self, *args, **kwargs):
        with patch.object(t97, "COMMIT", self.pinned):  # The harness puts the commit of its own clone there.
            return super().run_all(*args, **kwargs)

    def save(self, n=2147, mcnemar=dict(mcnemar=dict(a="b4", b="b1", ex=dict(n10=321, n01=221, mcnemar_p=0.0000214)))):
        """Result files with numbers that differ between the arms."""
        runs = self.root / "runs"
        for arm, correct in (("b4", 1500), ("b1", 1400)):
            for split, size in (("spider_smoke", 20), ("spider_test", n)):
                folder = runs / f"m7-spider-{arm}-seed42" / split / "sprime"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "predictions.jsonl").write_text("".join(json.dumps(dict(
                    ex=i < correct, exec_ok=i > 1, pred_sql="" if i == 0 else "SELECT 1", peak_vram_bytes=3 * 2**30)) + "\n" for i in range(size)))
                (folder / "metrics.json").write_text(json.dumps(dict(n=size, ex=100.0 * min(correct, size) / size)))
                (folder / "meta.json").write_text('{"gpu": "G-meta"}')
            for stamp in "123":
                (runs / f"m7-spider-{arm}-seed42" / f"launch-{stamp}.json").write_text("{}")
        folder = runs / "m7-spider-sprime-seed42"
        folder.mkdir(exist_ok=True)
        entry = {arm: dict(correct=dict(ex=ex, exec_eval=ex + 10, mars_row=ex + 20), n_ex_differs_from_stored=0,
                           pct={rule: 100.0 * (ex + more) / 2147 for rule, more in (("ex", 0), ("exec_eval", 10), ("mars_row", 20))})
                 for arm, ex in (("b4", 1500), ("b1", 1400))}
        for name, content in dict(
                screen=dict(commit="c" * 40, runtime=dict(python="P", torch="T", colab_release="R")), scores=dict(n=2147, arms=entry, **mcnemar),
                prompt_lengths=dict(spider_test=dict(max=900, over_limit=7), spider_smoke=dict(max=800, over_limit=0)),
                retrieval_metrics_spider_test=dict(n=2147, table_recall=0.91, column_recall=0.92, join_connected_rate=0.93),
                retrieval_metrics_spider_smoke=dict(n=20, table_recall=0.81, column_recall=0.82, join_connected_rate=0.83)).items():
            (folder / f"{name}.json").write_text(json.dumps(content))

    def test_file(self):
        raw = NOTEBOOK.read_text("utf-8")
        notebook = json.loads(raw)
        model = json.loads((NOTEBOOK.parent / "M32_THANH_CONTROL43.ipynb").read_text("utf-8"))
        self.assertEqual({k: v for k, v in notebook.items() if k != "cells"}, {k: v for k, v in model.items() if k != "cells"})
        for cell in notebook["cells"][1:]:
            ast.parse("".join(cell["source"]))
            self.assertEqual((cell["cell_type"], cell["outputs"], cell["execution_count"]), ("code", [], None))
        self.assertEqual("".join(notebook["cells"][2]["source"]), "".join(model["cells"][2]["source"]))  # Fetches the code.
        self.assertEqual(re.findall(r"\b[0-9a-f]{40}\b", raw), [self.pinned])
        self.assertNotRegex(raw.lower(), r"bird.?dev|control|seed43|[\w.]+@[\w.]+|hf_|token =|secret|access")
        text = "".join(notebook["cells"][0]["source"])
        for part in ("T4", "2026.07", "một** tab", "ước tính", "1,5 giờ", "5 đến 7 giờ", "Chắc chắn phải chạy qua nhiều phiên", "45 phút đầu", "giữ tab mở", "Chỉ chạy **một lần**",
                     "không chạy lại để lấy số đẹp hơn", "DỪNG", "HOÀN TẤT", rs.SPRIME_RUN, *rs.ARMS.values()):
            self.assertIn(part, text)

    def test_the_pinned_commit_holds_this_code(self):
        def git(*args):
            return subprocess.run(["git", "-C", str(rs.REPO), *args], capture_output=True, text=True)
        if git("cat-file", "-e", self.pinned).returncode:
            self.skipTest("the history of this clone does not hold the pinned commit")
        self.assertEqual(git("merge-base", "--is-ancestor", self.pinned, "HEAD").returncode, 0)
        changed = git("diff", "--name-only", self.pinned, "HEAD", "--", "scripts", "src", "requirements")
        self.assertEqual((changed.returncode, changed.stdout), (0, ""))

    def test_report_on_success(self):
        self.save()
        passed, output = self.run_all()
        self.assertEqual((passed, self.calls(), self.drive.flushed), (4, [""], 1), output)
        for line in ("Run id: m7-spider-sprime-seed42, m7-spider-b4-seed42, m7-spider-b1-seed42",
                     "Runtime và GPU: R, Python P, torch T, G-meta", "Commit: " + "c" * 40,
                     "S' của bộ test: độ phủ bảng (trung bình) 0.91, độ phủ cột (trung bình) 0.92, nối được 0.93, 2147 câu; prompt dài nhất 900 token, quá 2.048 token: 7 câu",
                     "S' của 20 câu dev: độ phủ bảng (trung bình) 0.81", "chạy thử 20 câu dev: 18 câu chạy được, 1 câu rỗng / 20",
                     "bộ test: 2145 câu chạy được, 1 câu rỗng / 2147", "bộ nhớ GPU cao nhất: 3.00 GiB", "chạy lại 2 lần",
                     "McNemar theo EX (quy tắc chính): chỉ B4 đúng 321 câu, chỉ mô hình gốc đúng 221 câu, p = 2.14e-05\n",
                     "Người chạy: (tự điền)", "số câu chấm lại khác lúc chạy: 0"):
            self.assertIn(line, output)
        b4, b1 = output[output.index("B4 (đã train"):].split("Mô hình gốc, run id m7-spider-b1-seed42:")
        for part, ex in ((b4, 1500), (b1, 1400)):
            self.assertIn(f"EX, tập hàng bằng nhau (quy tắc của đề tài): {ex} câu đúng / 2147 ({100 * ex / 2147:.2f}%)", part)
            self.assertIn(f"không phải test-suite accuracy: {ex + 10} câu đúng / 2147", part)
            self.assertIn(f"script công khai của MARS-SQL: {ex + 20} câu đúng / 2147", part)
        self.assertTrue(output.rstrip().endswith("rồi đóng tab được."))
        self.assertNotIn("DỪNG", output)

    def test_the_report_gives_the_note_when_mcnemar_was_not_computed(self):
        note = "not computed: 1,024 or more discordant pairs; each arm was scored alone"
        self.save(mcnemar=dict(mcnemar=None, mcnemar_note=note))
        passed, output = self.run_all()
        self.assertEqual(passed, 4, output)
        self.assertIn(f"McNemar theo EX (quy tắc chính): {note}\n", output)

    def test_missing_answers_give_no_report(self):
        for name in ("predictions", "metrics", "scores"):
            self.save()
            folder = self.root / "runs" / ("m7-spider-sprime-seed42" if name == "scores" else "m7-spider-b1-seed42/spider_test/sprime")
            path = next(folder.glob(f"{name}.json*"))
            path.write_bytes(path.read_bytes()[:-60])
            passed, output = self.run_all()
            self.assertEqual((passed, self.drive.flushed), (3, 0))
            self.assertStopped(output, "không khớp hoặc thiếu câu.*gửi Leader")
            self.assertNotIn("Người chạy", output)

    def test_wrong_machine_stops_first(self):
        for wrong in (dict(torch="2.9.0+cu126"), dict(python="3.13.1"), dict(gpu="Tesla P100"), dict(gpu="")):
            passed, output = self.run_all(**wrong)
            self.assertEqual((passed, self.drive.mounted, self.repo.exists(), self.calls()), (0, 0, False, []))
            self.assertStopped(output, "2026.07|T4")

    def test_failures_stop_without_a_report(self):
        refused = "REFUSED: another session is running x (last heartbeat 4 min ago). If it was cut, wait 17 minutes and run"
        for answer, pattern in (([str(rs.stop("smoke of b4: 20 rows, 6 empty, 14 executing.")), 1], "Không Run all lại.*gửi Leader.*6 empty"),
                                (["Traceback", 1], "không chạy xong .*gửi Leader"), (["nothing", 0], "không chạy xong"),
                                (["SPIDER_DONE x", 1], "không chạy xong"), ([refused, 1], "chờ 17 phút, rồi Run all lại"),
                                (["x.OwnershipLost: STOPPED: a newer launch now runs x.", 1], "chờ 20 phút, rồi Run all lại"),
                                ([str(rs.drive_unreadable(Path("c"), OSError(5, "x"))), 1], "vì Drive không đọc được")):
            with self.subTest(answer):
                passed, output = self.run_all(dict(spider=answer))
                self.assertEqual((passed, self.drive.flushed), (2, 0))
                self.assertStopped(output, pattern)
                self.assertNotIn("Người chạy", output)
        for start in (1, 2, 3):  # After a failure no cell can be started by hand.
            self.namespace["PASSED"].clear()
            passed, output = self.run_all(start=start)
            self.assertEqual(passed, 0)
            self.assertStopped(output, "ô phía trên chưa đạt")

    def test_progress_names_the_step_and_the_answers(self):
        self.save()
        self.run_all()
        partial = self.root / "runs" / "m7-spider-b4-seed42" / "spider_test" / "sprime" / "generations.partial.jsonl"
        partial.write_text('{"a": 1}\n{"a": 2}\n{"a"')
        waits, ticks, out = [], iter([False, True]), io.StringIO()
        with contextlib.redirect_stdout(out):
            self.namespace["watch"](["SPIDER_STEP b4 on spider_test\n", "[generator_only] 25/2147\n"],
                                    types.SimpleNamespace(wait=lambda seconds: waits.append(seconds) or next(ticks)))
        self.assertEqual(waits, [120, 120])
        self.assertIn("bước: b4 on spider_test | B4: thử 0/20, test 2/2147 câu | mô hình gốc: thử 0/20, test 0/2147 câu", out.getvalue())


if __name__ == "__main__":
    unittest.main()
