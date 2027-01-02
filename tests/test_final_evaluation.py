"""T109: evaluation of a finished run of the final recipe on cal-B and BIRD-dev."""
import contextlib
import hashlib
import importlib
import io
import itertools
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from scripts.colab import run_screen as rs
from scripts.colab.run_stage import LOCAL_DB_DIR
from src.training import rich_schema
from tests.test_screens import save_valid_checkpoint, tree, write_results

REPO = Path(__file__).resolve().parents[1]
RUNS = [(name, seed) for name in rs.FINAL for seed in rs.CONTROL_SEEDS]
CODE = dict(commit="c", code_hash="h", dirty=False)
JOINT = {key: dict(dict.fromkeys(values), sft_data="runs/j/a.jsonl", sft_sha256="a", expected_rows=6993,
                   **({"max_new_tokens": 576} if "trace" in key else {})) for key, values in rs.JOINT_DATA.items()}
DRIVE = "/content/drive/MyDrive/Text2SQL_Colab"
B4 = {"RUN_S54_BIRD_DEV": "1", "S54_BASELINE": "b4", "S54_RUN_DIR": f"{DRIVE}/runs/m5-eval-b4-seed42", "S54_SCHEMA_MODE": "sprime",
      "TRAINING_DATA_PATHS": os.pathsep.join(f"{DRIVE}/data/{name}.jsonl" for name in ("train", "sft_train", "grpo_train")),
      "SPRIME_FILE": f"{DRIVE}/runs/m1-grounding-seed42-r2/export/s_prime_test.jsonl", "DB_DIR": "/content/bird_db",
      "GENERATOR_CHECKPOINT": f"{DRIVE}/runs/m3-sft-jepa-seed42/train/sft_jepa_3b/checkpoint-838"}


def recipe(*factors, name="final-jepa", seed=42):
    return rs.screen_config(name, seed, dict(state="frozen", factors=list(factors), sha256="r"))


def cell_commands(variables, source=None):
    """Commands of the S5.4 cell for these variables, with the paths of this machine taken out."""
    if source is None:
        cells = json.loads((REPO / "notebooks" / "05_end_to_end_evaluation.ipynb").read_text("utf-8"))["cells"]
        source = "".join(next(c for c in cells if c.get("id") == "05-cell-s54-birddev")["source"])
    started = []
    with patch.dict(os.environ, variables, clear=True), patch("subprocess.run", lambda command, **options: started.append(command)), \
            contextlib.redirect_stdout(io.StringIO()):
        exec(source, dict(os=os, sys=sys, Path=Path, REPO_DIR=REPO, SMOKE=False, SEED=42,
                          paths=types.SimpleNamespace(data_dir=Path(f"{DRIVE}/data"))))
    return [[arg.replace(sys.executable, "python").replace("\\", "/").replace(REPO.as_posix(), "repo") for arg in command]
            for command in started]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Same stub as tests/test_screens.py: src.evaluation imports the POSIX-only resource module.
        try:
            import resource  # noqa: F401
        except ImportError:
            sys.modules["resource"] = types.ModuleType("resource")
            cls.addClassCleanup(cls._unload)
        cls.script = importlib.import_module("scripts.eval_generator_only")

    @staticmethod
    def _unload():
        for name in [n for n in sys.modules if n in ("resource", "scripts.eval_generator_only", "scripts.generate_candidates")
                     or n.split(".")[:2] == ["src", "evaluation"]]:
            del sys.modules[name]
            parent, _, child = name.rpartition(".")
            if child in vars(sys.modules.get(parent, object)):  # Else `from scripts import ...` in another test finds the old module.
                delattr(sys.modules[parent], child)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class TestArguments(Base):
    def options(self, args):
        return vars(self.script.parse_args([*args, "--db-dir", LOCAL_DB_DIR]))

    def dev_options(self, args):
        """Arguments after run_stage and the S5.4 cell."""
        commands = []
        rs.colab_evaluate_dev(Path("/d"), lambda command, **options: commands.append(command))(args)
        command, env = rs.s54_command(commands[0])
        self.assertEqual(Path(command[1]), REPO / "scripts" / "eval_generator_only.py")
        self.assertEqual((env["NB05_S54_BIRD_DEV"], env["NB05_CELL_ID"]), ("1", "05-cell-s54-birddev"))
        self.assertFalse([arg for arg in commands[0] if arg.startswith("NB05_")])  # Only the cell opens the gate.
        return vars(self.script.parse_args(command[2:]))

    def test_a_split_changes_only_its_files_and_the_overlap_check(self):
        root, seen = Path("/d"), 0
        export = root / "runs" / "m1-grounding-seed42-r2" / "export"
        shell = dict(RUN_S54_V1="1", RUN_S54_V0F="1", S54_MAX_NEW_TOKENS="9", S54_BIRD_ROOT="/other", SEED="7", PROMPT_FORMAT="v1")
        with patch.object(rs, "JOINT_DATA", JOINT), patch.dict(os.environ, shell):  # The shell changes nothing.
            for size in range(1, 7):
                for factors in itertools.combinations(rs.FINAL_FACTORS, size):
                    for name, seed in RUNS:
                        try:
                            config = recipe(*factors, name=name, seed=seed)
                        except SystemExit:
                            continue
                        seen += 1
                        before = self.options(rs.evaluation_args(name, config, root, root / "c"))
                        for split, read, file in (("cal_b", self.options, "s_prime_cal_b.jsonl"),
                                                  ("bird_dev", self.dev_options, "s_prime_test.jsonl")):
                            after = read(rs.evaluation_args(name, rs.split_config(name, config, split), root, root / "c"))
                            self.assertEqual({k: v for k, v in after.items() if v != before[k]}, dict(
                                split=split, sprime_file=str(export / file), train_data=[str(root / "data" / "train.jsonl")]))
        self.assertEqual(seen, 282)  # 138 of T104 and 144 with a joint file.

    def test_control_on_cal_b(self):
        config = rs.screen_config("control")
        args = rs.evaluation_args("control", rs.split_config("control", config, "cal_b"), Path("/d"), Path("/d/c"))
        before = self.options(rs.evaluation_args("control", config, Path("/d"), Path("/d/c")))
        self.assertEqual({k for k, v in self.options(args).items() if v != before[k]}, {"split", "sprime_file", "train_data"})

    def test_results_folder_and_stage_command(self):
        config, commands = recipe("schema", name="final-nojepa", seed=43), []
        target = rs.split_config("final-nojepa", config, "bird_dev")
        self.assertEqual(rs.results_dir("final-nojepa", target, Path("/d")),
                         Path("/d/runs/m5-eval-final-nojepa-seed43/bird_dev/sprime_rich"))
        rs.colab_evaluate_dev(Path("/d"), lambda command, **options: commands.append(command))(
            rs.evaluation_args("final-nojepa", target, Path("/d"), Path("/d/c")))
        self.assertEqual([Path(commands[0][1]).name, *commands[0][2:6]],
                         ["run_stage.py", "--stage", "evaluation", "--run-id", "m5-eval-final-nojepa-seed43"])

    def test_pinned_files(self):
        self.assertEqual({split: (s["sprime_sha256"], s["data_file"], s["data_sha256"]) for split, s in rs.SPLITS.items()}, {
            "cal_b": ("1c2b2294557824a85a0424b642c41d944c126bdf1460a13d05283dbfeab498e0", "data/cal_b.jsonl",
                      "8c2a175513ca4e14b8e1ffeaa76a53b08274230b20f5809d1c29612f63b067d6"),
            "bird_dev": ("c2709f0e4d2e88379a4cddb392851eb38ee2bb6e58641d2f94902fb66a8fcab5", "data/test.jsonl",
                         "c95d7c38b797fdfa2b5658f294710a888963d1d132c8abaa5a12de3b61736bff")})


class TestNotebookCell(Base):
    def test_the_stored_b4_run_keeps_its_command(self):
        # Recorded by running the cell of 4ba1299.
        export = f"{DRIVE}/runs/m1-grounding-seed42-r2/export"
        self.assertEqual(cell_commands(B4), [[
            "python", "repo/scripts/eval_generator_only.py", "--run-dir", f"{DRIVE}/runs/m5-eval-b4-seed42", "--baseline", "b4",
            "--split", "bird_dev", "--schema-mode", "sprime", "--data-dir", f"{DRIVE}/data", "--db-dir", "/content/bird_db",
            "--train-data", *(f"{DRIVE}/data/{name}.jsonl" for name in ("train", "sft_train", "grpo_train")),
            "--prompt-format", "v2", "--seed", "42", "--checkpoint", B4["GENERATOR_CHECKPOINT"],
            "--sprime-file", f"{export}/s_prime_test.jsonl"]])

    def variant_hash(self, source=None, **more):
        results = self.root / "k1" / "bird_dev" / "sprime"
        results.mkdir(parents=True, exist_ok=True)
        (results / "predictions.jsonl").write_text("{}\n")
        commands = cell_commands(dict(B4, S54_RUN_DIR=str(self.root / "k1"), S54_V1_RUN_DIR=str(self.root / "v1"), **more), source)
        self.assertEqual(len(commands), 2)
        text = json.dumps(commands).replace(self.root.as_posix(), "tmp")
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def test_v1_and_v0f_keep_their_commands(self):
        # Recorded by running the cell of 4ba1299.
        self.assertEqual([self.variant_hash(RUN_S54_V1="1"), self.variant_hash(RUN_S54_V0F="1")], ["6a7218cb6a2a140a", "ac07ace2616d1c53"])

    def test_new_variables(self):
        rich = dict(B4, S54_SCHEMA_MODE="sprime_rich")
        command = cell_commands(dict(rich, S54_MAX_PROMPT_LENGTH="3072", S54_MAX_NEW_TOKENS="512", S54_BIRD_ROOT="/b"))[0]
        self.assertEqual(command[-8:], ["--sprime-file", B4["SPRIME_FILE"], "--max-prompt-length", "3072",
                                        "--max-new-tokens", "512", "--bird-root", "/b"])
        del rich["SPRIME_FILE"]
        with self.assertRaisesRegex(ValueError, "SPRIME_FILE must be set when S54_SCHEMA_MODE='sprime_rich'"):
            cell_commands(rich)


class RunBase(Base):
    NAME = "final-jepa"

    def finish(self, config, code=CODE, **meta):
        """A finished training and cal-A 662 evaluation."""
        out = rs.training_dir(self.root, self.NAME)
        save_valid_checkpoint(out, 838)
        (out / "metrics.jsonl").write_text(json.dumps(dict(event="finished", optimizer_steps=838)) + "\n")
        (out.parents[1] / "screen.json").write_text(json.dumps(rs.launch_record(self.NAME, config, code)))
        results = rs.results_dir(self.NAME, config, self.root)
        write_results(results)
        (results / "meta.json").write_text(json.dumps(dict(
            commit=code["commit"], **{k: config[k] for k in ("split", "seed", "prompt_format", "schema_mode", "max_prompt_length",
                                                  "max_new_tokens")}) | meta))
        return out, results

    def run_split(self, config, split="cal_b", evaluate=None, **code):
        with contextlib.redirect_stdout(io.StringIO()):
            return rs.run_split(self.NAME, config, split, self.root, dict(CODE, **code), evaluate)

    def assertRefused(self, config, message, splits=tuple(rs.SPLITS), **code):
        before = tree(self.root)
        for split in splits:
            with self.assertRaisesRegex(SystemExit, message):
                self.run_split(config, split, **code)  # evaluate=None: a call would fail otherwise.
        self.assertEqual(tree(self.root), before)


class TestStoredControl(RunBase):
    NAME = "control"

    def test_only_the_pinned_code_is_accepted_beside_the_current_one(self):
        config = rs.screen_config("control")
        folder = self.root / "runs" / "m5-eval-m32-control-seed42" / "cal_b" / "sprime"
        for code in (rs.CONTROL_CODE, CODE):
            out, _ = self.finish(config, code)
            record = (out.parents[1] / "screen.json").read_bytes()
            self.assertEqual(self.run_split(config, evaluate=lambda args: write_results(folder)), folder)
            self.assertEqual((out.parents[1] / "screen.json").read_bytes(), record)
            for path in folder.iterdir():
                path.unlink()
        for code, message in ((dict(rs.CONTROL_CODE, commit="0" * 40), "another commit"),
                              (dict(rs.CONTROL_CODE, commit=rs.CONTROL_CODE["commit"][:7]), "another commit"),
                              (dict(rs.CONTROL_CODE, code_hash="h"), "another code_hash")):
            self.finish(config, code)
            self.assertRefused(config, message, ("cal_b",))
        self.finish(config, rs.CONTROL_CODE)
        self.assertRefused(dict(config, max_steps=838, warmup_steps=1), "another config", ("cal_b",))
        self.assertRefused(config, "on bird_dev: only the final recipe", ("bird_dev",))
        self.finish(config, rs.CONTROL_CODE, commit="c")  # cal-A was evaluated with other code.
        self.assertRefused(config, "cal_a662.* was made with another commit", ("cal_b",))

    def test_the_pinned_configuration_is_the_current_one(self):
        # Configuration and evaluation arguments, recorded by running the code of c67c57e.
        config, root = rs.screen_config("control"), Path("/d")
        args = [arg.replace("\\", "/") for arg in rs.evaluation_args("control", config, root, root / "c")]
        self.assertEqual(hashlib.sha256(json.dumps([config, args], sort_keys=True).encode()).hexdigest()[:16], "7473af94f4d25bf8")


class TestRefusals(RunBase):
    def test_a_final_run_of_the_stored_control_code_is_refused(self):
        for name in rs.FINAL:
            with patch.object(self, "NAME", name):
                config = recipe("cosine", name=name)
                self.finish(config, rs.CONTROL_CODE)
                self.assertRefused(config, "another commit")

    def test_unfinished_runs(self):
        config = recipe("cosine")
        self.assertRefused(config, "not finished")
        out, results = self.finish(config)
        for path in (results / "cost.json", results / "predictions.jsonl", results / "meta.json", out / "metrics.jsonl",
                     out.parents[1] / "screen.json", out / "checkpoint-838" / "training_state.pt"):
            kept = path.read_bytes()
            path.unlink()
            with self.subTest(path.name):
                self.assertRefused(config, "not finished")
            path.write_bytes(kept)
        (results / "predictions.jsonl").write_text("{}\n")
        self.assertRefused(config, "not finished")

    def test_another_commit_or_configuration(self):
        config = recipe("cosine")
        self.finish(config)
        self.assertRefused(config, "another commit", commit="other")
        self.assertRefused(config, "another code_hash", code_hash="other")
        self.assertRefused(dict(config, recipe_sha256="other"), "another config")
        self.assertRefused(dict(config, max_new_tokens=512), "another max_new_tokens")
        self.finish(config, commit="other")
        self.assertRefused(config, "cal_a662.* was made with another commit")

    def test_a_cut_evaluation_resumes_and_a_finished_one_is_kept(self):
        config, calls = recipe("cosine"), []
        out, cal_a = self.finish(config)
        kept = tree(out), tree(cal_a)
        folder = self.root / "runs" / "m5-eval-final-jepa-seed42" / "cal_b" / "sprime"

        def cut(args):
            calls.append(args)
            write_results(folder)
            (folder / "cost.json").unlink()
        with self.assertRaisesRegex(SystemExit, "ended without complete results"):
            self.run_split(config, evaluate=cut)

        def rest(args):
            calls.append(args)
            self.assertFalse((folder / "metrics.json").exists())  # Set aside, so the evaluation can write it again.
            write_results(folder)
        self.assertEqual(self.run_split(config, evaluate=rest), folder)
        self.assertEqual(self.run_split(config), folder)
        self.assertEqual((len(calls), calls[0]), (2, calls[1]))
        self.assertEqual((tree(out), tree(cal_a)), kept)

    def main(self, *args, **parts):
        with patch.object(sys, "argv", ["run_screen.py", *args]), contextlib.redirect_stderr(io.StringIO()), \
                patch.multiple(rs, **dict(dict(ensure_drive=None), **parts)):  # None: a call would fail otherwise.
            rs.main()

    def frozen(self, text='{"state": "frozen", "factors": ["cosine"]}'):
        path = self.root / "recipe.json"
        path.write_text(text)
        return path

    def test_refused_before_drive(self):
        for split in rs.SPLITS:
            for name, seed in RUNS:
                with self.assertRaisesRegex(SystemExit, "recipe is locked"):
                    self.main("--screen", name, "--seed", str(seed), "--split", split,
                              RECIPE=self.frozen('{"state": "locked", "factors": ["cosine"]}'))
            for name in set(rs.RUNS) - {"longcot", "control"}:
                with self.assertRaisesRegex(SystemExit, f"Refusing {name} with seed 42 on {split}"):
                    self.main("--screen", name, "--split", split)
            for seed in ("43", "44"):
                with self.assertRaisesRegex(SystemExit, f"Refusing control with seed {seed} on {split}"):
                    self.main("--screen", "control", "--seed", seed, "--split", split)
            with self.assertRaisesRegex(SystemExit, "Refusing final-jepa with seed 45"):
                self.main("--screen", "final-jepa", "--seed", "45", "--split", split, RECIPE=self.frozen())
        with self.assertRaisesRegex(SystemExit, "Refusing control with seed 42 on bird_dev"):
            self.main("--screen", "control", "--split", "bird_dev")
        with self.assertRaises(SystemExit):
            self.main("--screen", "control", "--split", "cal_a662")

    def test_main_reaches_the_evaluation_of_the_split_only(self):
        seen, checked, recipe_file = [], [], self.frozen()
        parts = dict(RECIPE=recipe_file, ensure_drive=lambda root: None, code_provenance=lambda: CODE, run_screen=None,
                     check_inputs=lambda config, root: checked.append(config), run_split=lambda *a: seen.append(a),
                     colab_evaluate="here", colab_evaluate_dev=lambda root: "notebook 05")
        for split, evaluate in (("cal_b", "here"), ("bird_dev", "notebook 05")):
            self.main("--screen", "final-nojepa", "--seed", "44", "--split", split, "--drive-root", "/d", **parts)
            name, config, *rest = seen.pop()
            self.assertEqual((name, config["split"], rest), ("final-nojepa", "cal_a662", [split, Path("/d"), CODE, evaluate]))
            self.assertEqual(checked.pop(), {**config, **rs.SPLITS[split]})

    def test_another_sha256(self):
        import torch
        for split in rs.SPLITS:
            config, hashes = rs.split_config(self.NAME, recipe("cosine"), split), {}
            for file, sha in (("sft_data", "sft_sha256"), ("sprime_file", "sprime_sha256"), ("data_file", "data_sha256")):
                path = self.root / config[file]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(file.encode())
                hashes[sha] = hashlib.sha256(file.encode()).hexdigest()
            with patch.object(torch, "__version__", rs.CONTROL["torch"]), patch.object(torch.cuda, "is_available", lambda: True):
                rs.check_inputs({**config, **hashes}, self.root)
                for sha in hashes:
                    with self.assertRaisesRegex(SystemExit, "differs from the frozen sha256"):
                        rs.check_inputs({**config, **hashes, sha: config[sha]}, self.root)


class TestPrompts(Base):
    """The real evaluation on a small database that stands for all databases of a split."""
    GATE = {"NB05_S54_BIRD_DEV": "1", "NB05_CELL_ID": "05-cell-s54-birddev"}

    def setUp(self):
        super().setUp()
        (self.root / "data").mkdir()
        connection = sqlite3.connect(self.root / "tiny.sqlite")
        connection.executescript("CREATE TABLE a(x TEXT); CREATE TABLE b(y TEXT); INSERT INTO a VALUES ('red'), ('blue'), ('green');"
                                 "INSERT INTO b VALUES ('hidden')")
        connection.close()
        self.train("Another question")
        self.gold("SELECT x FROM a")

    def jsonl(self, name, rows):
        (self.root / name).write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))

    def train(self, question):
        self.jsonl("data/train.jsonl", [dict(db_id="other", question=question)])

    def gold(self, sql):
        for stem in ("cal_b", "test"):
            self.jsonl(f"data/{stem}.jsonl", [dict(db_id="tiny", question=q, evidence="", SQL=sql, gold_note="SECRET")
                                              for q in ("Is green there?", "How many?")])
            self.jsonl(f"{stem}_s.jsonl", [dict(question_id=f"{stem}:{i}", db_id="tiny", tables=["a"]) for i in range(2)])

    def describe(self, parent):
        folder = self.root / parent / "tiny" / "database_description"
        folder.mkdir(parents=True)
        (folder / "a.csv").write_text("original_column_name,column_description\nx,the colour\n")

    def evaluate(self, split, run, *more, generate=None, gate=GATE):
        config = rs.split_config("final-jepa", recipe("schema"), split)
        argv = rs.evaluation_args("final-jepa", config, self.root, self.root / "checkpoint")
        args = self.script.parse_args([*argv, "--run-dir", str(self.root / run), "--db-dir", str(self.root), "--bird-root", str(self.root),
                                       "--sprime-file", str(self.root / f"{Path(config['data_file']).stem}_s.jsonl"), *more])
        prompts = []

        def answer(question, schema, evidence):
            prompts.append((question, schema, evidence))
            return dict(sql="SELECT x FROM a", tokens_in=1, tokens_out=1, overlength=False)
        with patch.dict(os.environ, gate), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(self.script, "code_provenance", lambda: CODE):
            metrics = self.script.run_eval_generator_only(
                args, generate_fn=generate(answer) if generate else answer, expected_bird_dev_n=2, expected_bird_dev_dbs=1,
                expected_cal_b_n=2, tokenizer=types.SimpleNamespace(encode=lambda text, **options: text))
        self.assertEqual((metrics["split"], metrics["n"]), (split, 2))
        return prompts

    def test_descriptions_of_both_archives_and_no_gold(self):
        for split, parent in (("cal_b", "train/train_databases"), ("bird_dev", "dev_20240627/dev_databases")):
            self.gold("SELECT x FROM a")
            self.describe(parent)
            prompts = self.evaluate(split, f"{split}1")
            text = "CREATE TABLE `a` (\n    `x` TEXT -- the colour, example: ['red', 'blue']%s\n);"
            self.assertEqual(prompts, [("Is green there?", text % ", in question: ['green']", ""), ("How many?", text % "", "")])
            self.gold("SELECT y FROM b WHERE y = 'hidden'")  # Another gold: the same prompts.
            with patch.object(self.script, "gold_tables", side_effect=AssertionError("gold read")):
                self.assertEqual(self.evaluate(split, f"{split}2"), prompts)
            (self.root / parent / "tiny" / "database_description" / "a.csv").unlink()
            (self.root / parent / "tiny" / "database_description").rmdir()

    def test_description_folder(self):
        for parent in ("dev_20240627/dev_databases", "train/train_databases"):  # A name in both keeps its train folder.
            self.describe(parent)
            self.assertEqual(rich_schema.description_folder(self.root, "tiny"), self.root / parent / "tiny" / "database_description")
        with self.assertRaisesRegex(FileNotFoundError, "other.database_description is missing, also in dev_20240627"):
            rich_schema.description_folder(self.root, "other")

    def test_a_missing_folder_stops_before_the_model(self):
        for split in rs.SPLITS:
            with patch("src.training.runtime.load_causal_model", side_effect=AssertionError("model loaded")), \
                    patch("src.training.runtime.check_prompt_format"), patch("src.training.runtime.seed_everything"), \
                    self.assertRaisesRegex(FileNotFoundError, "database_description is missing"):
                self.evaluate(split, "r", generate=lambda answer: None)

    def test_the_launch_file_names_both_commits(self):
        self.describe("train/train_databases")
        (self.root / "screen.json").write_text(json.dumps(dict(commit="trained")))  # The checkpoint lies in this folder.
        self.evaluate("cal_b", "r")
        launch = json.loads(next((self.root / "r").glob("launch-*.json")).read_text())
        self.assertEqual((launch["commit"], launch["checkpoint_commit"]), ("c", "trained"))
        for other in ("Qwen/Qwen2.5-Coder-3B-Instruct", str(self.root.parent / "none" / "checkpoint")):
            self.assertIsNone(self.script.checkpoint_commit(other))

    def test_overlap_with_the_training_file_stops(self):
        self.describe("train/train_databases")
        self.train("  how   MANY? ")
        for split in rs.SPLITS:
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.evaluate(split, "r", generate=lambda answer: self.fail)

    def test_bird_dev_outside_the_cell_or_with_a_limit_writes_nothing(self):
        self.describe("dev_20240627/dev_databases")
        before = tree(self.root)
        for gate in (dict.fromkeys(self.GATE, ""), dict(self.GATE, NB05_CELL_ID="05-cell-4"), dict(self.GATE, NB05_S54_BIRD_DEV="")):
            with self.assertRaisesRegex(SystemExit, "may only be run from the S5.4 cell"):
                self.evaluate("bird_dev", "r", gate=gate)
        with self.assertRaisesRegex(SystemExit, "--limit is forbidden"):
            self.evaluate("bird_dev", "r", "--limit", "1")
        self.assertEqual(tree(self.root), before)


class TestCpuCheck(unittest.TestCase):
    def test_both_arms_on_both_splits_with_one_cut(self):
        try:
            import tokenizers, torch, transformers  # noqa: F401,E401
        except ImportError:
            self.skipTest("PyTorch and Transformers required")
        for name, split in (*itertools.product(rs.FINAL, rs.SPLITS), ("control", "cal_b")):
            with self.subTest(name, split=split):
                result = subprocess.run([sys.executable, str(REPO / "scripts" / "colab" / "run_screen.py"), "--screen", name,
                                         "--split", split, "--cpu-check"], capture_output=True, text=True, encoding="utf-8",
                                        cwd=REPO, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])
                self.assertEqual(result.stdout.count("simulated cut in evaluate"), 1)
                self.assertIn(f"CPU_CHECK_OK {name} {split} checkpoint-4", result.stdout)


if __name__ == "__main__":
    unittest.main()
