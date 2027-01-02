"""T111: the Pass@4 filter in row ranges and GRPO with the prompt of the final recipe (tiny CPU policy, no downloads)."""
import contextlib
import functools
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zlib

from scripts.colab import run_final_grpo as rf
from scripts.colab import run_screen as rs
from src.training import grpo_reward, run_owner, s4_data
from src.training import s4_pass_at_4 as p4
from src.training.runtime import build_prompt
from src.training.train_grpo_generator import run_grpo_training
from src.training.train_sft_generator import CompletionOnlyDataCollator
from tests.test_generation_training import ByteTokenizer, torch

N = 12
LONG, EDGE, BROKEN = 3, 4, 7  # Rows: one token over the prompt limit, exactly at it, gold that fails.
DDL = "CREATE TABLE t(x);"
GOLD = "SELECT x FROM t WHERE x < 424242"


def s2_row(i):
    question = f"Question {i}?"
    if i in (LONG, EDGE):
        size = 2048 - 256 - 1 + (i == LONG)  # ByteTokenizer adds one token.
        question += "q" * (size - len(build_prompt(question, DDL, "hint")))
    return dict(question_id=f"grpo_train:{i}", db_id="tiny", question=question, evidence="hint", schema=DDL,
                SQL="SELECT x FROM missing" if i == BROKEN else GOLD)


class Tokenizer(ByteTokenizer):
    def __init__(self):
        self.prompts = []

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            self.prompts.append(text)
        return super().encode(text, add_special_tokens)


if torch is not None:
    from tests.test_generation_training import TinyPolicy

    class Policy(TinyPolicy):
        def __init__(self):
            super().__init__()
            self.seeds, self.caps, self.sampling = [], [], []

        def generate(self, input_ids, generation_config=None, **kwargs):
            self.seeds.append(torch.initial_seed())
            if generation_config is not None:
                self.caps.append(generation_config.max_new_tokens)
                self.sampling.append(tuple(getattr(generation_config, key) for key in (
                    "do_sample", "temperature", "top_p", "top_k", "repetition_penalty")))
                kwargs["max_new_tokens"] = 4
            return super().generate(input_ids, **kwargs)


class Cut(Exception):
    pass


def jsonl(path, rows):
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    return path


@unittest.skipIf(torch is None, "PyTorch not installed")
class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import resource  # noqa: F401
        except ImportError:  # Windows: src.evaluation imports this POSIX module; same stub as in test_screens.py.
            sys.modules["resource"] = types.ModuleType("resource")
            cls.addClassCleanup(cls._unload)

    @staticmethod
    def _unload():
        for name in [n for n in sys.modules if n == "resource" or n.split(".")[:2] == ["src", "evaluation"]]:
            del sys.modules[name]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for context in (patch.dict(os.environ, CHECKPOINT_SYNC_ENABLED="0"),
                        patch.object(run_owner, "SESSION_FILE", self.root / "session"), contextlib.redirect_stdout(io.StringIO())):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)
        for key in ("PROMPT_FORMAT", "S4_SFT_DATA", "S4_S2_SOURCE", "S4_GOLD_CACHE_DIR"):
            os.environ.pop(key, None)
        with contextlib.closing(sqlite3.connect(self.root / "tiny.sqlite")) as connection:
            connection.execute("CREATE TABLE t(x)")
        self.source = jsonl(self.root / "grpo_train_filtered.jsonl", [s2_row(i) for i in range(N)])
        pins = patch.multiple(s4_data, S2_APPROVED_ROWS=N, S2_SHA256_PREFIX=hashlib.sha256(self.source.read_bytes()).hexdigest())
        pins.start()
        self.addCleanup(pins.stop)
        grpo_reward.build_s4_gold_cache(self.source, self.root, self.root / "gold_cache")
        self.rows = s4_data.load_verified_s2(self.source)[0]
        self.cache = grpo_reward.open_s4_gold_cache(self.source, self.root / "gold_cache")
        self.cache.score = lambda response, question_id, db: 1.0 if zlib.crc32(response.encode()) % 2 else 0.1
        self.checkpoint = self.adapter("v2")
        torch.manual_seed(5)
        self.policy, self.tokenizer = Policy(), Tokenizer()
        loader = patch("src.training.runtime.load_causal_model", side_effect=lambda *a, **k: (self.policy, self.tokenizer))
        self.loader = loader.start()
        self.addCleanup(loader.stop)

    def adapter(self, prompt_format):
        folder = self.root / f"sft-{prompt_format}"
        folder.mkdir()
        for name, text in {"adapter_config.json": '{"base_model_name_or_path": "base"}', "adapter_model.bin": "tiny",
                           "COMPLETE": "complete", "prompt_format.txt": prompt_format + "\n"}.items():
            (folder / name).write_text(text)
        return folder

    def sft_file(self, missing=(), **changes):
        """SFT file of a recipe with another schema text; outline and answer hold text that only gold knows."""
        return jsonl(self.root / "sft.jsonl", [dict(
            question_id=f"sft_train:{i}", db_id="tiny", question=s2_row(i)["question"], evidence="hint", answer=GOLD,
            schema=f"CREATE TABLE `t` (`x` INTEGER -- about {i}\n);", think_steps="tables: t\ncolumns: 424242") | changes
            for i in range(N) if i not in missing])

    def part(self, start, end, name=None, **options):
        return p4.sample_part(self.rows, self.cache, self.root, options.pop("checkpoint", self.checkpoint),
                              self.root / "parts" / (name or f"{start}-{end}"), start, end, "commit", **{"device": "cpu", **options})

    def merge(self, files, name="merged.jsonl", **expected):
        return p4.merge_parts(self.rows, self.cache, files, self.root / name, **expected)

    def lines(self, path):
        return [json.loads(line) for line in Path(path).read_text().splitlines()]

    def steal(self, folder):
        """Another machine takes the folder over."""
        owner = folder / "owner.json"
        owner.write_text(json.dumps(dict(json.loads(owner.read_text()), launch="other")))

    def one_run(self):
        """The command of T53: the whole order in one run with the old defaults."""
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(p4, "sample_positions", functools.partial(p4.sample_positions, device="cpu")):
            return p4.sample_signal(self.rows, self.cache, self.root, self.checkpoint, self.root / "one.jsonl", N)


class TestParts(Fixture):
    def test_defaults_give_order_prompts_seeds_and_limit_of_the_stored_run(self):
        report = self.one_run()
        order = list(range(N))
        random.Random(42).shuffle(order)
        sampled = [i for i in order if i not in (LONG, BROKEN)]
        self.assertIn(EDGE, sampled)
        self.assertEqual(self.policy.seeds, [42 + 1000 * i + k for i in sampled for k in range(4)])
        self.assertEqual(set(self.policy.caps), {256})
        self.assertEqual(set(self.policy.sampling), {(True, 1.0, 1.0, 0, 1.0)})
        self.assertEqual(self.tokenizer.prompts, [build_prompt(s2_row(i)["question"], DDL, "hint") for i in order if i != BROKEN])
        self.assertEqual([row["question_id"] for row in self.lines(self.root / "one.jsonl")], [f"grpo_train:{i}" for i in sampled])
        self.assertEqual(report["skipped"], [dict(question_id=f"grpo_train:{i}", reason="gold_error" if i == BROKEN else "prompt_overlength")
                                             for i in order if i in (LONG, BROKEN)])
        # A stored summary is accepted again, so its keys cannot change.
        self.assertEqual(set(report), {"checkpoint", "checkpoint_sha256", "prompt_format", "schema_mode", "seed", "n_requested",
            "s2_sha256", "gold_cache_sha256", "n_scored", "n_kept", "keep_rate", "skipped", "signal_sha256",
            "mean_s_per_generation_first_20"})
        calls = self.loader.call_count
        self.assertEqual(self.one_run(), report)
        self.assertEqual(self.loader.call_count, calls)

    def test_merged_parts_equal_one_run_in_any_order(self):
        one = self.one_run()
        self.assertTrue(0 < one["n_kept"] < one["n_scored"])
        files = [self.part(0, 5), self.part(5, 6), self.part(6, N)]
        for i, parts in enumerate(itertools.permutations(files)):
            merged = self.merge(parts, f"merged{i}.jsonl")
            self.assertEqual((self.root / f"merged{i}.jsonl").read_bytes(), (self.root / "one.jsonl").read_bytes())
            timing = "mean_s_per_generation_first_20"
            self.assertEqual({key: merged[key] for key in one if key != timing}, {key: one[key] for key in one if key != timing})
            self.assertEqual(merged["parts"], [[0, 5], [5, 6], [6, N]])

    def test_merge_refuses_gaps_and_overlaps(self):
        a, b, c = self.part(0, 5), self.part(5, 8), self.part(8, N)
        for files, message in (([a, c], "a gap"), ([b, c], "a gap"), ([a, b], "a gap at the end"), ([a, b, c, b], "an overlap"),
                               ([a, self.part(4, 8), c], "an overlap"), ([], "No finished")):
            with self.assertRaisesRegex(ValueError, message):
                self.merge(files)
        header, *records = self.lines(b)
        for lines in (records[:-1], records + records[-1:], records[::-1], [dict(records[0], question_id="grpo_train:99"), *records[1:]]):
            jsonl(b, [header, *lines])
            with self.assertRaisesRegex(ValueError, "every position once"):
                self.merge([a, b, c])
        self.assertFalse((self.root / "merged.jsonl").exists())

    def test_merge_refuses_other_settings_and_another_torch(self):
        a, b = self.part(0, 5), self.part(5, N)
        header, *records = self.lines(b)
        for key in header["settings"]:
            jsonl(b, [dict(header, settings=dict(header["settings"], **{key: "other"})), *records])
            with self.assertRaisesRegex(ValueError, f"another {key}"):
                self.merge([b, a])
        with patch.object(torch, "__version__", "0.0"):
            other = self.part(5, N, "other-torch")
        with self.assertRaisesRegex(ValueError, "another torch"):
            self.merge([a, other])
        jsonl(b, [header, *records])
        with self.assertRaisesRegex(ValueError, "sampled with another max_new_tokens"):
            self.merge([a, b], max_new_tokens=512)
        self.merge([a, b], max_new_tokens=256)

    def test_a_cut_part_goes_on_and_gives_the_same_records(self):
        whole = self.lines(self.part(0, N, "whole"))
        score, calls = self.cache.score, []

        def cut(*args):
            calls.append(1)
            if len(calls) == 18:  # Inside the fifth scored question.
                raise Cut
            return score(*args)
        self.cache.score = cut
        with self.assertRaises(Cut):
            self.part(0, N, "cut")
        partial = self.root / "parts" / "cut" / "partial-samples.jsonl"
        saved = partial.read_bytes()
        self.assertFalse((partial.parent / p4.PART_FILE).exists())
        with partial.open("ab") as file:
            file.write(b'{"position": ')  # A line torn by the cut.
        self.cache.score, self.policy.seeds = score, []
        resumed = self.part(0, N, "cut")
        self.assertTrue(resumed.read_bytes().startswith(saved))
        self.assertEqual(len(self.policy.seeds), 4 * (N - 2 - 4))  # The four finished questions are not sampled again.
        drop = [{key: value for key, value in line.items() if key != "seconds"} for line in self.lines(resumed)]
        self.assertEqual(drop, [{key: value for key, value in line.items() if key != "seconds"} for line in whole])
        loads = self.loader.call_count
        self.assertEqual(self.part(0, N, "cut"), resumed)  # Finished: nothing is loaded or written.
        self.assertEqual(self.loader.call_count, loads)
        with self.assertRaisesRegex(ValueError, "started with another"):
            self.part(0, N, "cut", max_new_tokens=300)

    def test_a_cut_after_the_last_question_only_publishes(self):
        done = self.part(0, 5)
        done.replace(done.with_name(f"partial-{done.name}"))
        loads = self.loader.call_count
        self.assertEqual(self.part(0, 5), done)
        self.assertEqual(self.loader.call_count, loads)

    def test_bad_ranges_and_checkpoints_write_nothing(self):
        for start, end in ((-1, 3), (3, 3), (5, 4), (0, N + 1)):
            with self.assertRaisesRegex(ValueError, "not inside"):
                self.part(start, end)
        with self.assertRaisesRegex(ValueError, "prompt_format"):
            self.part(0, 3, prompt_format="v2chat")
        (self.checkpoint / "COMPLETE").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.part(0, 3)
        self.assertFalse((self.root / "parts").exists())

    def test_rows_without_an_sft_row_are_skipped_and_counted(self):
        records = self.lines(self.part(0, N, sft_data=self.sft_file(missing=(1, 2))))[1:]
        self.assertEqual({record["question_id"] for record in records if record.get("reason") == "no_sft_row"},
                         {"grpo_train:1", "grpo_train:2"})


    def test_only_questions_with_mixed_samples_are_kept(self):
        report = p4.publish(self.root / "signal.jsonl", {}, [dict(question_id=f"grpo_train:{i}", n_correct=i, seconds=[1.0] * 4)
                                                             for i in range(5)])
        self.assertEqual([row["keep"] for row in self.lines(self.root / "signal.jsonl")], [False, True, True, True, False])
        self.assertEqual(report["n_kept"], 3)

    def test_a_part_names_its_gpu_and_refuses_another(self):
        cut = patch.object(p4, "sample_positions", side_effect=Cut)
        with patch.object(torch.cuda, "get_device_name", return_value="Tesla T4"), cut, self.assertRaises(Cut):
            self.part(0, 3, device="cuda:0")
        self.assertEqual(self.lines(self.root / "parts" / "0-3" / "partial-samples.jsonl")[0]["settings"]["gpu"], "Tesla T4")
        with patch.object(torch.cuda, "get_device_name", return_value="Tesla P100"), cut, \
                self.assertRaisesRegex(ValueError, "started with another"):
            self.part(0, 3, device="cuda:0")

    def test_a_part_taken_over_by_another_session_writes_nothing_more(self):
        score, weights = self.cache.score, p4.checkpoint_weights

        def run(name):
            with self.assertRaises(run_owner.OwnershipLost), run_owner.owned([self.root / "parts" / name]):
                if name == "before":
                    self.steal(self.root / "parts" / name)
                self.part(0, 5, name)
            return self.root / "parts" / name

        def stolen_score(*args):
            self.steal(self.root / "parts" / "during")
            return score(*args)

        def stolen_weights(checkpoint):
            if (self.root / "parts" / "after" / "partial-samples.jsonl").exists():  # Every position is written.
                self.steal(self.root / "parts" / "after")
            return weights(checkpoint)

        self.assertEqual([file.name for file in run("before").iterdir()], ["owner.json"])
        with patch.object(self.cache, "score", stolen_score):
            during = self.lines(run("during") / "partial-samples.jsonl")
        self.assertFalse([line for line in during if "n_correct" in line])
        with patch.object(p4, "checkpoint_weights", stolen_weights):
            after = run("after")
        self.assertEqual(len(self.lines(after / "partial-samples.jsonl")), 6)
        self.assertFalse((after / p4.PART_FILE).exists())

    def test_the_command_refuses_a_wrong_limit_before_it_prepares_anything(self):
        args = ["s4", "signal", "--project", "p", "--source", "s", "--cache-dir", "c"]
        complete = [*args, "--checkpoint", "x", "--signal", "y", "--limit"]
        with patch.object(p4, "prepare", return_value=([], None)) as prepare, patch.object(p4, "sample_signal", return_value={}) as sample:
            for limit in ("-1", "0", "7640"):
                with patch.object(sys, "argv", [*complete, limit]), self.assertRaisesRegex(ValueError, "not inside"):
                    p4.main()
            with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                p4.main()
            prepare.assert_not_called()
            with patch.object(sys, "argv", [*complete, "7639"]):
                p4.main()
            self.assertEqual(sample.call_args.args[-1], 7639)


class TestPromptOfTheRecipe(Fixture):
    def sft_prompts(self, path, prompt_format):
        tokenizer = Tokenizer()
        collator = CompletionOnlyDataCollator(tokenizer, max_length=10 ** 6, prompt_format=prompt_format)
        rows = s4_data.read_jsonl(path)
        for row in rows:
            collator.encode_example(row)
        return {int(row["question_id"].split(":")[1]): prompt
                for row, prompt in zip(s4_data.read_jsonl(path), tokenizer.prompts, strict=True)}

    def grpo(self, out="grpo", prompt_format="v2", sft_data=None, **kwargs):
        os.environ.update(PROMPT_FORMAT=prompt_format, S4_S2_SOURCE=str(self.source), S4_GOLD_CACHE_DIR=str(self.root / "gold_cache"),
                          S4_SFT_DATA=str(sft_data or ""))
        scores = itertools.cycle((1.0, 0.1))
        with patch.object(grpo_reward._S4GoldCache, "score", lambda *args: next(scores)):
            return run_grpo_training(**dict(dict(data_path=str(self.source), db_dir=str(self.root), output_dir=str(self.root / out),
                sft_checkpoint=str(self.root / f"sft-{prompt_format}"), device="cpu", epochs=1, max_steps=100, max_length=2304,
                max_new_tokens=4, num_rollouts=2, seed=42), **kwargs))

    def test_filter_and_grpo_use_the_sft_prompt_byte_for_byte(self):
        sft, chat = self.sft_file(), self.adapter("v2chat")
        order = p4.sampling_order(N)
        for prompt_format, checkpoint in (("v2", self.checkpoint), ("v2chat", chat)):
            expected = self.sft_prompts(sft, prompt_format)
            self.tokenizer.prompts.clear()
            self.part(0, N, prompt_format, checkpoint=checkpoint, prompt_format=prompt_format, sft_data=sft, max_length=3072)
            self.assertEqual(self.tokenizer.prompts, [expected[i] for i in order if i != BROKEN])
            self.tokenizer.prompts.clear()
            self.grpo(prompt_format, prompt_format, sft)
            self.assertEqual(sorted(self.tokenizer.prompts), sorted(expected[i] for i in range(N) if i != BROKEN))
            self.assertFalse([prompt for prompt in self.tokenizer.prompts if "424242" in prompt or "tables:" in prompt])

    def test_without_an_sft_file_grpo_keeps_the_s2_text_and_the_old_contract(self):
        result = self.grpo(max_steps=1)
        self.assertTrue(all(DDL in prompt for prompt in self.tokenizer.prompts))
        state = torch.load(Path(result["checkpoint_path"], "training_state.pt"), weights_only=False)
        self.assertEqual(set(state["extra"]["contract"]), {"reward_version", "candidate_timeout", "gold_timeout", "group_size",
            "rollout_batch", "accumulation", "max_length", "max_new_tokens", "seed", "beta_kl", "clip_eps", "temperature",
            "learning_rate", "prompt_format", "reference_sha256", "rollout_stop", "gold_cache_sha256", "approved_s2_sha256"})

    def test_grpo_resumes_only_with_the_same_sft_file(self):
        sft = self.sft_file()
        first = self.grpo(sft_data=sft, max_steps=1)
        resumed = self.grpo(sft_data=sft, max_steps=2, resume_from_checkpoint=first["checkpoint_path"])
        self.assertEqual(resumed["optimizer_steps"], 2)
        self.sft_file(schema="CREATE TABLE other(x);")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.grpo(sft_data=sft, max_steps=3, resume_from_checkpoint=first["checkpoint_path"])

    def test_sft_rows_are_matched_by_number_and_content(self):
        with self.assertRaisesRegex(ValueError, "1 GRPO rows have no row"):
            self.grpo(sft_data=self.sft_file(missing=(5,)))
        for key in ("db_id", "question", "evidence"):
            with self.assertRaisesRegex(ValueError, "another question"):
                s4_data.with_sft_schema(self.rows, self.sft_file(**{key: "other"}))
        with self.assertRaisesRegex(ValueError, "without schema"):
            s4_data.with_sft_schema(self.rows, self.sft_file(schema=""))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            s4_data.with_sft_schema(self.rows, self.sft_file(question_id="sft_train:1"))
        rows, missing = s4_data.with_sft_schema(self.rows, self.sft_file(missing=(5,)))
        self.assertEqual(missing, {"grpo_train:5"})
        for new, old in zip(rows, self.rows, strict=True):
            self.assertEqual(dict(new, schema=old["schema"]), old)  # Nothing but the schema text comes from the SFT file.


class TestScript(Fixture):
    def recipes(self):
        """Every recipe that run_screen.py accepts once the joint files are pinned."""
        pins = {key: dict(value, sft_data=f"joint{i}.jsonl", sft_sha256=f"sha{i}", expected_rows=6996,
                          **({"max_new_tokens": 512} if "trace" in key else {})) for i, (key, value) in enumerate(rs.JOINT_DATA.items())}
        with patch.dict(rs.JOINT_DATA, pins):
            for size in range(1, len(rs.FINAL_FACTORS) + 1):
                for factors in itertools.combinations(rs.FINAL_FACTORS, size):
                    with contextlib.suppress(SystemExit):
                        yield rs.screen_config("final-jepa", 42, dict(state="frozen", factors=list(factors), sha256="r"))

    def test_every_accepted_recipe_reaches_grpo_with_its_prompt(self):
        root, count = Path("/d"), 0
        for count, config in enumerate(self.recipes(), 1):
            env = rf.grpo_env(config, root, root / "c", root / "g.jsonl", rf.output_cap(config, 256))
            self.assertEqual(env, dict(GROUP_SIZE="4", ROLLOUT_BATCH="4", GRAD_ACCUM="8", MAX_STEPS="100", SAVE_STEPS="10", SEED="42",
                SFT_CHECKPOINT="/d/c", GRPO_DATA="/d/g.jsonl", S4_S2_SOURCE=f"/d/{rf.S2_FILE}", S4_GOLD_CACHE_DIR=f"/d/{rf.GOLD_CACHE}",
                S4_SFT_DATA=f"/d/{config['sft_data']}", S4_DRIVE_CHECKPOINT_DIR="",
                PROMPT_FORMAT="v2chat" if "chat" in config["factors"] else "v2",
                MAX_LENGTH="3072" if {"schema", "len3072"} & set(config["factors"]) else "2048", MAX_NEW_TOKENS="256"))
            if "trace" in config["factors"]:
                with self.assertRaisesRegex(SystemExit, "--max-new-tokens"):
                    rf.output_cap(config, None)
                self.assertEqual(rf.output_cap(config, 512), 512)
            else:
                self.assertEqual(rf.output_cap(config, None), 256)
        self.assertGreater(count, 20)

    def test_a_locked_recipe_stops_every_command_before_drive(self):
        recipe = self.root / "recipe.json"
        recipe.write_text('{"state": "locked", "factors": []}')
        for args in (["--start", "0", "--end", "5"], ["--merge"], ["--train"]):
            with patch.object(rs, "RECIPE", recipe), patch.object(rf, "ensure_drive", None), \
                    patch.object(sys, "argv", ["run_final_grpo.py", *args]), self.assertRaisesRegex(SystemExit, "locked, not frozen"):
                rf.main()

    def trained_recipe(self):
        sft = self.sft_file()
        digest = hashlib.sha256(sft.read_bytes()).hexdigest()
        config = dict(rs.screen_config("final-jepa", 42, rs.CPU_RECIPE), sft_data=sft.name, prompt_format="v2",
                      sft_sha256=digest, sprime_file=sft.name, sprime_sha256=digest)
        trained = self.root / "runs" / "m3-final-jepa-seed42" / "screen.json"
        trained.parent.mkdir(parents=True)
        trained.write_text(json.dumps(dict(config=config)))
        return sft, config, trained

    def launch(self, config, *args, gpu="Tesla T4", cuda=True, torch_version=None, dirty=False, root=None):
        """main() on a stub T4; returns its child processes, each with the owner.json files that existed at its start."""
        children = []

        def run(command, **options):
            children.append((command, options, [file.parent for file in self.root.rglob("owner.json")]))
        with patch.multiple(rf, screen_config=lambda name: config, finished_checkpoint=lambda *args: self.checkpoint,
                            code_provenance=lambda: dict(commit="c", dirty=dirty, code_hash="h")), \
                patch.object(torch, "__version__", torch_version or config["torch"]), \
                patch.object(torch.cuda, "is_available", return_value=cuda), \
                patch.object(torch.cuda, "get_device_name", return_value=gpu), \
                patch.object(rf.subprocess, "run", run), contextlib.redirect_stderr(io.StringIO()), \
                patch.object(sys, "argv", ["run_final_grpo.py", *args, "--drive-root", str(root or self.root)]):
            self.children = children
            rf.main()
        return children

    def test_a_part_owns_its_folder_before_the_install_and_the_sampling(self):
        sft, config, _ = self.trained_recipe()
        folder = self.root / "runs" / rf.FILTER_RUN / "parts" / "07000-07639"
        install, sample = self.launch(config, "--start", "7000", "--end", "7639")
        self.assertIn("install_dependencies", install[0][2])
        self.assertEqual(sample[0][3:-1], [str(self.root), str(self.checkpoint), str(folder), "7000", "7639", "c"])
        self.assertEqual(json.loads(sample[0][-1]), dict(prompt_format="v2", sft_data=str(sft), max_length=config["max_length"],
                                                         max_new_tokens=256))
        for _, options, owners in (install, sample):
            self.assertEqual(owners, [folder])
            self.assertEqual(json.loads(options["env"]["RUN_OWNER"])["folders"], [str(folder)])

    def test_every_refusal_comes_before_any_write_and_any_install(self):
        sft, config, trained = self.trained_recipe()
        part = ("--start", "0", "--end", "5")

        def refused(message, *args, error=SystemExit, **options):
            before = {file: file.read_bytes() for file in self.root.rglob("*") if file.is_file()}, set(self.root.rglob("*"))
            with self.subTest(args=args, **options):
                with self.assertRaisesRegex(error, message):
                    self.launch(config, *args, **options)
                self.assertEqual(self.children, [])
                self.assertEqual(({file: file.read_bytes() for file in self.root.rglob("*") if file.is_file()},
                                  set(self.root.rglob("*"))), before)
        for start, end in ((-1, 3), (3, 3), (5, 4), (0, 7640)):
            refused("not inside the 7639", f"--start={start}", "--end", str(end), error=ValueError)
        for cap in (-1, 0, config["max_length"]):
            for action in (part, ("--merge",), ("--train",)):
                refused("output cap", *action, f"--max-new-tokens={cap}")
        for args in (("--start", "0"), ("--merge", "--end", "5"), ("--train", "--end", "5"), ()):
            refused("^2$", *args)  # Exit code of argparse.
        for action in (part, ("--merge",), ("--train",)):
            refused("Drive folder not found", *action, root=self.root / "missing")
            refused("dirty working tree", *action, dirty=True)
        for action in (part, ("--train",)):
            refused("run on a Tesla T4", *action, gpu="Tesla P100")
            refused("Wrong runtime", *action, torch_version="0.0")
            refused("Wrong runtime", *action, cuda=False)
        for key in ("sft_sha256", "prompt_format", "max_length", "max_steps", "seed", "lambda_jepa", "factors", "recipe_sha256"):
            trained.write_text(json.dumps(dict(config=dict(config, **{key: "other"}))))
            for action in (part, ("--merge",), ("--train",)):
                refused(f"trained with another {key}", *action)
        sft.write_bytes(sft.read_bytes() + b" ")
        refused("differs from the frozen sha256", *part)

    def test_a_sampler_without_a_finished_training_is_refused(self):
        _, config, _ = self.trained_recipe()
        with patch.object(rf, "finished_checkpoint", return_value=None), self.assertRaisesRegex(SystemExit, "is not finished"):
            rf.sft_checkpoint(config, self.root)

    def test_part_merge_and_training_on_one_drive_folder(self):
        sft, config, trained = self.trained_recipe()
        drive = patch.multiple(rf, S2_FILE=self.source.name, GOLD_CACHE="gold_cache", LOCAL_DB_DIR=str(self.root),
                               prepare=lambda *args: (self.rows, self.cache), finished_checkpoint=lambda *args: self.checkpoint,
                               sample_part=functools.partial(p4.sample_part, device="cpu"))
        with drive:
            checkpoint = rf.sft_checkpoint(config, self.root)
            settings = dict(prompt_format="v2", sft_data=str(sft), max_length=config["max_length"], max_new_tokens=256)
            for start, end in ((6, N), (0, 6)):
                rf.sample(str(self.root), str(checkpoint), str(self.root / "runs" / rf.FILTER_RUN / "parts" / f"{start}-{end}"),
                          str(start), str(end), "c", json.dumps(settings))
            data = rf.merge(config, self.root, checkpoint, 256)
            kept = {row["question_id"] for row in self.lines(data.with_name("signal.jsonl")) if row["keep"]}
            self.assertEqual(self.lines(data), [row for row in self.rows if row["question_id"] in kept])
            for other, cap in ((dict(config, sft_sha256="other"), 256), (config, 512)):
                with self.assertRaisesRegex(ValueError, "sampled with another"):
                    rf.merge(other, self.root, checkpoint, cap)
            weights = checkpoint / "adapter_model.bin"
            weights.write_text("retrained")
            with self.assertRaisesRegex(ValueError, "sampled with another checkpoint_sha256"):
                rf.merge(config, self.root, checkpoint, 256)
            weights.write_text("tiny")
            run_dir, commands = self.root / "runs" / rf.GRPO_RUN, []
            with patch.object(rf.subprocess, "run", side_effect=lambda command, **options: commands.append(command)), \
                    patch.object(rf, "finished_checkpoint", return_value=None), \
                    patch.object(rf, "prepare", lambda *args: self.steal(run_dir)), self.assertRaises(run_owner.OwnershipLost):
                rf.train(config, self.root, checkpoint, 256, dict(commit="c", code_hash="h"))
            self.assertEqual(commands, [])
            (run_dir / "owner.json").unlink()
            with patch.object(rf.subprocess, "run"), patch.object(rf, "finished_checkpoint", return_value=None), \
                    self.assertRaisesRegex(SystemExit, "GRPO ended before step"):
                rf.train(config, self.root, checkpoint, 256, dict(commit="c", code_hash="h"))
            with patch.object(rf.subprocess, "run", side_effect=lambda command, **options: commands.append(command)), \
                    patch.object(rf, "finished_checkpoint", side_effect=[None, self.checkpoint]):
                rf.train(config, self.root, checkpoint, 256, dict(commit="c", code_hash="h"))
            self.assertIn(f"S4_SFT_DATA={sft.as_posix()}", commands[0])
            self.assertEqual(commands[0][commands[0].index("--run-id") + 1], "m4-final-grpo-seed42")
            trained.write_text(json.dumps(dict(config=dict(config, prompt_format="v2chat"))))
            with self.assertRaisesRegex(SystemExit, "another prompt_format"):
                rf.sft_checkpoint(config, self.root)


if __name__ == "__main__":
    unittest.main()
