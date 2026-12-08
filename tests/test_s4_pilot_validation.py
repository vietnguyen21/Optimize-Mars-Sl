"""CPU-only checks for stopping, data filtering and durable checkpoint copies."""
import io
import json
import os
from pathlib import Path
import tempfile
import sqlite3
import unittest
import zipfile
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import (PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel,
                          LogitsProcessor, LogitsProcessorList)
from src.training.train_grpo_generator import answer_stopping_criteria

from src.training import s4_pipeline as H


class TestActualAnswerStopping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = Tokenizer(models.BPE(unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw.decoder = decoders.ByteLevel()
        raw.train_from_iterator(
            ["abcdef Q <think>x</think><answer>SELECT 1</answer> EXTRA "] * 4,
            trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                special_tokens=["[UNK]", "[PAD]", "[EOS]"]),
        )
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                               pad_token="[PAD]", eos_token="[EOS]")
        cls.model = GPT2LMHeadModel(GPT2Config(
            vocab_size=len(cls.tokenizer), n_positions=256, n_ctx=256,
            n_embd=8, n_layer=1, n_head=1, bos_token_id=None,
            eos_token_id=cls.tokenizer.eos_token_id, pad_token_id=cls.tokenizer.pad_token_id))
        cls.model.eval()

    def generate_forced(self, tokens, cap, prompt_text="Q"):
        prompt = self.tokenizer(prompt_text, return_tensors="pt")["input_ids"]
        prompt_len = prompt.shape[1]

        class Force(LogitsProcessor):
            def __call__(self, input_ids, scores):
                i = input_ids.shape[1] - prompt_len
                scores[:] = -float("inf")
                scores[:, tokens[min(i, len(tokens) - 1)]] = 0
                return scores

        with torch.no_grad():
            output = self.model.generate(
                input_ids=prompt, attention_mask=torch.ones_like(prompt),
                max_new_tokens=cap, do_sample=False,
                stop_strings=None, stopping_criteria=answer_stopping_criteria(self.tokenizer, prompt_len),
                logits_processor=LogitsProcessorList([Force()]))
        return output[0, prompt_len:]

    def test_training_sampler_returns_only_tokens_through_each_stop(self):
        from types import SimpleNamespace
        from src.training.train_grpo_generator import sample_rollouts_and_logprobs

        class Tokenizer:
            eos_token_id = pad_token_id = 2

            def decode(self, ids, **kwargs):
                return "</answer>" if 7 in ids else ""

        class Policy(torch.nn.Module):
            def set_adapter(self, name):
                self.adapter = name

            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 16), device=input_ids.device))

            def generate(self, *, input_ids, num_return_sequences, stopping_criteria, **kwargs):
                self.num_rows = num_return_sequences
                output = input_ids.expand(num_return_sequences, -1)
                for step in ([7, 8, 8, 2], [2, 2, 8, 2], [2, 2, 8, 2]):
                    output = torch.cat((output, output.new_tensor(step)[:, None]), dim=1)
                    stopping_criteria(output, None)
                return output

        model = Policy()
        with torch.no_grad():
            rows = sample_rollouts_and_logprobs(model, Tokenizer(), torch.tensor([[7, 1]]), 4, 3, 1.0)
        self.assertEqual(model.num_rows, 4)
        expected = [[7], [8, 2], [8, 8, 8], [2]]
        self.assertEqual([tokens[0, 2:].tolist() for tokens, _, _ in rows], expected)
        self.assertEqual([(old.numel(), ref.numel()) for _, old, ref in rows],
                         [(len(row), len(row)) for row in expected])

    def test_closing_answer_stops_before_extra_text(self):
        text = "<think>x</think><answer>SELECT 1</answer> EXTRA"
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        output = self.generate_forced(tokens, len(tokens))
        decoded = self.tokenizer.decode(output, skip_special_tokens=True)
        self.assertIn("<answer>SELECT 1</answer>", decoded)
        self.assertNotIn("EXTRA", decoded)
        self.assertLess(len(output), len(tokens))

    def test_four_rollouts_record_answer_eos_and_cap_with_shared_pad_eos(self):
        from src.training.train_grpo_generator import batched_completion_token_logprobs, completion_token_logprobs

        prompt = self.tokenizer("Q </answer> Q", return_tensors="pt")["input_ids"]
        prompt_length = prompt.shape[1]
        closing = self.tokenizer.encode("<answer>SELECT 1</answer>", add_special_tokens=False)
        eos = self.tokenizer.eos_token_id
        filler = self.tokenizer.encode(" Q", add_special_tokens=False)[-1]
        cap = len(closing) + 2
        targets = [closing, [filler, eos], [filler] * cap, [eos]]

        class ForceFour(LogitsProcessor):
            def __call__(self, input_ids, scores):
                index = input_ids.shape[1] - prompt_length
                self.assert_batch = input_ids.shape[0]
                scores[:] = -float("inf")
                for row, target in enumerate(targets):
                    scores[row, target[index] if index < len(target) else filler] = 0
                return scores

        tracker = answer_stopping_criteria(self.tokenizer, prompt_length)
        force = ForceFour()
        with torch.no_grad():
            output = self.model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                max_new_tokens=cap, do_sample=True, num_return_sequences=4,
                pad_token_id=eos, eos_token_id=eos, stopping_criteria=tracker,
                logits_processor=LogitsProcessorList([force]))
            self.assertEqual(force.assert_batch, 4)
            self.assertEqual(tracker[0].end_positions,
                             [prompt_length + len(closing), prompt_length + 2, None, prompt_length + 1])
            ends = [end if end is not None else output.shape[1] for end in tracker[0].end_positions]
            batch_scores = batched_completion_token_logprobs(self.model, output, prompt_length, ends, 0.8)
            for i, (end, scores) in enumerate(zip(ends, batch_scores)):
                self.assertEqual(output[i, prompt_length:end].tolist(), targets[i])
                self.assertEqual(scores.numel(), len(targets[i]))
                torch.testing.assert_close(scores, completion_token_logprobs(
                    self.model, output[i:i + 1, :end], prompt_length, 0.8), atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.all(output[0, ends[0]:] == eos))
            self.assertEqual(output[1, ends[1] - 1], eos)

    def test_missing_closer_still_obeys_token_cap(self):
        tokens = self.tokenizer.encode("<answer>SELECT 1 EXTRA EXTRA EXTRA", add_special_tokens=False)
        output = self.generate_forced(tokens, 4)
        self.assertEqual(len(output), 4)

    def test_eos_still_stops_without_closing_tag(self):
        tokens = self.tokenizer.encode("<answer>SELECT", add_special_tokens=False)
        tokens += [self.tokenizer.eos_token_id]
        output = self.generate_forced(tokens, len(tokens) + 5)
        self.assertEqual(len(output), len(tokens))
        self.assertEqual(int(output[-1]), self.tokenizer.eos_token_id)

    def test_closing_tag_in_prompt_does_not_stop_completion(self):
        tokens = self.tokenizer.encode("SELECT 1 EXTRA EXTRA EXTRA", add_special_tokens=False)
        output = self.generate_forced(tokens, 4, prompt_text="Q </answer> Q")
        self.assertEqual(len(output), 4)

    def test_stopping_is_per_sequence(self):
        batch = self.tokenizer(["Q</answer>", "Q<answer>SELECT 1"], padding=True, return_tensors="pt")
        criterion = answer_stopping_criteria(self.tokenizer, 1)
        self.assertEqual(criterion(batch["input_ids"], None).tolist(), [True, False])


class TestPrivateDataAndCopies(unittest.TestCase):
    def test_partial_local_db_cache_is_completed_from_nested_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_dir = root / "project/data/bird"
            archive_dir.mkdir(parents=True)
            inner = io.BytesIO()
            with zipfile.ZipFile(inner, "w") as z:
                for db in ("a", "b"):
                    path = root / f"{db}.sqlite"
                    with sqlite3.connect(path) as conn:
                        conn.execute("CREATE TABLE t(x)")
                    z.writestr(f"train_databases/{db}/{db}.sqlite", path.read_bytes())
            archive = archive_dir / "train.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("train/train_databases.zip", inner.getvalue())
            original = archive.read_bytes()
            flat = root / "flat"
            H.ensure_dbs(root / "project", {"a"}, flat=flat, bird=root / "bird")
            H.ensure_dbs(root / "project", {"a", "b"}, flat=flat, bird=root / "bird")
            self.assertTrue((flat / "a.sqlite").is_file())
            self.assertTrue((flat / "b.sqlite").is_file())
            self.assertEqual(archive.read_bytes(), original)

    def test_filter_preserves_sql_and_original_row_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "grpo_train.jsonl"
            rows = [dict(db_id="db", question="a\u2028b", SQL="SELECT 1"),
                    dict(db_id="db", question="bad", SQL="SELECT missing FROM t"),
                    dict(db_id="db", question="c", SQL="SELECT 2")]
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            original = source.read_bytes()
            kept, summary = H.validate_filter(source, [dict(question_id="grpo_train:1", db_id="db", reason="error")])
            self.assertEqual(summary["n_kept"], 2)
            self.assertEqual([r["question_id"] for r in kept], ["grpo_train:0", "grpo_train:2"])
            self.assertEqual([r["SQL"] for r in kept], ["SELECT 1", "SELECT 2"])
            self.assertEqual(source.read_bytes(), original)

    def test_wrong_filter_db_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "grpo_train.jsonl"
            source.write_text(json.dumps(dict(db_id="a", question="Q", SQL="SELECT 1")) + "\n")
            with self.assertRaisesRegex(ValueError, "DB không khớp"):
                H.validate_filter(source, [dict(question_id="grpo_train:0", db_id="b", reason="error")])

    def test_partial_last_metric_does_not_drop_previous_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "metrics.jsonl"
            source.write_bytes(b'{"event":"optimizer_update","step":1,"optimizer_updated":true}\n{"event":')
            rows, complete = H.read_metrics(source)
            self.assertEqual([r["step"] for r in rows], [1])
            self.assertTrue(complete.endswith(b"\n"))
            source.write_bytes(b'{"event":"finished","optimizer_steps":1}')
            rows, _ = H.read_metrics(source)
            self.assertEqual(rows[0]["event"], "finished")

    def test_incomplete_copy_never_publishes_complete_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "source", Path(tmp) / "destination"
            src.mkdir()
            (src / "weights.bin").write_bytes(b"weights")
            (src / "COMPLETE").write_text("ok")
            with patch.object(H.shutil, "copyfile", side_effect=OSError("copy interrupted")):
                with self.assertRaises(OSError):
                    H.copy_checkpoint(src, dst)
            self.assertFalse((dst / "COMPLETE").exists())
            self.assertTrue(H.copy_checkpoint(src, dst))
            self.assertEqual((dst / "weights.bin").read_bytes(), b"weights")
            self.assertTrue((dst / "COMPLETE").is_file())


class TestTrainerUsesStopping(unittest.TestCase):
    def test_real_training_path_passes_tokenizer_and_closing_tag(self):
        from tests.test_generation_training import TinyPolicy, ByteTokenizer
        from tests.test_s4_feedback import TestS4Feedback
        original = TinyPolicy.generate
        calls = []

        def generate(model, *args, **kwargs):
            self.assertIsNone(kwargs.get("stop_strings"))
            self.assertTrue(kwargs.get("stopping_criteria"))
            calls.append(kwargs.get("num_return_sequences"))
            return original(model, *args, **kwargs)

        with patch.object(TinyPolicy, "generate", generate):
            result, rows = TestS4Feedback().train_and_logs()
        self.assertTrue(calls)
        self.assertTrue(all(count == 2 for count in calls))
        self.assertGreater(result["optimizer_steps"], 0)
        config = next(r["config"] for r in rows if r.get("event") == "config")
        self.assertEqual(config.get("rollout_stop"), "</answer>")
        self.assertEqual(config.get("rollout_batch"), 2)


import time


class TestResumeSelection(unittest.TestCase):
    def fixture(self, root, step):
        from src.training.train_grpo_generator import seal_grpo_checkpoint
        p = root / "attempts" / f"test-{step}" / "train/grpo_3b" / f"checkpoint-{step}"
        p.mkdir(parents=True)
        files = {"COMPLETE": b"complete\n", "training_state.pt": b"fixture, not loaded",
                 "adapter_config.json": b"{}", "tokenizer_config.json": b"{}",
                 "adapter_model.safetensors": b"fixture weights", "reference/adapter_config.json": b"{}",
                 "reference/adapter_model.safetensors": b"fixture reference"}
        for name, data in files.items():
            dest = p / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        seal_grpo_checkpoint(p, step, "dataset-test", {"rollout_stop": "</answer>"})
        return p

    def test_latest_verified_checkpoint_is_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, 1)
            p = self.fixture(root, 2)
            chosen, _ = H.select_resume_checkpoint(root, {"data_sha256": "dataset-test"})
            self.assertEqual(chosen["step"], 2)
            self.assertEqual(Path(chosen["path"]), p)

    def test_corrupt_latest_falls_back_without_deleting_any_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            earlier = self.fixture(root, 1)
            broken = self.fixture(root, 2)
            (broken / "training_state.pt").write_bytes(b"corrupted")
            chosen, rejected = H.select_resume_checkpoint(root, {"data_sha256": "dataset-test"})
            self.assertEqual(Path(chosen["path"]), earlier)
            self.assertTrue(rejected)
            self.assertTrue(broken.is_dir())

    def test_other_dataset_and_unsealed_checkpoints_are_not_resumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = self.fixture(root, 2)
            chosen, _ = H.select_resume_checkpoint(root, {"data_sha256": "other"})
            self.assertIsNone(chosen)
            (p.parent / "_durable" / (p.name + ".json")).unlink()
            chosen, _ = H.select_resume_checkpoint(root, {"data_sha256": "dataset-test"})
            self.assertIsNone(chosen)

    def test_new_cpu_cache_is_still_a_valid_native_checkpoint_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = self.fixture(root, 1)
            destination = root / "cache/checkpoint-1"
            H.copy_checkpoint(p, destination)
            self.assertEqual({x.relative_to(p).as_posix() for x in p.rglob("*") if x.is_file()},
                             {x.relative_to(destination).as_posix() for x in destination.rglob("*") if x.is_file()})


class TestEveryStepSaveAndNativeResume(unittest.TestCase):
    def test_each_optimizer_step_is_saved_and_resume_matches_uninterrupted_weights(self):
        import itertools
        from safetensors.torch import load_file
        from tests.test_generation_training import TestNativeLlamaPeftTraining
        from src.training import train_grpo_generator as trainer
        from src.training.train_sft_generator import run_sft_training
        with tempfile.TemporaryDirectory() as tmp, torch.device("cpu"), \
             patch("peft.peft_model.infer_device", side_effect=AssertionError("implicit adapter device")), \
             patch("peft.utils.save_and_load.infer_device", side_effect=AssertionError("implicit restore device")):
            root = Path(tmp)
            base = TestNativeLlamaPeftTraining()._local_base(root)
            sft_data = root / "sft.json"
            sft_data.write_text(json.dumps([dict(question="Q", schema="CREATE TABLE t(x)", answer="SELECT x FROM t;")]))
            with patch.dict(os.environ, PROMPT_FORMAT="v1", CHECKPOINT_SYNC_ENABLED="0"):
                sft = run_sft_training(data_path=str(sft_data), output_dir=str(root / "sft"),
                    model_name_or_path=str(base), device="cpu", epochs=1, max_steps=1,
                    max_length=256, lora_rank=2, lambda_jepa=0.)
                from src.training import grpo_reward, s4_data
                data = root / "grpo.jsonl"
                records = [dict(question_id=f"grpo_train:{i}", db_id="tiny", question=f"Q {i}",
                                schema="CREATE TABLE t(x);", SQL="SELECT x FROM t;") for i in range(3)]
                data.write_text("".join(json.dumps(record) + "\n" for record in records))
                source_digest = H.sha256(data)
                checks = patch.multiple(s4_data, S2_APPROVED_ROWS=3, S2_SHA256_PREFIX=source_digest[:16])
                checks.start()
                self.addCleanup(checks.stop)
                with sqlite3.connect(root / "tiny.sqlite") as conn:
                    conn.execute("CREATE TABLE t(x)")
                gold_cache = root / "gold_cache"
                grpo_reward.build_s4_gold_cache(data, root, gold_cache)
                common = dict(data_path=str(data), db_dir=str(root), sft_checkpoint=sft["checkpoint_path"],
                    s2_source=str(data), gold_cache_dir=str(gold_cache),
                    model_name_or_path=str(base), device="cpu", epochs=3, max_length=256,
                    max_new_tokens=3, lora_rank=2, num_rollouts=2, gradient_accumulation_steps=2,
                    save_steps=1, seed=42, learning_rate=.001)

                def run(name, target, resume=None, rollout_batch=2):
                    scores = itertools.cycle([1., .1])
                    def reward(*a, **kwargs):
                        self.assertIn("cache", kwargs)
                        value = next(scores)
                        return dict(r_format=0., r_exec=value, r_atomic=0., total_reward=value)
                    drive = root / (name + "-drive")
                    with patch.dict(os.environ, S4_DRIVE_CHECKPOINT_DIR=str(drive), S4_BASE_COMMIT="test"), \
                         patch.object(trainer, "compute_dense_rewards", side_effect=reward):
                        result = trainer.run_grpo_training(output_dir=str(root / name), max_steps=target,
                            resume_from_checkpoint=resume, rollout_batch=rollout_batch, **common)
                    return result, drive

                full, full_drive = run("full", 4)
                split, split_drive = run("split", 2)
                for step in range(1, 5):
                    receipt = H.validate_durable_checkpoint(full_drive / f"checkpoint-{step}")
                    self.assertEqual(receipt["contract"]["gold_cache_sha256"], H.sha256(gold_cache / "manifest.json"))
                    self.assertEqual(receipt["contract"]["approved_s2_sha256"], source_digest)
                cache = root / "recovered/checkpoint-2"
                H.copy_checkpoint(split["checkpoint_path"], cache)
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    run("different-batch", 4, str(cache), rollout_batch=1)
                resumed, resume_drive = run("resumed", 4, str(cache))
                self.assertEqual(resumed["optimizer_steps"], 4)
                self.assertFalse((resume_drive / "checkpoint-1").exists())
                self.assertTrue((resume_drive / "checkpoint-3/COMPLETE").is_file())
                self.assertTrue((resume_drive / "checkpoint-4/COMPLETE").is_file())
                expected = load_file(str(Path(full["checkpoint_path"]) / "adapter_model.safetensors"))
                actual = load_file(str(Path(resumed["checkpoint_path"]) / "adapter_model.safetensors"))
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                rows = H.read_jsonl(root / "resumed/metrics.jsonl")
                self.assertEqual([r["step"] for r in rows if r.get("event") == "resume"], [2])
                self.assertEqual([r["step"] for r in rows if r.get("event") == "checkpoint_saved"], [3, 4])

    def test_drive_seal_failure_stops_before_more_training(self):
        from src.training import train_grpo_generator as trainer
        from tests.test_s4_feedback import TestS4Feedback
        with tempfile.TemporaryDirectory() as tmp:
            from src.training.checkpoint_sync import verify
            def fail_after_local(checkpoint, step, fingerprint, contract, drive_root):
                self.assertFalse(Path(checkpoint).is_relative_to(tmp))
                self.assertEqual(verify(checkpoint)["step"], step)
                raise OSError("Drive unavailable")
            with patch.dict(os.environ, S4_DRIVE_CHECKPOINT_DIR=tmp), \
                 patch.object(trainer, "seal_grpo_checkpoint", side_effect=fail_after_local) as seal:
                with self.assertRaisesRegex(OSError, "Drive unavailable"):
                    TestS4Feedback().train_and_logs()
            self.assertEqual(seal.call_count, 1)
            self.assertFalse(Path(tmp, "checkpoint-1/COMPLETE").exists())
            self.assertFalse(Path(tmp, "checkpoint-2").exists())
            self.assertFalse(Path(tmp, "_durable/checkpoint-1.json").exists())


class TestConservativeCleanup(unittest.TestCase):
    def fixture(self, root):
        paths = {
            "data/grpo_train.jsonl": b"shared data",
            "members/m3/work/other.py": b"other member",
            "members/m4/work/src/training/train_grpo_generator.py": b"current source",
            "members/m4/work/src/grpo_data.py": b"legacy source",
            "members/m4/work/S4_Drive_InputCheck_RewardTests (4).ipynb": b"old notebook",
            "members/m4/work/S4_GRPO_Pilot_AnswerStop.ipynb": b"current notebook",
            "members/m4/work/S4_GRPO_Pilot_AnswerStop (old).ipynb": json.dumps({"metadata": {"s4_revision": "S4-pilot-answer-stop-v3"}}).encode(),
            "members/m4/work/data/grpo_train_gold_filtered_abc.jsonl": b"private input",
            "members/m4/reports/check.json": b"same report",
            "members/m4/reports/check (1).json": b"same report",
            "members/m4/reports/check (2).json": b"different report",
            "members/m4/reports/check (3).json": b"same report",
            "members/m4/handin/accepted/CHECKS.json": json.dumps({"cpu_log_source": str(root / "members/m4/reports/check (3).json")}).encode(),
            "members/m4/handin/accepted/source.py": b"accepted",
            "runs/m4-grpo-pilot-seed42/train/grpo_3b/metrics (1).jsonl": b"unique metric, not duplicate",
            "runs/m4-grpo-pilot-seed42/attempts/a/train/grpo_3b/checkpoint-1/COMPLETE": b"model marker",
            "runs/m4-grpo-pilot-seed42/attempts/a/train/grpo_3b/checkpoint-1/weights.bin": b"model weights",
        }
        for name, data in paths.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            os.utime(p, (time.time() - 3600, time.time() - 3600))
        return paths

    def test_only_owned_obsolete_files_removed_after_exact_backup(self):
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self.fixture(root)
            original_folders = {p for p in root.rglob("*") if p.is_dir()}
            preview = H.cleanup_m4(root, ["src/training/train_grpo_generator.py"])
            self.assertEqual(preview["deleted"], 0)
            self.assertTrue(all((root / entry["path"]).exists() for entry in preview["candidates"]))
            result = H.cleanup_m4(root, ["src/training/train_grpo_generator.py"], execute=True)
            self.assertEqual(result["deleted"], 4)
            self.assertEqual((root / "members/m4/reports/check (1).json").read_bytes(), b"same report")
            for protected in ("data/grpo_train.jsonl", "members/m3/work/other.py",
                "members/m4/work/src/training/train_grpo_generator.py", "members/m4/work/S4_GRPO_Pilot_AnswerStop.ipynb",
                "members/m4/work/data/grpo_train_gold_filtered_abc.jsonl", "members/m4/reports/check.json",
                "members/m4/reports/check (2).json", "members/m4/handin/accepted/source.py",
                "members/m4/reports/check (3).json",
                "runs/m4-grpo-pilot-seed42/attempts/a/train/grpo_3b/checkpoint-1/weights.bin"):
                self.assertEqual((root / protected).read_bytes(), paths[protected])
            self.assertTrue(all(p.is_dir() for p in original_folders))
            with zipfile.ZipFile(result["archive"]) as z:
                for name in result["deleted_files"]:
                    self.assertEqual(z.read(name), paths[name])

    def test_bad_archive_verification_never_deletes_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self.fixture(root)
            with patch.object(zipfile.ZipFile, "testzip", return_value="bad"):
                with self.assertRaises(OSError):
                    H.cleanup_m4(root, ["src/training/train_grpo_generator.py"], execute=True)
            for name, data in paths.items():
                self.assertEqual((root / name).read_bytes(), data)


class TestDriveCheckpointPublication(unittest.TestCase):
    def test_drive_directory_listing_can_omit_recent_files(self):
        from src.training.checkpoint_sync import CheckpointSync, verify
        from tests.test_s4_feedback import TestS4Feedback
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp) / "drive"
            rglob, prepare = Path.rglob, CheckpointSync.prepare_manifest
            prepared = []

            def stale_listing(path, *args, **kwargs):
                for entry in rglob(path, *args, **kwargs):
                    if entry.is_relative_to(drive) and entry.name in ("COMPLETE", "training_state.pt"):
                        continue
                    yield entry

            def trace_manifest(manager, path, step, extra):
                prepared.append(Path(path))
                return prepare(manager, path, step, extra)

            with patch.object(Path, "rglob", stale_listing), \
                 patch.object(CheckpointSync, "prepare_manifest", trace_manifest), \
                 patch.dict(os.environ, S4_DRIVE_CHECKPOINT_DIR=str(drive)):
                result, logs = TestS4Feedback().train_and_logs()
                self.assertEqual(result["optimizer_steps"], 2)
                self.assertEqual(len(prepared), 2)
                self.assertTrue(all(not p.is_relative_to(drive) for p in prepared))
                self.assertEqual([r["step"] for r in logs if r.get("event") == "checkpoint_saved"
                                  and r.get("drive_verified")], [1, 2])
                src = Path(result["checkpoint_path"])
                self.assertEqual(src, drive / "checkpoint-2")
                H.validate_durable_checkpoint(src, require_adapter=False)
                cache = Path(tmp) / "cache" / src.name
                self.assertTrue(H.copy_checkpoint(src, cache))
                self.assertEqual(verify(cache)["step"], 2)

    def test_copy_failure_leaves_no_drive_marker_or_receipt(self):
        import shutil
        from tests.test_s4_feedback import TestS4Feedback
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp) / "drive"
            copy = shutil.copyfileobj
            calls = []

            def truncate_state(src, dst, length=0):
                path = Path(dst.name)
                if path.is_relative_to(drive) and path.name == "training_state.pt":
                    calls.append(path)
                    dst.write(b"truncated")
                else:
                    copy(src, dst, length)

            with patch.dict(os.environ, S4_DRIVE_CHECKPOINT_DIR=str(drive)), \
                 patch.object(shutil, "copyfileobj", side_effect=truncate_state), patch("time.sleep"):
                with self.assertRaisesRegex(OSError, "Cannot verify checkpoint bytes.*training_state.pt"):
                    TestS4Feedback().train_and_logs()
            self.assertEqual(len(calls), 1)
            self.assertFalse((drive / "checkpoint-1/COMPLETE").exists())
            self.assertFalse((drive / "_durable/checkpoint-1.json").exists())
            self.assertFalse((drive / "checkpoint-2").exists())

    def test_reader_retries_temporarily_invisible_drive_file(self):
        from src.training import checkpoint_sync as core, train_grpo_generator as trainer
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "training_state.pt"
            file.write_bytes(b"fixture")
            digest = H.sha256(file)
            with patch.object(core, "digest", side_effect=[FileNotFoundError(file), digest]) as opens, \
                 patch("time.sleep") as wait:
                trainer._expect_checkpoint_hash(file, digest)
            self.assertEqual(opens.call_count, 2)
            wait.assert_called_once()

    def test_preflight_uses_the_packaged_training_writer_and_native_restore(self):
        from src.training import train_grpo_generator as trainer
        with tempfile.TemporaryDirectory() as tmp:
            local, drive = Path(tmp) / "local", Path(tmp) / "mount"
            local.mkdir()
            drive.mkdir()
            H.probe_drive_checkpoint(Path(trainer.__file__).resolve().parents[2], local, drive)
            self.assertEqual(list(drive.iterdir()), [])
            self.assertEqual(list(local.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
