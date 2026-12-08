import itertools
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import torch
from src.training import grpo_reward as reward
from src.training import train_grpo_generator as trainer
from tests.test_generation_training import ByteTokenizer, TinyPolicy


class TestS4Feedback(unittest.TestCase):
    def test_scalar_loss_averages_samples(self):
        one = trainer.compute_grpo_loss([-.5], [-.5], [1.], beta_kl=0)
        four = trainer.compute_grpo_loss([-.5] * 4, [-.5] * 4, [1.] * 4, beta_kl=0)
        self.assertEqual(one, -1.)
        self.assertEqual(one, four)

    def test_cache_evicts_least_recently_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp, "tiny.sqlite")
            sqlite3.connect(db).close()
            reward.clear_gold_cache()
            self.assertEqual(reward.load_gold_rows("SELECT 0", db), ((0,),))
            for i in range(1, reward.GOLD_CACHE_MAXSIZE + 1):
                reward.load_gold_rows(f"SELECT {i}", db)
            cache = reward._cached_gold.cache_info()
            self.assertEqual(cache.currsize, reward.GOLD_CACHE_MAXSIZE)
            self.assertEqual(cache.maxsize, reward.GOLD_CACHE_MAXSIZE)
            reward.load_gold_rows("SELECT 0", db)
            self.assertEqual(reward._cached_gold.cache_info().misses, cache.misses + 1)
            reward.clear_gold_cache()

    def train_and_logs(self, equal_rewards=False, zero_between=False, overflow=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sft = root / "sft"
            sft.mkdir()
            (sft / "adapter_config.json").write_text("{}")
            (sft / "prompt_format.txt").write_text("v2\n")
            (sft / "adapter_model.bin").write_bytes(b"tiny-reference-identity")
            data = root / "grpo.json"
            rows = [dict(db_id="tiny", question="Q" * 1000 if i == 0 else f"Q{i}",
                         schema="CREATE TABLE t(x);", SQL="SELECT x FROM t;") for i in range(4)]
            data.write_text(json.dumps(rows))
            conn = sqlite3.connect(root / "tiny.sqlite")
            conn.execute("CREATE TABLE t(x)")
            conn.close()
            scores = iter([1., .1, 1., 1., 1., .1]) if zero_between else itertools.cycle([1., .1])

            def get_reward(*args):
                score = 1. if equal_rewards else next(scores)
                return dict(r_format=0., r_exec=score, r_atomic=0., total_reward=score)

            out = root / "out"
            with patch.dict(os.environ, PROMPT_FORMAT="v2", CHECKPOINT_SYNC_ENABLED="0"), \
                 patch("src.training.runtime.load_causal_model", return_value=(TinyPolicy(), ByteTokenizer())), \
                 patch.object(trainer, "compute_dense_rewards", side_effect=get_reward), \
                 patch.object(trainer, "time") as clock:
                clock.perf_counter.side_effect = [100., 110., 115., 128.] if not zero_between else [100., 120., 125.]
                if overflow:
                    optimizer_context = patch("src.training.train_sft_generator._optimizer_update", return_value=False)
                else:
                    from contextlib import nullcontext
                    optimizer_context = nullcontext()
                with optimizer_context:
                    result = trainer.run_grpo_training(data_path=str(data), db_dir=str(root),
                        sft_checkpoint=str(sft), output_dir=str(out), device="cpu", epochs=1,
                        max_steps=4, max_length=512, max_new_tokens=3, num_rollouts=2,
                        gradient_accumulation_steps=2, save_steps=1, seed=42)
            logs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            return result, logs

    def test_gold_error_logs_source_and_id_without_sampling(self):
        with patch.object(trainer, "load_gold_rows",
                          side_effect=reward.GoldExecutionError("gold timeout")) as gold, \
             patch.object(TinyPolicy, "generate") as generate:
            result, rows = self.train_and_logs()
        self.assertEqual(result["optimizer_steps"], 0)
        generate.assert_not_called()
        self.assertTrue(all(call.kwargs["timeout"] == 30.0 for call in gold.call_args_list))
        errors = [row for row in rows if row.get("event") == "skip_gold_error"]
        self.assertEqual({row["question_id"] for row in errors}, {1, 2, 3})
        self.assertTrue(all(row["data_path"].endswith("/grpo.json")
                            and row["error"] == "gold timeout" for row in errors))

    def test_step_timing_includes_accumulation_and_partial_epoch_flush(self):
        result, logs = self.train_and_logs()
        updates = [r for r in logs if r.get("event") == "optimizer_update"]
        self.assertEqual(result["optimizer_steps"], 2)
        self.assertEqual([r["s_per_step"] for r in updates], [10., 13.])
        self.assertEqual([r["accumulated_groups"] for r in updates], [2, 1])
        self.assertEqual([r["partial_accumulation"] for r in updates], [False, True])
        self.assertTrue(any(r.get("event") == "skip_overlength" for r in logs))
        self.assertTrue(all("s_per_group" not in r for r in logs))

    def test_equal_rewards_do_not_fabricate_optimizer_step_metrics(self):
        result, logs = self.train_and_logs(equal_rewards=True)
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(any("s_per_step" in r for r in logs))

    def test_zero_signal_group_cost_is_inside_update_window(self):
        result, logs = self.train_and_logs(zero_between=True)
        updates = [r for r in logs if r.get("event") == "optimizer_update"]
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertEqual(updates[0]["s_per_step"], 20.)
        self.assertEqual(updates[0]["accumulated_groups"], 2)
        self.assertEqual(sum(r.get("event") == "grpo_group" for r in logs), 3)

    def test_skipped_optimizer_update_has_no_numeric_step_duration(self):
        result, logs = self.train_and_logs(overflow=True)
        updates = [r for r in logs if r.get("event") == "optimizer_update"]
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertTrue(updates)
        self.assertTrue(all(r["s_per_step"] is None for r in updates))


if __name__ == "__main__":
    unittest.main()
