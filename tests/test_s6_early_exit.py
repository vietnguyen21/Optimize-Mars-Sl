"""CPU unit tests for Việc 4 (S6): incremental generation with true early-exit stopping & greedy cap."""

import json
import os
import random
import tempfile
import unittest
from unittest import mock

from src.common.schemas import SQLCandidate
from src.evaluation.evaluate_end_to_end import EvaluationHarness


class TestS6EarlyExitStopsGeneration(unittest.TestCase):
    def _make_harness(self, tmp_dir: str, num_candidates: int = 6, temperature: float = 0.7,
                      early_exit_threshold=0.85, seed: int = 42):
        return EvaluationHarness(
            db_dir="data/mini",
            num_candidates=num_candidates,
            temperature=temperature,
            early_exit_threshold=early_exit_threshold,
            decision_threshold=0.50,
            output_log_dir=os.path.join(tmp_dir, "logs"),
            output_report_dir=os.path.join(tmp_dir, "reports"),
            dry_run=True,
            seed=seed,
            validator_mode="full",
        )

    def test_early_exit_stops_generator_before_k_and_logs_counts(self):
        """(a) & (c): Generator is called < K times on early exit, and logs record early_exited & num_candidates_generated."""
        with tempfile.TemporaryDirectory() as tmp:
            harness = self._make_harness(tmp, num_candidates=6, early_exit_threshold=0.85)
            call_log = []

            def side_effect_generate(prompt_or_input, gold_sql=None, num_candidates=None,
                                     temperature=None, top_p=None, top_k=None, candidate_id=None):
                call_log.append(candidate_id)
                return [
                    SQLCandidate(
                        candidate_id=candidate_id,
                        sql="SELECT COUNT(*) FROM clients;",
                        reasoning=f"cand {candidate_id}",
                        logprob=-0.1,
                    )
                ]

            with mock.patch.object(harness.candidate_generator, "generate", side_effect=side_effect_generate) as gen_mock, \
                 mock.patch.object(harness.scorer, "_compute_calibrated_logit", return_value=2.0):
                metrics = harness.evaluate_dataset("data/mini/mini_bird.jsonl", limit_samples=1)

            self.assertEqual(gen_mock.call_count, 1)
            self.assertEqual(call_log, [0])
            self.assertLess(gen_mock.call_count, 6)
            self.assertEqual(metrics["early_exit_count"], 1)

            log_path = os.path.join(tmp, "logs", "evaluation_results.jsonl")
            with open(log_path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["early_exited"])
            self.assertEqual(rows[0]["num_candidates_generated"], 1)
            self.assertEqual(len(rows[0]["candidates"]), 1)

    def test_disabled_early_exit_matches_full_k_rollout_with_same_seed(self):
        """(b): Disabling early exit produces identical candidates, scores, predictions, and RNG stream for same seed."""
        with tempfile.TemporaryDirectory() as tmp_disabled, tempfile.TemporaryDirectory() as tmp_baseline:
            harness_disabled = self._make_harness(
                tmp_disabled, num_candidates=5, early_exit_threshold=None, seed=123
            )
            harness_baseline = self._make_harness(
                tmp_baseline, num_candidates=5, early_exit_threshold=1.01, seed=123
            )

            def stochastic_generate(prompt_or_input, gold_sql=None, num_candidates=None,
                                    temperature=None, top_p=None, top_k=None, candidate_id=None):
                jitter = random.randint(1, 100000)
                return [
                    SQLCandidate(
                        candidate_id=candidate_id,
                        sql=f"SELECT COUNT(*) FROM clients; -- {candidate_id}_{jitter}",
                        reasoning=f"trace_{candidate_id}_{jitter}",
                        logprob=-0.1 * (candidate_id + 1),
                    )
                ]

            with mock.patch.object(harness_disabled.candidate_generator, "generate", side_effect=stochastic_generate) as m_dis, \
                 mock.patch.object(harness_disabled.scorer, "_compute_calibrated_logit", return_value=2.0):
                metrics_dis = harness_disabled.evaluate_dataset("data/mini/mini_bird.jsonl", limit_samples=2)

            with mock.patch.object(harness_baseline.candidate_generator, "generate", side_effect=stochastic_generate) as m_base, \
                 mock.patch.object(harness_baseline.scorer, "_compute_calibrated_logit", return_value=2.0):
                metrics_base = harness_baseline.evaluate_dataset("data/mini/mini_bird.jsonl", limit_samples=2)

            self.assertEqual(m_dis.call_count, 10)
            self.assertEqual(m_base.call_count, 10)
            self.assertEqual(metrics_dis["early_exit_count"], 0)
            self.assertEqual(metrics_dis["execution_accuracy"], metrics_base["execution_accuracy"])

            with open(os.path.join(tmp_disabled, "logs", "evaluation_results.jsonl"), encoding="utf-8") as f:
                logs_dis = [json.loads(line) for line in f]
            with open(os.path.join(tmp_baseline, "logs", "evaluation_results.jsonl"), encoding="utf-8") as f:
                logs_base = [json.loads(line) for line in f]

            for r_dis, r_base in zip(logs_dis, logs_base):
                self.assertFalse(r_dis["early_exited"])
                self.assertEqual(r_dis["num_candidates_generated"], 5)
                self.assertEqual([c["candidate_id"] for c in r_dis["candidates"]], [0, 1, 2, 3, 4])
                self.assertEqual(r_dis["predicted_sql"], r_base["predicted_sql"])
                self.assertEqual(r_dis["confidence"], r_base["confidence"])
                self.assertEqual(r_dis["candidates"], r_base["candidates"])

    def test_greedy_temperature_zero_calls_generator_once(self):
        """QA-T59-01: temperature=0 enforces greedy single candidate even if num_candidates > 1."""
        with tempfile.TemporaryDirectory() as tmp:
            harness = self._make_harness(tmp, num_candidates=4, temperature=0.0, early_exit_threshold=None)
            with mock.patch.object(harness.candidate_generator, "generate", wraps=harness.candidate_generator.generate) as gen_spy:
                metrics = harness.evaluate_dataset("data/mini/mini_bird.jsonl", limit_samples=2)
            self.assertEqual(gen_spy.call_count, 2)
            self.assertEqual(metrics["num_candidates"], 1)
            with open(os.path.join(tmp, "logs", "evaluation_results.jsonl"), encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            self.assertTrue(all(r["num_candidates_generated"] == 1 for r in rows))


if __name__ == "__main__":
    unittest.main()
