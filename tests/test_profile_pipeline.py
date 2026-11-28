"""Tests for scripts/profile_pipeline.py (CPU, fake run_one). Run:
    python -m unittest -v tests.test_profile_pipeline
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from scripts import profile_pipeline as p

FIELDS = {"baseline", "gpu", "n", "batch", "latency_median_s", "latency_p90_s",
          "peak_vram_gb", "tokens_per_q", "calls_per_q", "commit"}
DURATIONS = [5, 1, 9, 3, 7, 2, 10, 4, 8, 6]  # sorted 1..10: median 5.5, ceil(0.9*10)=9th = 9


def _clock(durations):
    """perf_counter values giving each measured question its duration (start, end pairs)."""
    ticks, now = [], 0
    for duration in durations:
        ticks += [now, now + duration]
        now += duration + 100
    return iter(ticks)


class FakeRunner:
    def __init__(self, fail_on=None):
        self.seen = []
        self.fail_on = fail_on

    def __call__(self, question):
        self.seen.append(question)
        if question == self.fail_on:
            raise RuntimeError("generation failed")
        return {"tokens_in": 100, "tokens_out": question, "n_calls": 1 + question % 2}


class ProfilePipelineTests(unittest.TestCase):
    def profile(self, runner, questions, warmup, durations):
        with mock.patch.object(p, "perf_counter", side_effect=_clock(durations)):
            return p.profile_pipeline(runner, questions, "B0", "abc123", warmup)

    def test_cpu_profile_exact_median_and_p90(self):
        runner = FakeRunner()
        with mock.patch.object(p, "torch", None):
            result = self.profile(runner, range(10), [50, 51, 52], DURATIONS)
        self.assertEqual(set(result), FIELDS)
        self.assertEqual(result["latency_median_s"], 5.5)
        self.assertEqual(result["latency_p90_s"], 9)
        self.assertEqual(result["n"], 10)
        self.assertEqual(result["batch"], 1)
        self.assertEqual(result["gpu"], "cpu")
        self.assertIsNone(result["peak_vram_gb"])
        self.assertEqual(result["tokens_per_q"], 104.5)  # 100 + mean(0..9)
        self.assertEqual(result["calls_per_q"], 1.5)
        self.assertEqual((result["baseline"], result["commit"]), ("B0", "abc123"))
        self.assertEqual(runner.seen, [50, 51, 52] + list(range(10)))

    def test_p90_rank_for_odd_n(self):
        # n=7: ceil(6.3)=7th sorted value; median = 4th
        with mock.patch.object(p, "torch", None):
            result = self.profile(FakeRunner(), range(7), [], [7, 1, 6, 2, 5, 3, 4])
        self.assertEqual((result["latency_median_s"], result["latency_p90_s"], result["n"]), (4, 7, 7))

    def test_warmup_not_counted(self):
        with mock.patch.object(p, "torch", None):
            result = self.profile(FakeRunner(), [1, 2], [3, 4, 5], [1, 2])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["tokens_per_q"], 101.5)

    def test_run_one_error_propagates(self):
        with mock.patch.object(p, "torch", None), self.assertRaisesRegex(RuntimeError, "generation failed"):
            self.profile(FakeRunner(fail_on=3), range(10), [], DURATIONS)

    def test_rejects_empty_and_batch_other_than_one(self):
        with mock.patch.object(p, "torch", None):
            with self.assertRaisesRegex(ValueError, "No measured"):
                p.profile_pipeline(FakeRunner(), [], "B0", "abc123", [])
            with self.assertRaisesRegex(ValueError, "batch 1"):
                p.profile_pipeline(FakeRunner(), [1], "B0", "abc123", [], batch=2)

    def test_torch_without_cuda_is_cpu(self):
        cuda = mock.Mock()
        cuda.is_available.return_value = False
        with mock.patch.object(p, "torch", SimpleNamespace(cuda=cuda)):
            result = self.profile(FakeRunner(), range(10), [], DURATIONS)
        self.assertEqual(result["gpu"], "cpu")
        self.assertIsNone(result["peak_vram_gb"])
        cuda.synchronize.assert_not_called()
        cuda.reset_peak_memory_stats.assert_not_called()

    def test_fake_cuda_sync_reset_after_warmup_and_gb(self):
        events = []
        runner = FakeRunner()

        def run_one(question):
            events.append(question)
            return runner(question)

        cuda = mock.Mock()
        cuda.is_available.return_value = True
        cuda.get_device_name.return_value = "Tesla T4"
        cuda.max_memory_allocated.return_value = 3 * 2**29
        cuda.synchronize.side_effect = lambda: events.append("sync")
        cuda.reset_peak_memory_stats.side_effect = lambda: events.append("reset")
        with mock.patch.object(p, "torch", SimpleNamespace(cuda=cuda)):
            result = p.profile_pipeline(run_one, [1, 2], "B0", "abc123", [7])
        self.assertEqual(result["gpu"], "Tesla T4")
        self.assertEqual(result["peak_vram_gb"], 1.5)
        self.assertEqual(events, [7, "sync", "reset", "sync", 1, "sync", "sync", 2, "sync"])
        cuda.get_device_name.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
