"""Tests for scripts/run_e2e_profile.py (CPU, fakes, 662-row fixture on the mini databases).

  python -m unittest -v tests.test_run_e2e_profile
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

DB_DIR = "data/mini"
GOOD, OTHER, BAD = "SELECT 1", "SELECT 2", "SELECT nope FROM missing_table"
UNLOAD = ("resource", "scripts.run_e2e_profile", "scripts.generate_candidates")


class FakePipeline:
    """Embedding model, greedy function and sampler in one; records every argument they receive.

    Greedy SQL fails when the question number is a multiple of 5; prompts in `too_long` are overlength."""

    def __init__(self, prompt_too_long, too_long=()):
        self.prompt_too_long, self.too_long = prompt_too_long, set(too_long)
        self.seen, self.greedy_calls, self.seeds, self.sampled, self.pending = [], [], [], [], []
        self.greedy_inputs, self.sample_inputs, self.max_prompt_lengths = [], [], []

    def encode(self, texts, **kwargs):
        self.seen += texts
        return np.array([[1.0, len(t) % 7, len(t) % 11] for t in texts])

    def greedy(self, question, schema, evidence):
        self.seen += [question, schema, evidence]
        self.greedy_calls.append(question)
        self.greedy_inputs.append((question, schema, evidence))
        if question in self.too_long:
            return {"sql": "", "tokens_in": 3000, "tokens_out": 0, "overlength": True}
        return {"sql": BAD if int(question[1:]) % 5 == 0 else GOOD, "tokens_in": 100, "tokens_out": 10,
                "overlength": False}

    def generate(self, inp, num_candidates):
        assert num_candidates == 1
        self.seen += [str(inp.model_dump()), str(inp.sub_schema.model_dump())]
        self.sampled.append((inp.question, inp.temperature, inp.top_p, inp.top_k))
        self.sample_inputs.append((inp.question, inp.sub_schema.ddl_statements, inp.evidence))
        if inp.question in self.too_long:
            raise self.prompt_too_long("too long")
        sql = (BAD, OTHER, GOOD, GOOD)[len(self.pending)]
        self.pending.append((100, 20))
        return [types.SimpleNamespace(sql=sql)]

    def usage(self):
        out, self.pending = self.pending, []
        return out


class RunE2EProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Same stub as tests/test_run_profile.py: src.evaluation imports the POSIX-only resource module.
        try:
            import resource  # noqa: F401
        except ImportError:
            sys.modules["resource"] = types.ModuleType("resource")
            cls.addClassCleanup(cls._unload)
        from scripts import run_e2e_profile
        from src.evaluation.generator_only import cal_a_300_indices
        cls.e2e = run_e2e_profile
        cal300 = cal_a_300_indices()
        cls.warmup, cls.measured = cal300[1:4], cal300[::6]

    @staticmethod
    def _unload():
        for name in [n for n in sys.modules if n in UNLOAD or n.split(".")[:2] == ["src", "evaluation"]]:
            del sys.modules[name]

    def setUp(self):
        # No GPU by default, so results match on CUDA machines; the peak memory test patches its own.
        no_cuda = mock.patch.object(self.e2e, "_torch_cuda", lambda: None)
        no_cuda.start()
        self.addCleanup(no_cuda.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.data = self.tmp / "retrieval_dev.jsonl"
        self.write_jsonl(self.data, [
            {"question": f"q{i}", "db_id": ("financial_mini", "california_schools")[i % 2], "evidence": f"e{i}",
             "SQL": f"GOLD_SQL_{i}", "gold_sql": f"GOLD_SQL_{i}"} for i in range(662)])
        self.sprime = self.tmp / "s_prime_cal_a.jsonl"
        self.write_sprime(range(662))
        self.out = self.tmp / "runs" / "m7-profile-e2e-seed42"

    @staticmethod
    def write_jsonl(path, rows):
        path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"))

    def write_sprime(self, ids):
        self.write_jsonl(self.sprime, [{"question_id": f"retrieval_dev:{i}", "db_id": "x", "tables": ["frozen_only"]}
                                       for i in ids])

    def measure(self, too_long=()):
        fake = FakePipeline(self.e2e.PromptTooLongError, too_long)
        inputs = self.e2e.prepare(self.data, self.sprime, self.out)
        rows, index_s = self.e2e.measure(inputs, DB_DIR, fake, fake.greedy, fake, fake.usage, fake.seeds.append)
        return fake, rows, index_s

    def main(self, *extra):
        argv = ["--data-dir", str(self.tmp), "--sprime-file", str(self.sprime), "--out-dir", str(self.out),
                "--db-dir", DB_DIR, *extra]
        with contextlib.redirect_stdout(io.StringIO()):
            return self.e2e.main(argv)

    # ---- one measured pass

    def test_questions_seeds_and_real_vote(self):
        fake, rows, index_s = self.measure()
        self.assertEqual((len(self.measured), len(self.warmup)), (50, 3))
        self.assertEqual(fake.greedy_calls, [f"q{i}" for i in self.warmup + self.measured])
        self.assertEqual([r["question_id"] for r in rows], [f"retrieval_dev:{i}" for i in self.measured])
        self.assertEqual(fake.seeds, [42 + 1000 * i + k for i in self.warmup + self.measured for k in range(4)])
        self.assertEqual({s[1:] for s in fake.sampled}, {(0.7, 0.9, 50)})
        self.assertEqual(set(index_s), {"financial_mini", "california_schools"})
        for line, row in zip(self.measured, rows):
            self.assertEqual(row["triggered"], line % 5 == 0)
            self.assertEqual(row["greedy_exec_ok"], line % 5 != 0)
            self.assertEqual(row["sample_sql"], [BAD, OTHER, GOOD, GOOD])
            self.assertEqual((row["calls_sample"], row["tokens_in_sample"], row["tokens_out_sample"]), (4, 400, 80))
            self.assertEqual(row["peak_vram_bytes"], {"grounding": None, "greedy": None, "sampling": None})
            for stage in self.e2e.STAGES:
                self.assertGreaterEqual(row[stage], 0, stage)
            self.assertGreater(row["encode_s"], 0)
            self.assertGreater(row["vote_exec_s"], 0)  # the real majority_vote_v1 ran on the mini database

    def test_time_goes_to_the_stage_that_spent_it(self):
        clock = [0]

        def costing(cost, fn):
            def run(*args, **kwargs):
                clock[0] += cost
                return fn(*args, **kwargs)
            return run

        from src.grounding.embedding_retriever import LitESQLEmbeddingRetriever
        vote = self.e2e.majority_vote
        with contextlib.ExitStack() as patches:
            patches.enter_context(mock.patch.object(
                self.e2e, "time", types.SimpleNamespace(perf_counter=lambda: clock[0])))
            for owner, name, cost in ((FakePipeline, "encode", 1), (LitESQLEmbeddingRetriever, "retrieve", 2),
                                      (self.e2e.NodeWeightedSteinerTree, "build_compact_subschema", 4),
                                      (self.e2e, "sprime_schema", 8), (FakePipeline, "greedy", 16),
                                      (self.e2e, "execute_query_safely", 32), (FakePipeline, "generate", 64),
                                      (vote, "execute_readonly_sqlite", 128), (vote, "majority_vote_v1", 1024)):
                patches.enter_context(mock.patch.object(owner, name, costing(cost, getattr(owner, name))))
            _, rows, _ = self.measure()
        expected = {"encode_s": 1, "select_s": 2, "steiner_s": 4, "schema_s": 8, "greedy_s": 16, "greedy_exec_s": 32,
                    "sample_s": 4 * 64, "vote_exec_s": 4 * 128, "vote_s": 1024}
        for row in rows:
            self.assertEqual({stage: row[stage] for stage in self.e2e.STAGES}, expected)

    def test_both_generators_get_the_same_schema_and_evidence(self):
        fake, _, _ = self.measure()
        self.assertEqual(fake.sample_inputs, [x for x in fake.greedy_inputs for _ in range(4)])
        for question, schema, evidence in fake.greedy_inputs:
            self.assertIn("CREATE TABLE", schema)
            self.assertEqual(evidence, "e" + question[1:])

    def test_no_gold_reaches_any_stage(self):
        fake, rows, _ = self.measure()
        self.assertNotIn("GOLD_SQL", "\n".join(fake.seen) + json.dumps(rows))
        self.assertTrue(any("CREATE TABLE" in text for text in fake.seen))
        executed = []
        real = self.e2e.execute_query_safely
        with mock.patch.object(self.e2e, "execute_query_safely",
                               lambda sql, *a: executed.append(sql) or real(sql, *a)):
            self.measure()
        self.assertEqual(set(executed), {GOOD, BAD})

    def test_timed_vote_splits_execution_and_restores(self):
        vote = self.e2e.majority_vote
        original = vote.execute_readonly_sqlite
        clock = iter(range(100))
        exec_s, rest_s = self.e2e.timed_vote([GOOD, BAD], f"{DB_DIR}/financial_mini.sqlite", lambda: next(clock))
        self.assertEqual((exec_s, rest_s), (2, 3))  # ticks: start, 2 x (begin, end), stop
        self.assertIs(vote.execute_readonly_sqlite, original)

    def test_overlength_greedy_and_sampling(self):
        line = self.measured[1]
        fake, rows, _ = self.measure(too_long=[f"q{line}"])
        row = rows[1]
        self.assertTrue(row["overlength"] and row["triggered"])
        self.assertEqual((row["calls_greedy"], row["calls_sample"], row["sample_sql"]), (0, 0, []))
        configs = self.e2e.summarize([row])["configurations"]
        for name in ("V0", "V1", "V0F"):  # the prompt counts once, with no model call
            self.assertEqual((configs[name]["tokens_per_q"], configs[name]["calls_per_q"]), (3000, 0), name)
        self.assertEqual(len(rows), 50)

    def test_other_errors_and_lost_token_counts_propagate(self):
        inputs = self.e2e.prepare(self.data, self.sprime, self.out)
        fake = FakePipeline(self.e2e.PromptTooLongError)
        with self.assertRaisesRegex(RuntimeError, "0 sampled calls captured"):
            self.e2e.measure(inputs, DB_DIR, fake, fake.greedy, fake, lambda: [], fake.seeds.append)
        fake.generate = mock.Mock(side_effect=ValueError("boom"))
        with self.assertRaisesRegex(ValueError, "boom"):
            self.e2e.measure(inputs, DB_DIR, fake, fake.greedy, fake, fake.usage, fake.seeds.append)

    def test_peak_memory_reset_per_stage_group(self):
        events, peaks = [], iter(range(1, 1000))
        cuda = types.SimpleNamespace(synchronize=lambda: events.append("sync"),
                                     reset_peak_memory_stats=lambda: events.append("reset"),
                                     max_memory_allocated=lambda: events.append("peak") or next(peaks))
        with mock.patch.object(self.e2e, "_torch_cuda", lambda: types.SimpleNamespace(cuda=cuda)):
            _, rows, _ = self.measure()
        self.assertEqual([e for e in events if e != "sync"], ["reset", "peak"] * 3 * 53)
        self.assertEqual(rows[0]["peak_vram_bytes"], {"grounding": 10, "greedy": 11, "sampling": 12})  # after 3 warm-ups
        self.assertIn("sync", events)

    def test_capture_counts_output_tokens(self):
        greedy_out = np.array([[1, 2, 3]])
        sampled = types.SimpleNamespace(sequences=np.array([[1, 2, 7, 8, 0, 0]]))  # 0 = EOS, 2 prompt tokens
        outputs = [greedy_out, sampled, sampled]
        model = types.SimpleNamespace(generate=lambda **kw: outputs.pop(0))
        tokenizer = types.SimpleNamespace(eos_token_id=0, decode=lambda ids, **kw: "x" * len(ids))
        usage = self.e2e.capture_sampling(model, tokenizer)
        ids = np.array([[1, 2]])
        self.assertIs(model.generate(input_ids=ids), greedy_out)
        self.assertIs(model.generate(input_ids=ids), sampled)
        model.generate(input_ids=ids)
        self.assertEqual(usage(), [(2, 3), (2, 3)])
        self.assertEqual(usage(), [])

    # ---- composition

    def rows(self):
        """Two questions: stage values are distinct powers of two; the second one is triggered."""
        base = dict(zip(self.e2e.STAGES, (1, 2, 4, 8, 16, 32, 64, 128, 256)), tokens_in_greedy=100,
                    tokens_out_greedy=10, calls_greedy=1, tokens_in_sample=400, tokens_out_sample=80, calls_sample=4,
                    overlength=False)
        gib = 2**30
        return [dict(base, triggered=False, peak_vram_bytes={"grounding": 1 * gib, "greedy": 2 * gib,
                                                             "sampling": 9 * gib}),
                dict(base, triggered=True, peak_vram_bytes={"grounding": 1 * gib, "greedy": 3 * gib,
                                                            "sampling": 4 * gib})]

    def test_composition(self):
        rows = self.rows()
        for picked, v0f, tokens, calls, peak in ((rows[:1], 63, 110, 1, 2), (rows[1:], 511, 590, 5, 4)):
            result = self.e2e.summarize(picked)["configurations"]
            self.assertEqual(result["V0"]["latency_mean_s"], 31)
            self.assertEqual(result["V1"]["latency_mean_s"], 15 + 448)
            self.assertEqual((result["V1"]["tokens_per_q"], result["V1"]["calls_per_q"]), (480, 4))
            self.assertEqual((result["V0F"]["latency_mean_s"], result["V0F"]["tokens_per_q"],
                              result["V0F"]["calls_per_q"], result["V0F"]["peak_vram_gb"]), (v0f, tokens, calls, peak))
        both = self.e2e.summarize(rows)
        self.assertEqual(both["configurations"]["V0F"]["n_triggered"], 1)
        self.assertEqual([both["configurations"][c]["peak_vram_gb"] for c in ("V0", "V1")], [3, 9])
        self.assertEqual(both["stages"]["grounding_s"], {"median_s": 15, "p90_s": 15, "mean_s": 15})
        ten = [dict(rows[0], greedy_s=i) for i in range(1, 11)]
        self.assertEqual(self.e2e.summarize(ten)["stages"]["greedy_s"]["p90_s"], 9)  # ceil(0.9n)-th value

    def test_derived_expected_cost(self):
        derived = self.e2e.summarize(self.rows())["V0F_expected"]
        self.assertEqual(derived["label"], "derived")
        self.assertAlmostEqual(derived["trigger_rate"], 0.09)
        self.assertAlmostEqual(derived["latency_mean_s"], 63 + 0.09 * 448)
        self.assertAlmostEqual(derived["tokens_per_q"], 110 + 0.09 * 480)
        self.assertAlmostEqual(derived["calls_per_q"], 1 + 0.09 * 4)

    # ---- frozen S'

    def test_table_set_difference_listed(self):
        rows = [{"question_id": "retrieval_dev:0", "tables": ["b", "a"]},
                {"question_id": "retrieval_dev:1", "tables": ["a"]}]
        self.assertEqual(self.e2e.compare_tables(rows, [["a", "b"], ["a", "c"]]), {
            "n_compared": 2, "n_differ": 1,
            "differences": [{"question_id": "retrieval_dev:1", "live": ["a"], "frozen": ["a", "c"]}]})

    def test_missing_sprime_id_raises(self):
        self.write_sprime(i for i in range(662) if i != self.measured[3])
        with self.assertRaisesRegex(ValueError, f"No S' entry for .*retrieval_dev:{self.measured[3]}'"):
            self.main("--cpu-mode")
        self.assertFalse(self.out.exists())

    # ---- main

    def test_cpu_mode_writes_both_files(self):
        profile = self.main("--cpu-mode")
        folder = self.out / "cpu_mode" / "cal_a300" / "e2e"
        raw = (folder / "rows.jsonl").read_bytes() + (folder / "profile_e2e.json").read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertNotIn(b"GOLD_SQL", raw)
        rows = [json.loads(x) for x in (folder / "rows.jsonl").read_text("utf-8").splitlines()]
        self.assertEqual([r["question_id"] for r in rows], [f"retrieval_dev:{i}" for i in self.measured])
        self.assertEqual(json.loads((folder / "profile_e2e.json").read_text("utf-8")), profile)
        self.assertIs(profile["cpu_mode"], True)
        self.assertEqual({r["triggered"] for r in rows}, {True, False})
        self.assertEqual(profile["live_vs_frozen_sprime"]["n_differ"], 50)
        self.assertEqual(profile["configurations"]["V0F"]["n_triggered"], sum(r["triggered"] for r in rows))
        launch = json.loads(next((self.out / "cpu_mode").glob("launch-e2e-*.json")).read_text("utf-8"))
        self.assertIs(launch["cpu_mode"], True)
        self.assertFalse((self.out / "cal_a300").exists())

    def test_real_run_needs_checkpoints(self):
        with self.assertRaisesRegex(SystemExit, "required without --cpu-mode"):
            self.main()
        self.assertFalse(self.out.exists())

    def real_main(self, fake, load_generator):
        """main without --cpu-mode, with the model loaders replaced."""
        from src.training import runtime
        adapter, retriever = self.tmp / "adapter", self.tmp / "retriever"
        for folder in (adapter, retriever):
            folder.mkdir(exist_ok=True)

        def build(result):
            def factory(*args, **kwargs):
                fake.max_prompt_lengths.append(kwargs["max_prompt_length"])
                return result
            return factory

        with mock.patch.object(runtime, "load_causal_model", load_generator), \
                mock.patch.object(runtime, "seed_everything", fake.seeds.append), \
                mock.patch.object(self.e2e, "load_embedding_model", lambda path: (fake, path)), \
                mock.patch.object(self.e2e, "make_hf_generate_fn", build(fake.greedy)), \
                mock.patch.object(self.e2e, "CandidateGenerator", build(fake)), \
                mock.patch.object(self.e2e, "capture_sampling", lambda *a: fake.usage), \
                mock.patch.dict(os.environ):
            return self.main("--checkpoint", str(adapter), "--retriever-checkpoint", str(retriever))

    def test_launch_record_and_missing_weights(self):
        fake = FakePipeline(self.e2e.PromptTooLongError)
        launches = []

        def load_generator(path, training, device):  # the launch record exists before the models load
            launches.extend(self.out.glob("launch-e2e-*.json"))
            return object(), object()

        with self.assertRaisesRegex(SystemExit, "No .*weight file in .*adapter"):
            self.real_main(fake, load_generator)
        (self.tmp / "adapter" / "adapter_model.safetensors").write_bytes(b"adapter")
        with self.assertRaisesRegex(SystemExit, "No .*weight file in .*retriever"):
            self.real_main(fake, load_generator)
        self.assertEqual((launches, fake.greedy_calls), ([], []))

        (self.tmp / "retriever" / "pytorch_model.bin").write_bytes(b"retriever")
        profile = self.real_main(fake, load_generator)
        self.assertEqual(len(launches), 1)
        launch = json.loads(launches[0].read_text("utf-8"))
        self.assertEqual(launch["adapter_sha256"],
                         {"adapter_model.safetensors": hashlib.sha256(b"adapter").hexdigest()})
        self.assertEqual(launch["retriever_sha256"], {"pytorch_model.bin": hashlib.sha256(b"retriever").hexdigest()})
        self.assertEqual(launch["input_sha256"], hashlib.sha256(self.data.read_bytes()).hexdigest())
        self.assertEqual(launch["sprime_sha256"], hashlib.sha256(self.sprime.read_bytes()).hexdigest())
        self.assertEqual((launch["seed"], launch["cpu_mode"], launch["argv"][0]), (42, False, "--data-dir"))
        self.assertTrue({"started", "grounding_device", "generator_device"} <= set(launch))
        self.assertIn("python", launch["versions"])
        for key in ("commit", "dirty", "code_hash", "input_sha256", "sprime_sha256", "adapter_sha256",
                    "retriever_sha256"):
            self.assertEqual(profile[key], launch[key], key)
        self.assertEqual(fake.seeds[0], 42)
        self.assertEqual(fake.max_prompt_lengths, [2048, 2048])

    def test_existing_output_not_overwritten(self):
        fake = FakePipeline(self.e2e.PromptTooLongError)
        load_generator = mock.Mock(side_effect=AssertionError("model loaded"))
        for path in self.e2e.output_paths(self.out):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("old", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                self.real_main(fake, load_generator)
            self.assertEqual(path.read_text("utf-8"), "old")
            path.unlink()
        self.assertEqual((fake.seen, load_generator.called), ([], False))


if __name__ == "__main__":
    unittest.main()
