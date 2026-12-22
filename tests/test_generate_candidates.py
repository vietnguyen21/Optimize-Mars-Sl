"""Tests for scripts/generate_candidates.py (PHIEU_W2 section 5): CPU only, data/mini, a fake generator.

  python -m unittest -v tests.test_generate_candidates
"""
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import generate_candidates as gc
from src.common.schemas import SQLCandidate
from src.evaluation.candidate_generator import PromptTooLongError
from src.evaluation.generator_only import full_schema, read_jsonl_lf
from src.evaluation.metrics import execute_query_safely

DB_DIR = "data/mini"
MINI_ROWS = [r for r in read_jsonl_lf("data/mini/mini_bird.jsonl") if r["db_id"] == "financial_mini"]
WRONG, ERROR, EMPTY_RESULT = "SELECT 12345", "SELECT nope FROM missing_table", "SELECT name FROM clients WHERE 1 = 0"
META = {"checkpoint": "runs/m3-sft-only-seed42/train/sft_jepa_3b/checkpoint-838", "commit": "a" * 40,
        "schema_mode": "full", "max_prompt_length": 2048, "prompt_format": "v2", "input_sha256": "0" * 64,
        "ids_sha256": "1" * 64, "db_dir": DB_DIR, "cpu_mode": True}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def schema_fn(row):
    return full_schema(row, DB_DIR)


class FakeGenerator:
    """generate(prompt_or_input, **kw) like CandidateGenerator; logs every call in `events`.

    plan(row_question, sample_idx) -> SQL. sample_idx is read back from the seed set just before."""

    def __init__(self, events, plan, too_long=(), fail_after=None):
        self.events, self.plan, self.too_long, self.fail_after = events, plan, set(too_long), fail_after
        self.calls = []

    def generate(self, prompt_or_input, **kw):
        self.calls.append((prompt_or_input, kw))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise KeyboardInterrupt  # a disconnect in the middle of the run
        seed = [e[1] for e in self.events if e[0] == "seed"][-1]
        self.events.append(("gen", prompt_or_input.question))
        if prompt_or_input.question in self.too_long:
            raise PromptTooLongError("too long")
        return [SQLCandidate(candidate_id=0, sql=self.plan(prompt_or_input.question, (seed - 42) % 1000))]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cal_b = self.dir / "cal_b.jsonl"
        write_jsonl(self.cal_b, MINI_ROWS)
        self.out = self.dir / "run"
        self.events = []
        self.gold = {r["question"]: r["SQL"] for r in MINI_ROWS}

    def tearDown(self):
        self.tmp.cleanup()

    def plan4(self, question, idx):
        """sample 0 right, 1 runs but wrong, 2 does not run, 3 empty result."""
        return [self.gold[question], WRONG, ERROR, EMPTY_RESULT][idx]

    def seed_fn(self, seed):
        self.events.append(("seed", seed))

    def rows(self, ids=None, n=3):
        return gc.load_input("cal_b", self.cal_b, ids or [f"cal_b:{i}" for i in range(n)])

    def run_gen(self, rows=None, plan=None, meta=None, k=4, **gen_kw):
        self.gen = FakeGenerator(self.events, plan or self.plan4, **gen_kw)
        return gc.generate_candidates(rows or self.rows(), "cal_b", self.gen, schema_fn, str(self.out),
                                      dict(meta or META), k=k, seed_fn=self.seed_fn)

    def read(self, name):
        return read_jsonl_lf(self.out / name)


class GenerateTest(Base):
    def test_gold_never_reaches_generate(self):
        seen = []

        def recording_schema_fn(row):
            seen.append(dict(row))
            return schema_fn(row)
        self.gen = FakeGenerator(self.events, self.plan4)
        gc.generate_candidates(self.rows(), "cal_b", self.gen, recording_schema_fn, str(self.out), dict(META),
                               seed_fn=self.seed_fn)
        self.assertTrue(seen)
        for row in seen:
            self.assertEqual(set(row), {"question_id", "db_id", "question", "evidence"}, "schema_fn sees no gold")
        self.assertEqual(len(self.gen.calls), 12)
        for inp, kw in self.gen.calls:
            self.assertNotIn("gold_sql", kw)
            gold = self.gold[inp.question]
            for text in (inp.question, inp.evidence, inp.sub_schema.ddl_statements):
                self.assertNotIn(gold, text)

    def test_k_rows_per_question(self):
        self.run_gen()
        cands = self.read("candidates_cal_b.jsonl")
        self.assertEqual(len(cands), 3 * 4)
        for i in range(3):
            self.assertEqual([c["sample_idx"] for c in cands if c["question_id"] == f"cal_b:{i}"], [0, 1, 2, 3])
        for inp, kw in self.gen.calls:
            self.assertEqual(kw, {"num_candidates": 1})
            self.assertEqual((inp.temperature, inp.top_p, inp.top_k), (0.7, 0.9, 50))

    def test_seed_before_every_sample(self):
        self.run_gen(self.rows(["cal_b:5", "cal_b:2"]))
        seeds = [5042, 5043, 5044, 5045, 2042, 2043, 2044, 2045]
        self.assertEqual([e[0] for e in self.events], ["seed", "gen"] * 8)
        self.assertEqual([e[1] for e in self.events if e[0] == "seed"], seeds)
        self.assertEqual([c["seed"] for c in self.read("candidates_cal_b.jsonl")], seeds)

    def test_fields_and_types(self):
        self.run_gen()
        cands = self.read("candidates_cal_b.jsonl")
        for c in cands:
            self.assertEqual(tuple(c), gc.CANDIDATE_FIELDS, "exactly the 9 fields of QUC s11, in order")
        gc.check_rows("candidates", cands, k=4)
        broken = [dict(c) for c in cands]
        del broken[0]["seed"]
        with self.assertRaises(ValueError):
            gc.check_rows("candidates", broken, k=4)
        for field, value in (("exec_ok", "true"), ("sample_idx", "0"), ("seed", 42.0), ("question_id", "cal_b-0")):
            with self.assertRaises(ValueError, msg=field):
                gc.check_rows("candidates", [dict(cands[0], **{field: value})] + cands[1:], k=4)
        with self.assertRaises(ValueError):
            gc.check_rows("candidates", [dict(c, overlength=False) for c in cands], k=4)
        with self.assertRaises(ValueError):
            gc.check_rows("candidates", cands[:-1], k=4)

    def test_labels_only_after_generation(self):
        def logged(sql, db, timeout):
            self.events.append(("exec", sql))
            return execute_query_safely(sql, db, timeout)
        with mock.patch.object(gc, "execute_query_safely", side_effect=logged):
            self.run_gen()
        kinds = [e[0] for e in self.events]
        self.assertGreater(kinds.index("exec"), max(i for i, e in enumerate(kinds) if e == "gen"))
        for p in self.read("candidates_cal_b.partial.jsonl"):
            self.assertEqual(tuple(p), gc.PARTIAL_FIELDS)
            self.assertNotIn("exec_ok", p)
            self.assertNotIn("exec_match", p)

    def test_exec_ok_and_exec_match(self):
        bad = dict(MINI_ROWS[2], SQL="SELECT nope FROM gold_broken")
        write_jsonl(self.cal_b, MINI_ROWS[:2] + [bad] + MINI_ROWS[3:])
        summary = self.run_gen()
        cands = self.read("candidates_cal_b.jsonl")
        got = {(c["question_id"], c["sample_idx"]): (c["exec_ok"], c["exec_match"]) for c in cands}
        for i in (0, 1):
            self.assertEqual(got[(f"cal_b:{i}", 0)], (True, True), "right SQL")
            self.assertEqual(got[(f"cal_b:{i}", 1)], (True, False), "runs but wrong")
            self.assertEqual(got[(f"cal_b:{i}", 2)], (False, False), "does not run")
            self.assertEqual(got[(f"cal_b:{i}", 3)], (True, False), "empty result still runs")
        self.assertFalse(any(m for (q, _), (_, m) in got.items() if q == "cal_b:2"), "gold error: no match")
        self.assertEqual(summary["n_gold_error"], 1)
        self.assertEqual([g["question_id"] for g in self.read("gold_error_cal_b.jsonl")], ["cal_b:2"])
        self.assertEqual(summary["pct_exec_match"], 100.0 * 2 / 12)
        self.assertEqual(summary["pct_exec_ok"], 100.0 * 9 / 12)

    def test_no_match_when_gold_fails(self):
        gold_sql = {r["SQL"] for r in MINI_ROWS}

        def fake_exec(sql, db, timeout):  # a failing gold that still returns rows equal to a candidate's
            return (False, [(1,)]) if sql in gold_sql else (True, [(1,)])
        with mock.patch.object(gc, "execute_query_safely", side_effect=fake_exec):
            summary = self.run_gen(plan=lambda q, idx: "SELECT 1")
        self.assertFalse(any(c["exec_match"] for c in self.read("candidates_cal_b.jsonl")))
        self.assertEqual(summary["n_gold_error"], 3)

    def test_prompt_too_long(self):
        rows = self.rows()
        summary = self.run_gen(rows, too_long={rows[1]["question"]})
        self.assertEqual(summary["n_too_long"], 1)
        self.assertEqual(self.read("too_long_cal_b.jsonl"),
                         [{"question_id": "cal_b:1", "db_id": "financial_mini", "split": "cal_b"}])
        cands = self.read("candidates_cal_b.jsonl")
        self.assertNotIn("cal_b:1", {c["question_id"] for c in cands})
        self.assertEqual(len(cands), 2 * 4)
        self.assertEqual(len(self.gen.calls), 4 + 1 + 4, "the rest of a too-long question is not tried")

    def test_empty_sql_kept(self):
        summary = self.run_gen(plan=lambda q, idx: "" if idx == 3 else self.gold[q])
        empty = [c for c in self.read("candidates_cal_b.jsonl") if c["sql"] == ""]
        self.assertEqual(len(empty), 3)
        self.assertTrue(all(not c["exec_ok"] and not c["exec_match"] for c in empty))
        self.assertEqual(summary["n_empty_sql"], 3)

    def test_resume_after_interruption(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_gen(fail_after=5)  # the 6th call fails
        self.assertFalse((self.out / "candidates_cal_b.jsonl").exists())
        partial = self.out / "candidates_cal_b.partial.jsonl"
        self.assertEqual(len(self.read(partial.name)), 5)
        with open(partial, "ab") as f:
            f.write(b'{"question_id": "cal_b:1", "db_id": "fin')  # a 6th line cut by a disconnect
        self.events.clear()
        self.run_gen()
        # 5 complete lines kept (cal_b:0 samples 0-3, cal_b:1 sample 0): only the 7 missing
        # (question_id, sample_idx) are generated; the cut line (cal_b:1 sample 1, seed 1043) again.
        self.assertEqual([e[1] for e in self.events if e[0] == "seed"],
                         [1043, 1044, 1045, 2042, 2043, 2044, 2045])
        self.assertEqual(len(self.gen.calls), 7)
        cands = self.read("candidates_cal_b.jsonl")
        self.assertEqual(sorted((c["question_id"], c["sample_idx"]) for c in cands),
                         sorted((f"cal_b:{i}", j) for i in range(3) for j in range(4)))

    def test_no_overwrite_and_meta(self):
        self.run_gen()
        with self.assertRaises(FileExistsError):
            self.run_gen()
        for name in ("candidates_cal_b.jsonl", "gold_error_cal_b.jsonl", "summary_cal_b.json"):
            (self.out / name).unlink()
        with self.assertRaises(ValueError):
            self.run_gen(meta=dict(META, checkpoint="runs/other/train/sft_jepa_3b/checkpoint-838"))
        with self.assertRaises(ValueError):
            self.run_gen(meta={k: v for k, v in META.items() if k != "commit"})

    def test_train_ids(self):
        train = self.dir / "train_filtered.jsonl"
        write_jsonl(train, [dict(r, question_id=f"train:{i}") for i, r in enumerate(MINI_ROWS[:4])])
        self.assertEqual([r["question_id"] for r in gc.load_input("train", train)], [f"train:{i}" for i in range(4)])
        write_jsonl(train, [dict(r, question_id=f"train:{i}") for i, r in enumerate(MINI_ROWS[:3])] +
                    [dict(MINI_ROWS[3], question_id="sft_train:3")])
        with self.assertRaises(ValueError):
            gc.load_input("train", train)
        rows = [dict(r, question_id=q) for r, q in zip(MINI_ROWS, ["train:0", "sft_train:3"])]
        with self.assertRaises(ValueError):
            gc.generate_candidates(rows, "train", FakeGenerator([], self.plan4), schema_fn, str(self.out), META,
                                   seed_fn=self.seed_fn)
        with self.assertRaises(ValueError):
            gc.load_input("cal_a", self.cal_b)  # cal_a reads retrieval_dev.jsonl

    def test_missing_database_stops(self):
        with self.assertRaises(FileNotFoundError):
            self.run_gen(meta=dict(META, db_dir=str(self.dir)))
        self.assertEqual(self.gen.calls, [], "stops before generating")
        self.assertFalse((self.out / "candidates_cal_b.jsonl").exists(), "no false labels written")


    def test_train_cal_a_cal_b_files_unchanged(self):
        """sha256 of the files written at d2c46ee, before bird_dev was added (T78)."""
        for split, stem, sha in (
            ("train", "train", "a7da8f4dc9be12108d6b16386c348255d9ff73081372bf90dc5d6d721de68aad"),
            ("cal_a", "retrieval_dev", "9e30396af5a7a3d066553e64e4cbbfcca6c37ee5ff1ae280b93fb66b2b702cc2"),
            ("cal_b", "cal_b", "e937ee891c7f1c8eec0bd4eedb72c9010af1ca09a319f0af618cb710fa3fe5e1"),
        ):
            with self.subTest(split=split):
                path = self.dir / f"{stem}.jsonl"
                write_jsonl(path, [dict(r, question_id=f"train:{i}") for i, r in enumerate(MINI_ROWS[:3])])
                self.events.clear()
                gc.generate_candidates(gc.load_input(split, path), split, FakeGenerator(self.events, self.plan4),
                                       schema_fn, str(self.dir / split), dict(META), seed_fn=self.seed_fn)
                gc.build_decision(self.dir / split / f"candidates_{split}.jsonl", path, schema_fn,
                                  self.dir / split / f"decision_{split}.jsonl")
                blob = b"".join((self.dir / split / f"{kind}_{split}.jsonl").read_bytes()
                                for kind in ("candidates", "decision", "gold_error", "too_long"))
                self.assertEqual(hashlib.sha256(blob).hexdigest(), sha)


class DecisionTest(Base):
    def make_candidates(self, plan, rows=None):
        self.run_gen(rows, plan=plan)
        return self.out / "candidates_cal_b.jsonl"

    def test_decision_rows(self):
        bad = dict(MINI_ROWS[2], SQL="SELECT nope FROM gold_broken")
        write_jsonl(self.cal_b, MINI_ROWS[:2] + [bad] + MINI_ROWS[3:])
        # sample 0 right, 1 the same right SQL again, 2 wrong, 3 empty
        cands = self.make_candidates(lambda q, idx: [self.gold.get(q, "SELECT 1"), self.gold.get(q, "SELECT 1"),
                                                     WRONG, ""][idx])
        counts = gc.build_decision(cands, self.cal_b, schema_fn, self.dir / "decision_cal_b.jsonl")
        dec = read_jsonl_lf(self.dir / "decision_cal_b.jsonl")
        self.assertEqual([(d["question_id"], d["sample_idx"], d["label"]) for d in dec],
                         [("cal_b:0", 0, 1), ("cal_b:0", 2, 0), ("cal_b:1", 0, 1), ("cal_b:1", 2, 0)])
        by_key = {(c["question_id"], c["sample_idx"]): c for c in read_jsonl_lf(cands)}
        for d in dec:
            self.assertEqual(tuple(d), gc.DECISION_FIELDS)
            self.assertEqual(d["label"], int(by_key[(d["question_id"], d["sample_idx"])]["exec_match"]))
            self.assertEqual(d["schema"], schema_fn(d))
            self.assertFalse({"SQL", "gold_sql"} & set(d))
        gc.check_rows("decision", dec)
        self.assertEqual((counts["n_duplicate_dropped"], counts["n_empty_sql_dropped"], counts["n_gold_error_dropped"]),
                         (2, 2, 1))
        self.assertEqual((counts["n_label_1"], counts["n_label_0"]), (2, 2))

    def test_no_decision_for_bird_dev(self):
        cand = {"question_id": "test:0", "db_id": "financial_mini", "split": "bird_dev", "generator_checkpoint": "c",
                "sample_idx": 0, "sql": "SELECT 1", "exec_ok": True, "exec_match": True, "seed": 42}
        write_jsonl(self.dir / "candidates_bird_dev.jsonl", [cand, dict(cand, sample_idx=1, sql=WRONG, exec_match=False)])
        with self.assertRaisesRegex(ValueError, "never built from bird_dev"):
            gc.build_decision(self.dir / "candidates_bird_dev.jsonl", self.cal_b, schema_fn, self.dir / "decision.jsonl")
        self.assertFalse((self.dir / "decision.jsonl").exists())

    def test_one_label_only_stops(self):
        cands = self.make_candidates(lambda q, idx: WRONG)
        with self.assertRaises(ValueError):
            gc.build_decision(cands, self.cal_b, schema_fn, self.dir / "decision_cal_b.jsonl")
        self.assertFalse((self.dir / "decision_cal_b.jsonl").exists())

    def test_check_rows_examples_from_contracts(self):
        gc.check_rows("arctic_filter", [{"question_id": "train:928", "db_id": "cs_semester", "reason": "empty",
                                         "gold_runtime_s": 0.000412, "n_rows": 0, "gold_runtime_rerun_s": None}])
        with self.assertRaises(ValueError):
            gc.check_rows("arctic_filter", [{"question_id": "cal_b:1", "db_id": "x", "reason": "slow",
                                             "gold_runtime_s": 5.0, "n_rows": None, "gold_runtime_rerun_s": None}])
        cand = {"question_id": "cal_b:0", "db_id": "computer_student", "split": "cal_b",
                "generator_checkpoint": "runs/m3-sft-jepa-seed42/train/sft_jepa_3b/checkpoint-838", "sample_idx": 0,
                "sql": "SELECT COUNT(*) FROM person", "exec_ok": True, "exec_match": False, "seed": 42}
        gc.check_rows("candidates", [cand], sources={"cal_b": ["computer_student"]}, k=1)
        self.assertEqual(gc.sample_seed(0, 0), cand["seed"], "CONTRACTS example matches the seed rule")
        with self.assertRaises(ValueError):
            gc.check_rows("candidates", [dict(cand, split="cal_a")], k=1)
        with self.assertRaises(ValueError):
            gc.check_rows("candidates", [cand], sources={"cal_b": ["other_db"]}, k=1)


class SubsetTest(unittest.TestCase):
    def test_triggered_rows(self):
        rows = [{"question_id": f"test:{i}", "db_id": "d", "SQL": "SELECT 1"} for i in range(4)]
        v0 = [{"question_id": f"test:{i}", "db_id": "d", "exec_ok": i in (0, 2), "ex": False} for i in (3, 2, 1, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            write_jsonl(path, v0)
            self.assertEqual(gc.triggered_rows(rows, path), [rows[1], rows[3]], "input order, not V0 file order")
            for bad in (v0[:3], v0 + v0[:1], [dict(v0[0], db_id="x")] + v0[1:], [dict(v0[0], ex=True)] + v0[1:],
                        [dict(v0[0], question_id="test:9")] + v0[1:], [dict(v0[0], exec_ok=None)] + v0[1:]):
                write_jsonl(path, bad)
                with self.assertRaises(ValueError):
                    gc.triggered_rows(rows, path)

    def test_train_subset_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train_filtered.jsonl"
            lines = [0, 2, 3, 7, 8, 11, 15, 20, 21, 30]
            write_jsonl(path, [{"question_id": f"train:{i}", "db_id": "d", "question": "q", "SQL": "SELECT 1"}
                               for i in lines])
            p = list(range(10))
            random.Random(42).shuffle(p)
            first = gc.train_subset_ids(path, 6)
            self.assertEqual(first, [f"train:{lines[j]}" for j in p[:6]])
            self.assertEqual(gc.train_subset_ids(path, 6), first, "same list every time")
            self.assertEqual(gc.train_subset_ids(path, 8)[:6], first, "a larger N extends a smaller one")
            with self.assertRaises(ValueError):
                gc.train_subset_ids(path, 11)

    def test_quc_formulas(self):
        self.assertEqual(gc.n_system1(1.0), 1500)
        self.assertEqual(gc.n_system1(9.0), 385)
        self.assertEqual(gc.n_system1(30.0), 300)


class CpuModeTest(Base):
    def test_cpu_mode_command(self):
        summary = gc.main(["--split", "cal_b", "--input", str(self.cal_b), "--checkpoint", "fake",
                           "--schema-mode", "full", "--k", "4", "--out-dir", str(self.out),
                           "--max-prompt-length", "2048", "--db-dir", DB_DIR, "--cpu-mode", "--limit", "3"])
        folder = self.out / "cpu_mode" / "limit_3"
        self.assertTrue(summary["cpu_mode"])
        self.assertEqual((summary["n_questions"], summary["n_candidates"]), (3, 12))
        self.assertEqual(json.loads((folder / "summary_cal_b.json").read_text("utf-8")), summary)
        self.assertEqual(len(summary["commit"]), 40)
        gc.check_rows("candidates", read_jsonl_lf(folder / "candidates_cal_b.jsonl"), k=4)
        self.assertTrue(list(folder.glob("launch-cal_b-*.json")))

    def test_sprime_file_needs_sprime_mode(self):
        """QA 05/12: --sprime-file with --schema-mode full was ignored without a word. Now the command
        stops before writing anything; sprime without the file stops too."""
        base = ["--split", "cal_b", "--input", str(self.cal_b), "--checkpoint", "fake", "--k", "4",
                "--out-dir", str(self.out), "--max-prompt-length", "2048", "--db-dir", DB_DIR, "--cpu-mode"]
        sprime = self.dir / "s_prime_cal_b.jsonl"
        sprime.write_bytes(b"")
        with self.assertRaises(SystemExit) as cm:
            gc.main(base + ["--schema-mode", "full", "--sprime-file", str(sprime)])
        self.assertIn("--schema-mode sprime", str(cm.exception))
        with self.assertRaises(SystemExit):
            gc.main(base + ["--schema-mode", "sprime"])
        self.assertFalse(self.out.exists() and any(self.out.iterdir()))

    def test_triggered_by_only_on_bird_dev(self):
        with self.assertRaisesRegex(SystemExit, "--triggered-by is only allowed with --split bird_dev"):
            gc.main(["--split", "cal_b", "--input", str(self.cal_b), "--checkpoint", "fake", "--schema-mode", "full",
                     "--out-dir", str(self.out), "--max-prompt-length", "2048", "--db-dir", DB_DIR, "--cpu-mode",
                     "--triggered-by", str(self.cal_b)])
        self.assertFalse(self.out.exists())

    def test_ids_file(self):
        ids = self.dir / "ids.txt"
        ids.write_bytes(b"cal_b:4\ncal_b:1\n")
        self.assertEqual(gc.read_ids_file(ids), ["cal_b:4", "cal_b:1"])
        self.assertEqual([r["question_id"] for r in gc.load_input("cal_b", self.cal_b, gc.read_ids_file(ids))],
                         ["cal_b:4", "cal_b:1"])
        ids.write_bytes(b"cal_b:4\n\ncal_b:1\n")
        with self.assertRaises(ValueError):
            gc.read_ids_file(ids)


try:
    import torch
except ImportError:  # the real-generator test needs torch; everything above does not
    torch = None


class TinyTokenizer:
    pad_token_id, eos_token_id = 0, 1

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, return_tensors="pt", add_special_tokens=True):
        self.prompts.append(prompt)
        return {"input_ids": torch.ones(1, len(prompt.split()), dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        return f"<think></think><answer>SELECT {int(ids[0])}</answer>"


class TinyModel:
    """Writes SELECT <random number>: the number comes from torch's RNG, so it follows the seed."""
    device = "cpu"

    def __init__(self):
        self.kwargs = []

    def eval(self):
        return self

    def generate(self, input_ids, **kw):
        from types import SimpleNamespace
        self.kwargs.append(kw)
        token = torch.randint(2, 10 ** 6, (1, 1))
        return SimpleNamespace(sequences=torch.cat([input_ids, token], 1), scores=(torch.zeros(1, 3),))

    def compute_transition_scores(self, sequences, scores, normalize_logits=True):
        return torch.zeros(1, 1)


@unittest.skipIf(torch is None, "needs torch")
class RealGeneratorTest(Base):
    def run_real(self, out, max_prompt_length=4096):
        from src.evaluation.candidate_generator import CandidateGenerator
        tok, model = TinyTokenizer(), TinyModel()
        gen = CandidateGenerator(model, tok, max_prompt_length=max_prompt_length, prompt_format="v2")
        summary = gc.generate_candidates(self.rows(), "cal_b", gen, schema_fn, str(out), dict(META))
        return summary, tok, model

    def test_seeded_sampling_through_candidate_generator(self):
        _, tok, model = self.run_real(self.dir / "a")
        self.run_real(self.dir / "b")
        a = read_jsonl_lf(self.dir / "a" / "candidates_cal_b.jsonl")
        b = read_jsonl_lf(self.dir / "b" / "candidates_cal_b.jsonl")
        self.assertEqual([c["sql"] for c in a], [c["sql"] for c in b], "same seeds, same samples (U5)")
        self.assertEqual(len({c["sql"] for c in a}), 12, "a new seed before every sample")
        self.assertEqual(len(model.kwargs), 12)
        kw = model.kwargs[0]
        self.assertEqual((kw["do_sample"], kw["temperature"], kw["top_p"], kw["top_k"], kw["repetition_penalty"],
                          kw["num_return_sequences"]), (True, 0.7, 0.9, 50, 1.0, 1), "QUC s5, U5")
        self.assertIn("<evidence>", tok.prompts[0], "prompt v2")
        self.assertNotIn(MINI_ROWS[0]["SQL"], tok.prompts[0])

    def test_too_long_through_candidate_generator(self):
        summary, _, model = self.run_real(self.dir / "c", max_prompt_length=5)
        self.assertEqual((summary["n_too_long"], summary["n_candidates"]), (3, 0))
        self.assertEqual(model.kwargs, [])


if __name__ == "__main__":
    unittest.main()
