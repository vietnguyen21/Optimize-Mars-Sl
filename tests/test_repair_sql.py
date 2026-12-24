"""SQL repair kill test (T87): synthetic cal-A rows, tiny SQLite databases, fake generator."""
import contextlib
import importlib.util
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_RESOURCE = importlib.util.find_spec("resource") is not None
if HAS_RESOURCE:  # src.evaluation.metrics needs it (Unix)
    from scripts import repair_sql as rs
    from src.common.schemas import SQLCandidate
    from src.evaluation.candidate_generator import PromptTooLongError
    from src.evaluation.generator_only import sha256_file
    from src.training.runtime import build_prompt

HAS_SQLGLOT = importlib.util.find_spec("sqlglot") is not None
SENTINEL = "GOLD_SENTINEL"
GOLD = f"SELECT name FROM customer WHERE id = 1 /* {SENTINEL}"  # + " <line> */"
RIGHT, WRONG, FAILS = "SELECT 'An'", "SELECT 'Binh'", "SELECT nope FROM customer"
CHECKPOINT = "runs/m3-sft-jepa-seed42/train/sft_jepa_3b/checkpoint-838"
DDL = """CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, buyer INTEGER REFERENCES customer(id), total REAL, note TEXT);
CREATE TABLE payment (payment_id INTEGER PRIMARY KEY, paid_for INTEGER REFERENCES orders(order_id), method TEXT,
                      note TEXT);
CREATE TABLE island (place TEXT);
CREATE TABLE transfer (sender INTEGER REFERENCES customer(id), receiver INTEGER REFERENCES customer(id), fee REAL);
INSERT INTO customer VALUES (1, 'An'), (2, 'Binh');
INSERT INTO orders VALUES (10, 1, 5.0, 'x'), (11, 2, 7.0, 'y');
INSERT INTO payment VALUES (100, 10, 'cash', 'p'), (101, 11, 'card', 'q');"""
TABLES = ["customer", "orders", "payment", "island", "transfer"]
# (first sample, second sample, V1 sample_idx); samples 2 and 3 repeat the second.
QUESTIONS = [(RIGHT, RIGHT, 0), (FAILS, RIGHT, 1), (FAILS, WRONG, 1), (FAILS, FAILS, None)]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


class FakeGenerator:
    """Answers per arm (repair = temperature 0); keeps the full prompt v2 text of every call."""

    def __init__(self, repair=RIGHT, control=WRONG, max_chars=10**6, stop_after=None):
        self.answers, self.max_chars, self.stop_after = {"repair": repair, "control": control}, max_chars, stop_after
        self.prompts, self.inputs = [], []

    def generate(self, inp, num_candidates=None, gold_sql=None):
        assert gold_sql is None and num_candidates == 1
        if self.stop_after is not None and len(self.inputs) == self.stop_after:
            raise KeyboardInterrupt  # a disconnect in the middle of the run
        prompt = build_prompt(inp.question, inp.sub_schema.ddl_statements, inp.evidence)
        self.prompts.append(prompt)
        self.inputs.append(inp)
        if len(prompt) > self.max_chars:
            raise PromptTooLongError("too long")
        return [SQLCandidate(candidate_id=0, sql=self.answers["repair" if inp.temperature == 0 else "control"])]


@unittest.skipUnless(HAS_RESOURCE, "src.evaluation needs resource (Unix)")
class RunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for db in ("db1", "db2"):
            with contextlib.closing(sqlite3.connect(self.root / f"{db}.sqlite")) as conn:
                conn.executescript(DDL)
        self.paths = {"data": self.root / "retrieval_dev.jsonl", "candidates": self.root / "candidates_cal_a.jsonl",
                      "v1_predictions": self.root / "v1.jsonl", "sprime_file": self.root / "s_prime.jsonl"}
        self.write_inputs()
        self.patch(GATE_QUESTIONS=3, GATE_V1_RIGHT=1)
        if not HAS_SQLGLOT:
            self.patch(column_fix=lambda sql, db_path, tables: "")

    def patch(self, **values):
        p = patch.multiple(rs, **values)
        p.start()
        self.addCleanup(p.stop)

    def write_inputs(self, split="cal_a"):
        data, cands, v1, sprime = [], [], [], []
        for i, (first, second, chosen) in enumerate(QUESTIONS):
            qid, db = f"retrieval_dev:{i}", "db1" if i < 3 else "db2"
            data.append({"db_id": db, "question": f"Question {i}?", "evidence": f"hint {i}",
                         "SQL": f"{GOLD} {i} */"})
            sqls = [first, second, second, second]
            for k, sql in enumerate(sqls):
                cands.append({"question_id": qid, "db_id": db, "split": split, "generator_checkpoint": CHECKPOINT,
                              "sample_idx": k, "sql": sql, "exec_ok": sql != FAILS, "exec_match": sql == RIGHT,
                              "seed": 42 + 1000 * i + k})
            v1.append({"question_id": qid, "db_id": db, "sample_idx": chosen,
                       "ex": chosen is not None and sqls[chosen] == RIGHT})
            sprime.append({"question_id": qid, "db_id": db, "tables": ["customer", "orders"]})
        for name, rows in zip(("data", "candidates", "v1_predictions", "sprime_file"), (data, cands, v1, sprime)):
            write_jsonl(self.paths[name], rows)
        self.patch(INPUT_SHA256={name: sha256_file(path) for name, path in self.paths.items()})

    def run_main(self, generator=None, **paths):
        paths = {**self.paths, **paths}
        argv = ["--cpu-mode", "--out-dir", str(self.root / "run"), "--db-dir", str(self.root)]
        for name, path in paths.items():
            argv += ["--" + name.replace("_", "-"), str(path)]
        generator = generator or FakeGenerator()
        with patch.object(rs, "CpuModeGenerator", lambda: generator), \
                patch.object(rs, "code_provenance", lambda: self.provenance), \
                contextlib.redirect_stdout(io.StringIO()):
            return rs.main(argv)

    provenance = {"commit": "a" * 40, "dirty": False, "code_hash": "b" * 64}

    def out(self, name):
        return self.root / "run" / "cpu_mode" / name

    def test_arms_and_fallback(self):
        report = self.run_main(FakeGenerator(repair=RIGHT, control=FAILS))
        self.assertEqual((report["n"], report["v1_right"]), (3, 1))
        repair, control = report["arms"]["repair"], report["arms"]["control"]
        self.assertEqual([repair[k] for k in ("right", "executes", "right_of_executing", "gained", "lost")],
                         [3, 3, 3, 2, 0])
        # A new SQL that does not run keeps the V1 answer.
        self.assertEqual([control[k] for k in ("right", "executes", "right_of_executing", "gained", "lost")],
                         [1, 0, 0, 0, 0])
        self.assertEqual({db: d["right"] - d["v1_right"] for db, d in repair["per_db"].items()}, {"db1": 1, "db2": 1})
        self.assertEqual(report["conditions"][1]["value"], 2)
        self.assertEqual(report["decision"], "NO-GO")
        text = self.out("report_repair.txt").read_text("utf-8")
        self.assertIn("CPU MODE", text)
        self.assertIn("Decision: NO-GO", text)
        self.assertIn("NOT met", text)

    def test_executing_wrong_sql_replaces_v1(self):
        report = self.run_main(FakeGenerator(repair=WRONG))
        self.assertEqual([report["arms"]["repair"][k] for k in ("right", "gained", "lost")], [0, 0, 1])
        self.assertEqual(report["conditions"][1]["value"], 0)  # db1 loses, db2 is a tie

    def test_decision_uses_control_and_net_gain(self):
        class Mixed(FakeGenerator):
            def generate(self, inp, **kw):
                self.answers["repair"] = WRONG if "Question 1?" in inp.question else RIGHT
                return super().generate(inp, **kw)

        with patch.object(rs, "column_fix", lambda sql, db_path, tables: ""):
            report = self.run_main(Mixed(control=RIGHT))
        self.assertEqual([report["arms"][arm]["right"] for arm in rs.ARMS], [2, 3, 1])
        self.assertIn("control right (3)", report["conditions"][2]["condition"])
        db1 = report["arms"]["repair"]["per_db"]["db1"]
        self.assertEqual((db1["gained"], db1["lost"]), (1, 1))
        self.assertEqual(report["conditions"][1]["value"], 1)  # only db2 has a net gain

    def test_gate(self):
        generator = FakeGenerator()
        for gate in ({"GATE_QUESTIONS": 4}, {"GATE_V1_RIGHT": 2}):
            with self.subTest(gate), patch.multiple(rs, **gate), self.assertRaisesRegex(SystemExit, "Gate"):
                self.run_main(generator)
        with patch.dict(rs.INPUT_SHA256, candidates="0" * 64), self.assertRaisesRegex(SystemExit, "sha256"):
            self.run_main(generator)
        with contextlib.closing(sqlite3.connect(self.root / "db2.sqlite")) as conn:
            conn.execute("ALTER TABLE customer ADD COLUMN nope TEXT")  # another database than the frozen run
            conn.commit()
        with self.assertRaisesRegex(SystemExit, "executes"):
            self.run_main(generator)
        self.assertEqual(generator.inputs, [])

    def test_real_gate_constants(self):
        self.doCleanups()
        self.assertEqual((rs.MAX_PROMPT_LENGTH, rs.MAX_NEW_TOKENS), (2048, 256))  # the frozen run
        self.assertEqual((rs.GATE_QUESTIONS, rs.GATE_V1_RIGHT, rs.MIN_RIGHT, rs.MIN_GAIN_DBS), (101, 34, 48, 3))
        self.assertTrue(rs.INPUT_SHA256["candidates"].startswith("f14c3e8f"))
        self.assertTrue(rs.INPUT_SHA256["candidates"].endswith("7269"))

    def test_gold_reaches_neither_prompt_nor_generator(self):
        generator, seen = FakeGenerator(), []
        real = rs.make_sprime_schema_fn

        def recording(tables, db_dir):
            schema_fn = real(tables, db_dir)
            return lambda row, qid: seen.append(dict(row)) or schema_fn(row, qid)

        with patch.object(rs, "make_sprime_schema_fn", recording):
            self.run_main(generator)
        self.assertEqual((len(generator.prompts), len(seen)), (6, 3))
        self.assertNotIn(SENTINEL, repr((generator.prompts, [i.to_dict() for i in generator.inputs], seen)))
        self.assertNotIn(SENTINEL, repr(rs.load_failed(self.paths)))
        self.assertNotIn(SENTINEL, self.out("generations.partial.jsonl").read_text("utf-8"))
        self.assertFalse({"SQL", "ex", "exec_match"} & {key for row in seen for key in row})

    def test_gold_is_read_after_the_last_generation(self):
        generator, runs = FakeGenerator(), []
        real = rs.execute_query_safely

        def recording(sql, *args):
            runs.append((SENTINEL in sql, len(generator.inputs)))
            return real(sql, *args)

        with patch.object(rs, "execute_query_safely", recording):
            self.run_main(generator)
        self.assertEqual({n for is_gold, n in runs if is_gold}, {6})

    def test_prompts(self):
        generator = FakeGenerator()
        self.run_main(generator)
        repair, control = generator.prompts[:2]
        for part in ("Question 1?", "<evidence>hint 1</evidence>", "CREATE TABLE customer", "CREATE TABLE orders",
                     f"Query: {FAILS}", "Error: no such column: nope"):
            self.assertIn(part, repair)
        self.assertNotIn("CREATE TABLE payment", repair)  # outside S'
        self.assertIn("<question>Question 1?</question>", control)
        self.assertNotIn("Error:", control)
        self.assertEqual([i.temperature for i in generator.inputs[:2]], [0.0, 0.7])
        self.assertEqual([(i.top_p, i.top_k) for i in generator.inputs[1::2]], [(0.9, 50)] * 3)

    def test_control_seed_is_new(self):
        items, _, _ = rs.load_failed(self.paths)
        self.assertEqual([i["control_seed"] for i in items], [1046, 2046, 3046])
        stored = {json.loads(line)["seed"] for line in self.paths["candidates"].read_text("utf-8").splitlines()}
        self.assertFalse(stored & {i["control_seed"] for i in items})
        rs.add_errors(items, str(self.root))
        seeds = []
        rs.generate(items, FakeGenerator, lambda row: "", self.root / "direct", {}, seeds.append)
        self.assertEqual(seeds, [42, 1046, 42, 2046, 42, 3046])

    def test_overlength_keeps_v1_and_is_counted(self):
        first = FakeGenerator()
        self.run_main(first)
        limit = max(len(p) for p in first.prompts[1::2])  # every control prompt fits, no repair prompt does
        self.out("..").resolve().rename(self.root / "earlier")
        generator = FakeGenerator(max_chars=limit)
        report = self.run_main(generator)
        self.assertEqual(report["overlength"], {"repair": 3, "control": 0})
        self.assertEqual((report["arms"]["repair"]["right"], report["arms"]["repair"]["executes"]), (1, 0))
        self.assertIn("overlength 3", self.out("report_repair.txt").read_text("utf-8"))

    def test_resume(self):
        first = FakeGenerator(stop_after=3)
        with self.assertRaises(KeyboardInterrupt):
            self.run_main(first)
        self.assertFalse(self.out("report_repair.json").exists())
        partial = self.out("generations.partial.jsonl")
        with open(partial, "ab") as f:
            f.write(b'{"question_id": "retrieval_dev:2", "ar')  # torn last line
        second = FakeGenerator()
        report = self.run_main(second)
        self.assertEqual((len(first.inputs), len(second.inputs)), (3, 3))
        self.assertEqual(len(partial.read_text("utf-8").splitlines()), 6)
        self.assertEqual(report["arms"]["repair"]["right"], 3)
        before = self.out("report_repair.json").read_bytes()
        with self.assertRaisesRegex(SystemExit, "finished"):
            self.run_main(FakeGenerator())
        self.assertEqual(self.out("report_repair.json").read_bytes(), before)

    def test_resume_refuses_changed_code_or_settings(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_main(FakeGenerator(stop_after=1))
        generator = FakeGenerator()
        with patch.object(self, "provenance", dict(self.provenance, code_hash="c" * 64)), \
                self.assertRaisesRegex(SystemExit, "differs"):
            self.run_main(generator)
        with patch.object(rs, "REPAIR_PROMPT", rs.REPAIR_PROMPT + " "), self.assertRaisesRegex(SystemExit, "differs"):
            self.run_main(generator)
        self.assertEqual(generator.inputs, [])
        self.run_main(generator)
        self.assertEqual(len(generator.inputs), 5)

    def test_scoring_alone_needs_no_model(self):
        with patch.object(rs, "score", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_main()
        with patch.object(rs, "generation_input", side_effect=AssertionError("generated again")), \
                patch.object(rs, "open", side_effect=AssertionError("partial file reopened"), create=True):
            self.assertEqual(self.run_main()["arms"]["repair"]["right"], 3)

    def test_failed_gold_stops_then_rerun_finishes(self):
        real = rs.execute_query_safely
        for failing in ([1], [2], [1, 2]):  # V1 is right on question 1 and wrong on question 2
            def gold_fails(sql, *args):
                if any(sql == f"{GOLD} {i} */" for i in failing):
                    return False, "interrupted"
                return real(sql, *args)

            with self.subTest(failing), patch.object(rs, "execute_query_safely", gold_fails):
                with self.assertRaises(SystemExit) as stop:
                    self.run_main()
                self.assertEqual(str(stop.exception).splitlines()[1:],
                                 [f"retrieval_dev:{i}: interrupted" for i in failing])
                self.assertFalse(list(self.out("").glob("report_repair.*")))
        generator = FakeGenerator()
        self.assertEqual(self.run_main(generator)["arms"]["repair"]["right"], 3)
        self.assertEqual(generator.inputs, [])

    def test_stop_between_the_two_report_files(self):
        real = rs.write_new

        def stop_at_json(path, text):
            if path.name == "report_repair.json":
                raise KeyboardInterrupt
            real(path, text)

        with patch.object(rs, "write_new", stop_at_json), self.assertRaises(KeyboardInterrupt):
            self.run_main()
        self.assertTrue(self.out("report_repair.txt").exists())
        generator = FakeGenerator()
        self.run_main(generator)
        self.assertEqual(generator.inputs, [])
        before = [self.out(f"report_repair.{ext}").read_bytes() for ext in ("json", "txt")]
        with self.assertRaisesRegex(SystemExit, "finished"):
            self.run_main()
        self.assertEqual([self.out(f"report_repair.{ext}").read_bytes() for ext in ("json", "txt")], before)

    def test_other_splits_refused(self):
        for name in ("cal_b.jsonl", "test.jsonl", "train.jsonl"):
            other = self.root / name
            other.write_bytes(self.paths["data"].read_bytes())
            with self.subTest(name), patch.object(rs, "sha256_file", side_effect=AssertionError("file opened")), \
                    self.assertRaisesRegex(SystemExit, "Only cal-A"):
                self.run_main(data=other)
        for split in ("cal_b", "bird_dev"):
            self.write_inputs(split)
            with self.subTest(split), self.assertRaisesRegex(ValueError, "expected split='cal_a'"):
                self.run_main()

    def test_v1_scored_differently_stops(self):
        rows = [json.loads(line) for line in self.paths["v1_predictions"].read_text("utf-8").splitlines()]
        rows[1]["ex"], rows[2]["ex"] = False, True  # the count of the gate stays the same
        write_jsonl(self.paths["v1_predictions"], rows)
        self.patch(INPUT_SHA256={name: sha256_file(path) for name, path in self.paths.items()})
        with self.assertRaisesRegex(SystemExit, "V1 scores differently"):
            self.run_main()
        self.assertFalse(self.out("report_repair.json").exists())

    def test_checkpoint_must_be_the_stored_one(self):
        argv = ["--out-dir", str(self.root / "run"), "--db-dir", str(self.root), "--checkpoint", "runs/other"]
        for name, path in self.paths.items():
            argv += ["--" + name.replace("_", "-"), str(path)]
        with self.assertRaisesRegex(SystemExit, "checkpoint-838"):
            rs.main(argv)

    def test_go_rule(self):
        self.assertEqual(rs.decide(48, 3, 47)["decision"], "GO")
        for case in ((47, 4, 0), (48, 2, 47), (48, 3, 48), (60, 4, 61)):
            with self.subTest(case):
                self.assertEqual(rs.decide(*case)["decision"], "NO-GO")
        self.assertEqual([c["met"] for c in rs.decide(48, 2, 48)["conditions"]], [True, False, False])


@unittest.skipUnless(HAS_RESOURCE, "src.evaluation needs resource (Unix)")
class ColumnFixTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / "db1.sqlite")
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.executescript(DDL)
        self.graph = rs.SchemaGraphBuilder.build_from_sqlite(self.db, infer_implicit_fks=False)

    def plan(self, scope, qualifier, column, tables=TABLES):
        return rs.plan_column_fix(self.graph, tables, scope, qualifier, column)

    def test_plan_unique(self):
        self.assertEqual(self.plan([("T1", "customer")], "T1", "TOTAL"), ("orders", [("orders", "T1", "id", "buyer")]))
        self.assertEqual(self.plan([("customer", "customer")], "", "method"),
                         ("payment", [("orders", "customer", "id", "buyer"),
                                      ("payment", "orders", "order_id", "paid_for")]))
        # The right table is already in the query: only the alias changes.
        self.assertEqual(self.plan([("T1", "customer"), ("T2", "orders")], "T1", "total"), ("T2", []))

    def test_plan_none(self):
        customer = [("T1", "customer")]
        self.assertIsNone(self.plan(customer, "T1", "note"))  # orders and payment
        self.assertIsNone(self.plan(customer, "T1", "place"))  # no path to island
        self.assertIsNone(self.plan(customer, "T1", "fee"))  # two foreign keys to transfer
        self.assertIsNone(self.plan(customer, "T1", "unknown"))
        self.assertIsNone(self.plan(customer, "T9", "total"))
        self.assertIsNone(self.plan(customer, "T1", "total", tables=["customer"]))  # outside S'
        self.assertIsNone(self.plan([("a", "customer"), ("b", "orders"), ("c", "orders")], "a", "total"))

    @unittest.skipUnless(HAS_SQLGLOT, "sqlglot unavailable")
    def test_rewritten_sql(self):
        fix = lambda sql, tables=TABLES[:3]: rs.column_fix(sql, self.db, tables)  # noqa: E731
        run = lambda sql: rs.execute_query_safely(sql, self.db)  # noqa: E731
        self.assertEqual(run(fix("SELECT T1.total FROM customer AS T1 WHERE T1.name = 'An'")), (True, [(5.0,)]))
        self.assertEqual(run(fix("SELECT method FROM customer WHERE name = 'Binh'")), (True, [("card",)]))
        # Two unknown columns, the second in the table joined for the first.
        self.assertEqual(run(fix("SELECT T1.total, T1.order_id FROM customer AS T1 WHERE T1.id = 2")),
                         (True, [(7.0, 11)]))
        self.assertEqual(run(fix("SELECT name FROM customer WHERE id IN (SELECT T1.buyer FROM payment AS T1 "
                                 "WHERE T1.method = 'cash')")), (True, [("An",)]))
        for sql in ("SELECT T1.note FROM customer AS T1", "SELECT place FROM customer", "SELECT FROM", "",
                    "SELECT x FROM missing"):
            with self.subTest(sql):
                self.assertEqual(fix(sql), "")


if __name__ == "__main__":
    unittest.main()
