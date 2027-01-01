"""Offline CPU tests of the Spider files, splits and scorer (T105). Synthetic rows and databases only."""
import contextlib
import hashlib
import io
import json
import sqlite3
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_spider as prep

TEST_ROWS = [("zoo", "How many animals?\u2028Ünï", "SELECT count(*) FROM animal"),
             ("farm", "Names of the cows", "SELECT \tname FROM cow"),
             ("zoo", "All animal names", "SELECT name FROM animal")]
DEV_ROWS = [("sea", "How many fish?", "SELECT count(*) FROM fish"), ("sky", "Birds", "SELECT name FROM bird"),
            ("sea", "Names of fish", "SELECT name FROM fish")]
TABLES = {"zoo": "animal", "farm": "cow", "sea": "fish", "sky": "bird", "unused": "spare"}


def make_database(path: Path, script: str) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(script)
    connection.close()


def make_archive(root: Path) -> Path:
    """A zip with the layout of spider_data.zip, resource forks and stray files included."""
    target = root / "spider_data.zip"
    rows = {name: [dict(db_id=d, question=q, query=s, query_toks=[]) for d, q, s in source]
            for name, source in (("test", TEST_ROWS), ("dev", DEV_ROWS))}
    with zipfile.ZipFile(target, "w") as archive:
        for name, content in rows.items():
            archive.writestr(f"spider_data/{name}.json", json.dumps(content))
        archive.writestr("spider_data/test_gold.sql", "".join(
            f"{s.replace(chr(9), '')}\t{d}\n" for d, _, s in TEST_ROWS))
        for db_id, table in TABLES.items():
            folder = "database" if db_id in ("sea", "sky") else "test_database"
            make_database(root / "one.sqlite", f"CREATE TABLE {table}(id INTEGER, name TEXT);"
                                               f"INSERT INTO {table} VALUES (1, 'a'), (2, 'b');")
            archive.write(root / "one.sqlite", f"spider_data/{folder}/{db_id}/{db_id}.sqlite")
            (root / "one.sqlite").unlink()
            archive.writestr(f"spider_data/{folder}/{db_id}/schema.sql", "-- not needed")
            archive.writestr(f"__MACOSX/spider_data/{folder}/{db_id}/._{db_id}.sqlite", "junk")
    return target


def expected_file(rows) -> bytes:
    return "".join(json.dumps(dict(db_id=d, question=q, evidence="", SQL=s), ensure_ascii=False) + "\n"
                   for d, q, s in rows).encode("utf-8")


class SpiderCase(unittest.TestCase):
    """A prepared synthetic archive whose hashes replace the pinned ones."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.zip = make_archive(self.root)
        self.data, self.db = self.root / "data", self.root / "db"
        pins = {"spider_test": (3, 2, hashlib.sha256(expected_file(TEST_ROWS)).hexdigest()),
                "spider_smoke": (2, 2, hashlib.sha256(expected_file(DEV_ROWS[:2])).hexdigest())}
        for patcher in (patch.object(prep, "ZIP_SHA256", prep.sha256_file(self.zip)),
                        patch.dict(prep.SPIDER_SPLITS, pins)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.manifest = prep.prepare(self.zip, self.data, self.db)


class EvaluationCase(SpiderCase):
    @classmethod
    def setUpClass(cls):
        # Same stub as tests/test_screens.py: src.evaluation imports the POSIX-only resource module.
        try:
            import resource  # noqa: F401
        except ImportError:
            sys.modules["resource"] = types.ModuleType("resource")
            cls.addClassCleanup(cls._unload)
        from scripts import eval_generator_only, score_spider
        cls.script, cls.scorer = eval_generator_only, score_spider

    @staticmethod
    def _unload():
        for name in [n for n in sys.modules if n in ("resource", "scripts.eval_generator_only", "scripts.score_spider")
                     or n.split(".")[:2] == ["src", "evaluation"]]:
            del sys.modules[name]
        import scripts
        for name in ("eval_generator_only", "score_spider"):  # Else the next `from scripts import` finds the old module.
            vars(scripts).pop(name, None)


class TestPrepare(SpiderCase):
    def test_files_rows_databases_and_manifest(self):
        self.assertEqual((self.data / "spider_test.jsonl").read_bytes(), expected_file(TEST_ROWS))
        self.assertEqual((self.data / "spider_smoke.jsonl").read_bytes(), expected_file(DEV_ROWS[:2]))
        self.assertEqual(sorted(p.name for p in self.db.iterdir()),
                         ["farm.sqlite", "sea.sqlite", "sky.sqlite", "zoo.sqlite"])
        entry = self.manifest["files"]["spider_test.jsonl"]
        self.assertEqual((entry["rows"], entry["databases"], entry["db_ids"]), (3, 2, ["farm", "zoo"]))
        self.assertEqual(self.manifest["differs_from_test_gold_sql"], [
            {"index": 1, "db_id": "farm", "test_json": "SELECT \tname FROM cow",
             "test_gold_sql": "SELECT name FROM cow", "test_gold_db_id": "farm"}])

    def test_two_builds_are_identical(self):
        again = self.root / "again"
        prep.prepare(self.zip, again, self.db)
        for path in self.data.iterdir():
            self.assertEqual(path.read_bytes(), (again / path.name).read_bytes())
            self.assertNotIn(b"\r", path.read_bytes())

    def test_refusals(self):
        with patch.object(prep, "ZIP_SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "sha256"):
            prep.prepare(self.zip, self.root / "new", self.root / "new_db")
        self.assertFalse((self.root / "new").exists())
        (self.db / "a_bird_database.sqlite").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "not part of these files"):
            prep.prepare(self.zip, self.root / "new", self.db)
        with self.assertRaisesRegex(ValueError, "1 lines"):
            prep.gold_differences([{}, {}], "SELECT 1\tzoo\n")


class TestSplits(EvaluationCase):
    def setUp(self):
        super().setUp()
        self.train = self.root / "train.jsonl"
        self.train.write_text(json.dumps(dict(db_id="other", question="Something else")) + "\n")

    def run_split(self, split, *extra, train=True, db_dir=None):
        self.seen = []

        def generate(*received):
            self.seen.append(received)
            return {"sql": "SELECT 1", "tokens_in": 1, "tokens_out": 1, "overlength": False}
        argv = ["--run-dir", str(self.root / "run"), "--baseline", "b1", "--split", split, "--schema-mode", "sprime",
                "--sprime-file", str(self.root / f"s_{split}.jsonl"), "--data-dir", str(self.data),
                *(["--train-data", str(self.train)] if train else []),
                *(["--db-dir", str(db_dir or self.db)] if db_dir != "default" else []), *extra]
        rows = TEST_ROWS if split == "spider_test" else DEV_ROWS[:2]
        (self.root / f"s_{split}.jsonl").write_text("".join(json.dumps(
            dict(question_id=f"{split}:{i}", db_id=row[0], tables=[TABLES[row[0]]])) + "\n" for i, row in enumerate(rows)))
        with contextlib.redirect_stdout(io.StringIO()):
            return self.script.run_eval_generator_only(self.script.parse_args(argv), generate_fn=generate)

    def test_generator_receives_question_schema_and_empty_evidence_only(self):
        metrics = self.run_split("spider_test")
        self.assertEqual((metrics["split"], metrics["n"]), ("spider_test", 3))
        self.assertEqual(self.seen, [
            (question, f"CREATE TABLE {TABLES[db_id]}(id INTEGER, name TEXT);", "") for db_id, question, _ in TEST_ROWS])
        self.assertNotIn("SELECT", repr(self.seen))  # Every gold query starts with it.
        out = self.root / "run" / "spider_test" / "sprime"
        self.assertEqual(json.loads((out / "meta.json").read_text("utf-8"))["spider_test_sha256"],
                         prep.SPIDER_SPLITS["spider_test"][2])

    def test_smoke_and_test_use_different_folders(self):
        self.run_split("spider_smoke")
        self.run_split("spider_smoke", "--limit", "1")
        self.run_split("spider_test")
        found = {p.relative_to(self.root / "run").as_posix(): len(p.read_bytes().splitlines())
                 for p in (self.root / "run").rglob("predictions.jsonl")}
        self.assertEqual(found, {"spider_smoke/sprime/predictions.jsonl": 2, "smoke_limit/sprime/predictions.jsonl": 1,
                                 "spider_test/sprime/predictions.jsonl": 3})

    def refused(self, error, text, *args, **kwargs):
        with self.assertRaisesRegex(error, text):
            self.run_split(*args, **kwargs)
        self.assertEqual(self.seen, [])

    def test_gates_refuse(self):
        self.refused(SystemExit, "--limit is forbidden", "spider_test", "--limit", "1")
        self.refused(SystemExit, "--limit is forbidden", "spider_test", "--limit", "0")
        for split in prep.SPIDER_SPLITS:
            with self.subTest(split=split):
                self.refused(SystemExit, "--train-data is required", split, train=False)
                self.refused(SystemExit, "not the BIRD folder", split, db_dir="default")
                with patch.object(self.script, "LOCAL_DB_DIR", str(self.db)):
                    self.refused(SystemExit, "not the BIRD folder", split, db_dir=self.db / ".." / "db")
        self.assertFalse((self.root / "run").exists())
        self.train.write_text(json.dumps(dict(db_id="other", question="all  ANIMAL names")) + "\n")
        self.refused(ValueError, "overlap", "spider_test")

    def test_wrong_file_is_refused(self):
        path = self.data / "spider_test.jsonl"
        good = path.read_bytes()
        rows, databases, _ = prep.SPIDER_SPLITS["spider_test"]
        cut, other = good[:good.rindex(b"\n", 0, -1) + 1], good.replace(b'"farm"', b'"zoo"')
        for content, pin in ((good + b"", (rows, databases, "0" * 64)),
                             (good.replace(b"cows", b"Cows"), prep.SPIDER_SPLITS["spider_test"]),
                             (cut, (rows, databases, hashlib.sha256(cut).hexdigest())),
                             (other, (rows, databases, hashlib.sha256(other).hexdigest()))):
            path.write_bytes(content)
            with patch.dict(prep.SPIDER_SPLITS, spider_test=pin):
                self.refused(ValueError, "not the pinned spider_test file", "spider_test")


class TestScorer(EvaluationCase):
    def setUp(self):
        super().setUp()
        self.path = self.root / "case.sqlite"
        make_database(self.path, """
            CREATE TABLE t(a, b); INSERT INTO t VALUES (1, 'x'), (2, 'y'), (2, 'y');
            CREATE TABLE swap(a, b); INSERT INTO swap VALUES (1, 2), (3, 4);
            CREATE TABLE wide(a, b, c, d); INSERT INTO wide VALUES (1, 1, 2, 3), (1, 1, 3, 2);
            CREATE TABLE raw(s TEXT); INSERT INTO raw VALUES (CAST(x'61ff' AS TEXT));""")

    def rules(self, pred, gold):
        found = self.scorer.score_prediction(pred, gold, self.scorer.run_gold(gold, self.path), self.path)
        return tuple(found[rule] for rule in self.scorer.RULES)

    def test_cases_that_separate_the_rules(self):
        cases = {  # name: (prediction, gold, (ex, exec_eval, mars_row))
            "same": ("SELECT a FROM t", "SELECT a FROM t", (True, True, True)),
            "column order": ("SELECT b, a FROM t", "SELECT a, b FROM t", (False, True, True)),
            "column order, four columns": ("SELECT d, a, c, b FROM wide", "SELECT * FROM wide", (False, True, True)),
            "one row turned": ("SELECT b, a FROM swap WHERE a = 1 UNION ALL SELECT a, b FROM swap WHERE a = 3",
                               "SELECT a, b FROM swap", (False, False, True)),
            "duplicates": ("SELECT a FROM t GROUP BY a", "SELECT a FROM t", (True, False, True)),
            "distinct": ("SELECT DISTINCT a FROM t", "SELECT a FROM t", (True, True, True)),
            "distinct in count": ("SELECT count(DISTINCT a) FROM t", "SELECT count(a) FROM t", (False, True, False)),
            "order asked": ("SELECT a FROM t ORDER BY a DESC", "SELECT a FROM t ORDER BY a", (True, False, True)),
            "order not asked": ("SELECT a FROM t ORDER BY a DESC", "SELECT a FROM t", (True, True, True)),
            "subset of columns": ("SELECT a FROM t", "SELECT a, b FROM t", (False, False, True)),
            "extra column": ("SELECT a, b FROM t", "SELECT a FROM t", (False, False, False)),
            "empty result, other width": ("SELECT a FROM t WHERE 0", "SELECT a, b FROM t WHERE 0", (True, True, True)),
            "empty prediction, empty gold": ("", "SELECT a FROM t WHERE 0", (False, False, False)),
            "blank prediction, empty gold": (" \n", "SELECT a FROM t WHERE 0", (False, False, False)),
            "comment only, empty gold": ("-- no answer", "SELECT a FROM t WHERE 0", (False, False, False)),
            "failing prediction": ("SELECT nope FROM t", "SELECT a FROM t WHERE 0", (False, False, False)),
            "write refused": ("DELETE FROM t", "SELECT a FROM t WHERE 0", (False, False, False)),
            "split operator": ("SELECT a FROM t WHERE a > = 2", "SELECT a FROM t WHERE a >= 2", (False, True, False)),
            "second statement": ("SELECT a FROM t; SELECT 1", "SELECT a FROM t", (False, True, False)),
            "value counts inside a row": ("SELECT a, a FROM swap WHERE a = 1", "SELECT a, b FROM swap WHERE a = 1",
                                          (False, False, False)),
            "fewer distinct rows": ("SELECT a FROM swap WHERE a = 1", "SELECT a FROM swap", (False, False, False)),
            "no rows against rows": ("SELECT a FROM t WHERE 0", "SELECT a FROM t", (False, False, False)),
            "rows against no rows": ("SELECT a FROM t", "SELECT a FROM t WHERE 0", (False, False, False)),
            "undecodable text": ("SELECT s FROM raw", "SELECT 'a'", (False, True, False)),
        }
        for name, (pred, gold, expected) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(self.rules(pred, gold), expected)

    def test_row_and_value_counts(self):
        a, b = ("a",), ("b",)
        for order in (False, True):  # Same length and same set, so only the counts tell them apart.
            self.assertFalse(self.scorer.exec_eval_match([a, a, b], [a, b, b], order))
            self.assertFalse(self.scorer.exec_eval_match([a, a, b], [a, b], order))
        self.assertTrue(self.scorer.exec_eval_match([a, a, b], [b, a, a], False))
        gold = [("a", "b"), ("x", "y")]
        self.assertFalse(self.scorer.mars_row_match(gold, [a, b]))  # Both fit the first gold row only.
        self.assertFalse(self.scorer.mars_row_match([(1, 2)], [(1, 1)]))
        self.assertFalse(self.scorer.mars_row_match(gold, [a]))
        self.assertTrue(self.scorer.mars_row_match(gold, [("y",), b]))

    def test_the_lenient_connection_writes_nothing(self):
        # The pragma refuses the copy; SQLite may still leave an empty file behind.
        copy = self.root / "copy.sqlite"
        ok, error = self.scorer.execute_lenient(f"VACUUM INTO '{copy.as_posix()}'", self.path)
        self.assertEqual((ok, error), (False, "attempt to write a readonly database"))
        self.assertEqual(copy.stat().st_size if copy.exists() else 0, 0)

    def test_distinct_inside_literals_names_and_comments_stays(self):
        for sql in ("SELECT 'a distinct; b''s distinct'", 'SELECT "distinct" FROM t', "SELECT [distinct], `distinct`",
                    "SELECT 1 -- distinct ; x", "SELECT /* distinct ; */ distinct_a"):
            self.assertEqual(self.scorer.exec_eval_sql(sql), sql)
        self.assertEqual(self.scorer.exec_eval_sql("SELECT Distinct a, count(DISTINCT b)"), "SELECT  a, count( b)")
        self.assertEqual(self.scorer.exec_eval_sql("SELECT YEAR( CURDATE ()) - 1"), "SELECT 2020- 1")

    def test_failing_gold_stops(self):
        for gold in ("SELECT nope FROM t", "SELECT s FROM raw"):
            with self.assertRaisesRegex(ValueError, "Gold SQL fails"):
                self.scorer.run_gold(gold, self.path)

    def test_time_limit_counts_as_wrong(self):
        endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
        with patch.object(self.scorer, "TIMEOUT_S", 0.2):
            self.assertEqual(self.rules(endless, "SELECT a FROM t"), (False, False, False))

    def arm(self, name, predictions, **changes):
        path = self.root / f"{name}.jsonl"
        path.write_text("".join(json.dumps(dict(
            {"question_id": f"spider_test:{i}", "db_id": TEST_ROWS[i][0], "pred_sql": sql, "ex": ex}, **changes)) + "\n"
            for i, (sql, ex) in enumerate(predictions)))
        return f"{name}={path}"

    def score(self, out, *arms):
        with contextlib.redirect_stdout(io.StringIO()):
            self.scorer.main(["--data", str(self.data / "spider_test.jsonl"), "--db-dir", str(self.db),
                              "--out", str(self.root / out), *(part for arm in arms for part in ("--arm", arm))])
        return json.loads((self.root / out).read_bytes())

    def test_two_arms(self):
        gold = self.arm("gold", [(sql, True) for _, _, sql in TEST_ROWS])
        other = self.arm("other", [(TEST_ROWS[0][2], False), ("SELECT id, name FROM cow", False), ("", False)])
        result = self.score("one.json", gold, other)
        self.assertEqual(result["arms"]["gold"]["correct"], {"ex": 3, "exec_eval": 3, "mars_row": 3})
        self.assertEqual(result["arms"]["other"]["correct"], {"ex": 1, "exec_eval": 1, "mars_row": 1})
        self.assertEqual(result["arms"]["gold"]["n_ex_differs_from_stored"], 0)
        self.assertEqual(result["arms"]["other"]["ex_differs_from_stored"], ["spider_test:0"])
        self.assertEqual((result["mcnemar"]["ex"]["n10"], result["mcnemar"]["ex"]["mcnemar_p"]), (2, 0.5))
        self.score("two.json", gold, other)
        self.assertEqual((self.root / "one.json").read_bytes(), (self.root / "two.json").read_bytes())
        self.assertNotIn("mcnemar", self.score("three.json", gold))
        with self.assertRaises(FileExistsError):
            self.score("one.json", gold)

    def test_incomplete_or_foreign_predictions_are_refused(self):
        rows = [(sql, True) for _, _, sql in TEST_ROWS]
        with self.assertRaisesRegex(ValueError, "Expected 3"):
            self.score("x.json", self.arm("short", rows[:2]))
        with self.assertRaisesRegex(ValueError, "db_id differs"):
            self.score("x.json", self.arm("foreign", rows, db_id="zoo"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.score("x.json", self.arm("same_id", rows, question_id="spider_test:0"))
        with self.assertRaisesRegex(SystemExit, "one or two arms"):
            self.score("x.json", *(self.arm(name, rows) for name in "abc"))


if __name__ == "__main__":
    unittest.main()
