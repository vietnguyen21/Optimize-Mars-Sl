"""Literal case repair (T90): synthetic questions and tiny SQLite databases, never real ones."""
import contextlib
import importlib.util
import io
import json
import re
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_SQLGLOT = importlib.util.find_spec("sqlglot") is not None
NEEDS_SQLGLOT = unittest.skipUnless(HAS_SQLGLOT, "the repair parses SQL with sqlglot (pinned on Colab, not local)")
UNLOAD = ("resource", "scripts.repair_literal_case", "scripts.run_e2e_profile", "scripts.generate_candidates")
SENTINEL = "GOLD_SENTINEL"
DDL = """CREATE TABLE film (id INTEGER PRIMARY KEY, title TEXT, rating TEXT, year INTEGER, name TEXT);
CREATE TABLE actor (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE VIEW stars AS SELECT name AS star FROM actor;
INSERT INTO film VALUES (1, 'ALIEN', 'pg', 1979, 'x'), (2, 'O''HARA', 'PG', 1939, 'x'), (3, 'Heat', 'R', 1995, 'x');
INSERT INTO actor VALUES (1, 'WEAVER', 'New York'), (2, 'Pacino', 'STRASSE');"""
RIGHT, FIXABLE = "SELECT id FROM film WHERE title = 'ALIEN'", "SELECT id FROM film WHERE title = 'Alien'"
BREAKS = "SELECT id FROM film WHERE title <> 'Alien'"  # right before the repair, wrong after it
GOLD = {RIGHT: "SELECT 1", FIXABLE: "SELECT 1", BREAKS: "SELECT id FROM film"}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


def fake_find_literals(sql, schema):
    """Stand-in for the sqlglot step: every 'x' of these fixtures is compared with film.title."""
    return [(m.start(), m.end(), m.group(1), ("film", "title"), None) for m in re.finditer("'([^']*)'", sql)]


class RepairCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Same stub as tests/test_run_e2e_profile.py: src.evaluation imports the POSIX-only resource module.
        try:
            import resource  # noqa: F401
        except ImportError:
            sys.modules["resource"] = types.ModuleType("resource")
            cls.addClassCleanup(cls._unload)
        from scripts import repair_literal_case
        cls.rc = repair_literal_case

    @staticmethod
    def _unload():
        for name in [n for n in sys.modules if n in UNLOAD or n.split(".")[:2] == ["src", "evaluation"]]:
            del sys.modules[name]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for db in ("db1", "db2", "movie_3"):
            with contextlib.closing(sqlite3.connect(self.root / f"{db}.sqlite")) as conn:
                conn.executescript(DDL)
        self.db = str(self.root / "db1.sqlite")

    def patch(self, target=None, **values):
        p = patch.multiple(target or self.rc, **values)
        p.start()
        self.addCleanup(p.stop)


class ValueAndDecisionTest(RepairCase):
    def test_choose_value(self):
        ok, folded = self.rc.stored_text(self.db, "film", "rating")
        self.assertTrue(ok)
        self.assertEqual(self.rc.choose_value("pg", folded), (None, "already stored"))
        self.assertEqual(self.rc.choose_value("Pg", folded), (None, "several stored values differ only in case"))
        self.assertEqual(self.rc.choose_value("r", folded), ("R", None))
        self.assertEqual(self.rc.choose_value(" r", folded), (None, "no stored value matches"))  # no trimming
        cities = self.rc.stored_text(self.db, "actor", "city")[1]
        self.assertEqual(self.rc.choose_value("straße", cities), ("STRASSE", None))  # casefold, not lower

    def test_nocase_column_keeps_both_spellings(self):
        path = self.root / "nocase.sqlite"
        with contextlib.closing(sqlite3.connect(path)) as conn:
            conn.executescript("CREATE TABLE t (c TEXT COLLATE NOCASE); INSERT INTO t VALUES ('a'), ('A');")
        self.assertEqual(self.rc.stored_text(str(path), "t", "c"), (True, {"a": ["a", "A"]}))

    def test_non_text_column_has_no_values(self):
        self.assertEqual(self.rc.stored_text(self.db, "film", "year"), (True, {}))

    def decision(self, **nets):
        return self.rc.decide("cal_a", sum(nets.values()), nets)["decision"]

    def test_go_rule_boundaries(self):
        self.assertEqual(self.decision(movie_3=3, sales=1), "GO")
        self.assertEqual(self.decision(movie_3=2, sales=1), "NO-GO")
        self.assertEqual(self.decision(movie_3=9), "NO-GO")
        self.assertEqual(self.decision(sales=9, movie_3=0), "NO-GO")
        self.assertEqual(self.decision(sales=2, superstore=2), "GO")
        self.assertEqual(self.decision(movie_3=9, sales=0, superstore=-1), "NO-GO")

    def test_cal_b_rule(self):
        self.assertEqual(self.rc.decide("cal_b", 1, {"books": 1})["decision"], "PASS")
        self.assertEqual(self.rc.decide("cal_b", 0, {"books": 0})["decision"], "FAIL")

    def test_real_constants(self):
        rc = self.rc
        self.assertEqual((rc.GATE, rc.TEST_QUESTIONS), ({"cal_a": (662, 401), "cal_b": (353, 256)}, 362))
        self.assertEqual((rc.MIN_NET, rc.MIN_GAIN_DBS, rc.DESIGN_DB), ({"cal_a": 4, "cal_b": 1}, 2, "movie_3"))
        self.assertEqual(rc.INPUT_SHA256, {
            "cal_a": {"data": "32554b81d4b650975e8e83ee41eb88c1850d3e5ffe0d2b0620f143c3008e48fe",
                      "candidates": "f14c3e8feff9de2fe251eb7f633f0fe01f65d712957ab89d291150c5e8427269",
                      "v1_predictions": "1f6aa93aaa6e3c6534706eec83aea331e5f7e093e2f5130148cbee39f543cd64"},
            "cal_b": {"data": ("8c2a1755", "67d6"), "candidates": ("8a361148", "b3ee"),
                      "v0_predictions": ("1eab69ea", "db80"),
                      "v0f": "5224da55fdab1d9a98995154e0e2af228225edfed9b2487956a9c51677098a4f"}})

    def test_no_path_for_bird_dev(self):
        self.assertEqual(set(self.rc.INPUT_SHA256), {"cal_a", "cal_b"})
        for split in self.rc.INPUT_SHA256:
            with self.assertRaisesRegex(SystemExit, "not test.jsonl"):
                self.rc.check_inputs(split, {"data": "missing/test.jsonl"}, {})


class RepairStepTest(RepairCase):
    """repair_sql around the parser; find_literals is replaced, so these run without sqlglot."""

    def setUp(self):
        super().setUp()
        self.patch(find_literals=fake_find_literals)

    def test_replaces_only_the_literal(self):
        result = self.rc.repair_sql("select  id\nFROM film WHERE title='Alien'  -- c", self.db)
        self.assertEqual((result["sql"], result["changed"]), ("select  id\nFROM film WHERE title='ALIEN'  -- c", True))

    def test_new_sql_that_fails_keeps_the_original(self):
        self.patch(execute_query_safely=lambda sql, db, timeout, real=self.rc.execute_query_safely:
                   (False, "boom") if sql == RIGHT else real(sql, db, timeout))
        result = self.rc.repair_sql(FIXABLE, self.db)
        self.assertEqual((result["sql"], result["changed"], result["reason"], result["rejected_sql"]),
                         (FIXABLE, False, "repaired SQL does not execute", RIGHT))

    def test_failed_lookup_and_empty_sql(self):
        self.patch(stored_text=lambda *args: (False, "interrupted"))
        result = self.rc.repair_sql(FIXABLE, self.db)
        self.assertEqual((result["sql"], result["literals"][0]["reason"]), (FIXABLE, "lookup failed: interrupted"))
        self.assertEqual(self.rc.repair_sql("", self.db)["reason"], "no SQL")

    def test_gold_derived_fields_are_refused(self):
        item = {"question_id": "q", "db_id": "db1", "sql": FIXABLE}
        self.assertTrue(self.rc.repair_all([item], self.root)[0]["changed"])
        for key in ("SQL", "ex", "exec_match", "v0f_ex"):
            with self.assertRaisesRegex(ValueError, "question_id, db_id and sql only"):
                self.rc.repair_all([dict(item, **{key: True})], self.root)


@NEEDS_SQLGLOT
class ParserTest(RepairCase):
    def repair(self, sql):
        return self.rc.repair_sql(sql, self.db)

    def assertFixed(self, sql, *pairs):
        expected = sql
        for old, new in pairs:
            self.assertIn(old, sql)
            expected = expected.replace(old, new)
        result = self.repair(sql)
        self.assertEqual((result["sql"], result["changed"]), (expected, True), result)

    def assertKept(self, sql, reason):
        result = self.repair(sql)
        self.assertEqual((result["sql"], result["changed"]), (sql, False))
        self.assertIn(reason, [x["reason"] for x in result["literals"]] + [result["reason"]], result)

    def test_operators_and_operand_orders(self):
        for op in ("=", "==", "!=", "<>"):
            self.assertFixed(f"SELECT id FROM film WHERE title {op} 'Alien'", ("Alien", "ALIEN"))
            self.assertFixed(f"SELECT id FROM film WHERE 'Alien' {op} title", ("Alien", "ALIEN"))
        for op in ("IN", "NOT IN"):
            self.assertFixed(f"SELECT id FROM film WHERE title {op} ('alien', 'zzz', 'HEAT', 'Heat')",
                             ("'alien'", "'ALIEN'"), ("'HEAT'", "'Heat'"))

    def test_alias_join_and_same_column_name(self):
        self.assertFixed("SELECT T1.id FROM film AS T1 JOIN actor AS T2 ON T1.id = T2.id AND T2.`name` = 'weaver' "
                         "WHERE t1.\"title\" = 'alien'", ("weaver", "WEAVER"), ("alien", "ALIEN"))
        self.assertFixed("SELECT film.id FROM film, actor WHERE city = 'new york'", ("new york", "New York"))
        self.assertKept("SELECT film.id FROM film, actor WHERE name = 'weaver'", "column unresolved or ambiguous")

    def test_quotes_comments_and_repeated_text(self):
        self.assertFixed("SELECT 'Alien', id FROM film /* title = 'Alien' */ WHERE rating <> 'é' AND title = 'O''Hara'",
                         ("O''Hara", "O''HARA"))
        result = self.repair("SELECT 'Alien' FROM film /* 'Alien' */ WHERE title = 'Alien'")
        self.assertEqual(result["sql"], "SELECT 'Alien' FROM film /* 'Alien' */ WHERE title = 'ALIEN'")

    def test_longer_value_before_a_second_replacement(self):
        self.assertFixed("SELECT id FROM actor WHERE city = 'straße' OR name = 'weaver'",
                         ("straße", "STRASSE"), ("weaver", "WEAVER"))

    def test_stored_ambiguous_and_non_text(self):
        self.assertKept("SELECT id FROM film WHERE rating = 'pg'", "already stored")
        self.assertKept("SELECT id FROM film WHERE rating = 'Pg'", "several stored values differ only in case")
        self.assertKept("SELECT id FROM film WHERE year = '1979'", "no stored value matches")

    def test_other_comparisons_stay(self):
        for where in ("title LIKE 'Alien'", "LOWER(title) = 'Alien'", "title = UPPER('Alien')", "title > 'Alien'",
                      "title = 'Alien' COLLATE NOCASE", "title || rating = 'Alien'", "title = 'Alien' || rating",
                      "title BETWEEN 'Alien' AND 'b'", "title IS 'Alien'"):
            with self.subTest(where):
                self.assertKept(f"SELECT id FROM film WHERE {where}",
                                "not compared directly with a column by =, != or IN")

    def test_subquery_cte_view_and_outer_columns(self):
        unresolved = "column unresolved or ambiguous"
        self.assertKept("SELECT t FROM (SELECT title AS t FROM film) AS s WHERE s.t = 'Alien'", unresolved)
        self.assertKept("SELECT title FROM (SELECT * FROM film) WHERE title = 'Alien'", unresolved)
        self.assertKept("SELECT 1 FROM film, (SELECT 2) AS s WHERE title = 'Alien'", unresolved)
        self.assertKept("WITH film AS (SELECT 'a' AS title) SELECT 1 FROM film WHERE title = 'Alien'", unresolved)
        self.assertKept("SELECT star FROM stars WHERE star = 'weaver'", unresolved)
        self.assertKept("SELECT 1 FROM film f WHERE EXISTS (SELECT 1 FROM actor WHERE f.title = 'Alien')", unresolved)
        self.assertKept("SELECT nope FROM film WHERE nope = 'Alien'", unresolved)
        # A database table inside a subquery or CTE is still repaired.
        self.assertFixed("WITH c AS (SELECT id FROM film WHERE title = 'Alien') SELECT * FROM c WHERE id IN "
                         "(SELECT id FROM actor WHERE name = 'weaver') UNION SELECT id FROM film WHERE title = 'heat'",
                         ("Alien", "ALIEN"), ("weaver", "WEAVER"), ("heat", "Heat"))

    def test_parse_errors(self):
        for sql in ("SELECT id FROM film WHERE title = 'Alien", "SELEC 1", "SELECT 1; SELECT 'Alien'"):
            self.assertKept(sql, "parse error")
        sql = "SELECT id FROM film WHERE title = 'Alien' AND EXISTS ("  # not a SqlglotError
        self.assertKept(sql, "parse error")
        self.assertIn("AttributeError", self.repair(sql)["error"])


class RunTest(RepairCase):
    """main() on small files with patched gates; the sqlglot step runs when sqlglot is installed."""
    provenance = {"commit": "a" * 40, "dirty": False, "code_hash": "b" * 64}
    # Lines 0..5; line 0 is "cal-A 300". Net gain over lines 1..5: 4 gained (2 db1, 2 movie_3), 0 lost.
    questions = [("db1", FIXABLE), ("db1", FIXABLE), ("db1", FIXABLE), ("movie_3", FIXABLE), ("movie_3", FIXABLE),
                 ("db2", RIGHT)]

    def setUp(self):
        super().setUp()
        if not HAS_SQLGLOT:
            self.patch(find_literals=fake_find_literals)
            self.patch(self.rc.importlib.metadata, version=lambda name: "none")
        self.patch(code_provenance=lambda: dict(self.provenance), TEST_QUESTIONS=5,
                   cal_a_300_indices=lambda: [0], check_cal_a_300_reference=lambda indices, text: None)
        self.out = self.root / "run"
        self.write_inputs(self.questions)

    def write_inputs(self, questions, gold=GOLD.get):
        names = {"cal_a": {"data": "retrieval_dev", "candidates": "a", "v1_predictions": "v1"},
                 "cal_b": {"data": "cal_b", "candidates": "b", "v0_predictions": "v0", "v0f": "v0f"}}
        self.paths = {split: {n: self.root / f"{f}.jsonl" for n, f in files.items()} for split, files in names.items()}
        right = [sql != FIXABLE for _, sql in questions]
        for split, stem in (("cal_a", "retrieval_dev"), ("cal_b", "cal_b")):
            keys = [{"question_id": f"{stem}:{i}", "db_id": db} for i, (db, _) in enumerate(questions)]
            files = {"data": [{"db_id": db, "question": "q", "evidence": "", "SQL": f"{gold(sql)} /* {SENTINEL} */"}
                              for db, sql in questions],
                     "candidates": [dict(key, split=split, sample_idx=k, sql=sql if k == 1 else "SELECT 'other'",
                                         exec_match=k == 1 and ok)
                                    for key, (_, sql), ok in zip(keys, questions, right) for k in range(2)],
                     "v1_predictions": [dict(key, sample_idx=1, ex=ok) for key, ok in zip(keys, right)],
                     # Even lines are V0 answers, odd lines are V1 fallbacks.
                     "v0_predictions": [dict(key, pred_sql="SELECT nope" if i % 2 else sql, ex=not i % 2 and ok)
                                        for i, (key, (_, sql), ok) in enumerate(zip(keys, questions, right))],
                     "v0f": [dict(key, triggered=bool(i % 2), v1_sample_idx=1, v0f_ex=ok)
                             for i, (key, ok) in enumerate(zip(keys, right))]}
            for name, path in self.paths[split].items():
                write_jsonl(path, files[name])
        sha = {split: {n: self.rc.sha256_file(p) for n, p in paths.items()} for split, paths in self.paths.items()}
        self.sha_b = sha["cal_b"]
        self.patch(GATE=dict.fromkeys(("cal_a", "cal_b"), (len(questions), sum(right))), INPUT_SHA256={
            "cal_a": sha["cal_a"], "cal_b": {n: s if n == "v0f" else (s[:8], s[-4:]) for n, s in sha["cal_b"].items()}})

    def run_main(self, split="cal_a", **sha):
        argv = [split, "--out-dir", str(self.out), "--db-dir", str(self.root)]
        for name, path in self.paths[split].items():
            argv += ["--" + name.replace("_", "-"), str(path)]
            if split == "cal_b" and name != "v0f":
                argv += [f"--{name.replace('_', '-')}-sha256", sha.get(name, self.sha_b[name])]
        with contextlib.redirect_stdout(io.StringIO()):
            return self.rc.main(argv)

    def test_go_then_cal_b_once(self):
        with self.assertRaisesRegex(SystemExit, "needs the cal-A report"):
            self.run_main("cal_b")
        report = self.run_main()
        self.assertEqual((report["n"], report["before"], report["after"], report["net"], report["decision"]),
                         (5, 1, 5, 4, "GO"))
        self.assertEqual(report["gained"], [f"retrieval_dev:{i}" for i in (1, 2, 3, 4)])
        self.assertEqual({db: d["changed_sql"] for db, d in report["per_db"].items()},
                         {"db1": 2, "db2": 0, "movie_3": 2})
        self.assertEqual(report["unchanged_literals"], {"already stored": 1})
        self.assertEqual((report["meta"]["commit"], report["meta"]["dirty"], report["meta"]["input_sha256"]),
                         ("a" * 40, False, self.rc.INPUT_SHA256["cal_a"]))
        report = self.run_main("cal_b")
        self.assertEqual((report["n"], report["net"], report["decision"]), (6, 5, "PASS"))
        for split in ("cal_a", "cal_b"):
            before = (self.out / f"report_{split}.json").read_bytes()
            with self.assertRaisesRegex(SystemExit, "is finished"):
                self.run_main(split)
            self.assertEqual((self.out / f"report_{split}.json").read_bytes(), before)

    def test_cal_b_refusals(self):
        self.run_main()
        with self.assertRaisesRegex(SystemExit, "must be the full sha256"):
            self.run_main("cal_b", data=self.sha_b["data"][:8])
        wrong = self.sha_b["data"]
        wrong = wrong[:20] + ("0" if wrong[20] != "0" else "1") + wrong[21:]
        with self.assertRaisesRegex(SystemExit, "sha256 .* expected"):
            self.run_main("cal_b", data=wrong)
        for key, value in (("code_hash", "c" * 64), ("commit", "c" * 40), ("dirty", True)):
            with patch.object(self, "provenance", dict(self.provenance, **{key: value})), \
                    self.assertRaisesRegex(SystemExit, "a dirty tree"):
                self.run_main("cal_b")
        path = self.out / "report_cal_a.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text("utf-8")), decision="NO-GO")), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "decision is NO-GO"):
            self.run_main("cal_b")

    def test_dirty_tree_is_refused_before_any_file(self):
        with patch.object(self, "provenance", dict(self.provenance, dirty=True)), \
                self.assertRaisesRegex(SystemExit, "cal_a is refused: a dirty tree"):
            self.run_main()
        self.assertFalse(self.out.exists())

    def test_other_repaired_file_is_refused(self):
        self.out.mkdir()
        path = self.out / "repaired_cal_a.jsonl"
        path.write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "differs from this run"):
            self.run_main()
        self.assertEqual(path.read_text("utf-8"), "{}\n")
        self.assertFalse((self.out / "report_cal_a.json").exists())

    def test_database_mismatch_stops_scoring(self):
        item = {"question_id": "retrieval_dev:5", "db_id": "db1", "old_sql": RIGHT, "sql": RIGHT, "changed": False}
        with self.assertRaisesRegex(SystemExit, "database db1, the data file says db2"):
            self.rc.score("cal_a", [item], {"retrieval_dev:5": True}, self.paths["cal_a"]["data"], self.root)

    def test_lost_answers_count(self):
        self.write_inputs(self.questions[:5] + [("db2", BREAKS)], gold=lambda sql: (
            "SELECT id FROM film" if sql == BREAKS else "SELECT 1"))
        report = self.run_main()
        self.assertEqual((report["lost"], report["net"], report["decision"]), (["retrieval_dev:5"], 3, "NO-GO"))

    def test_gold_is_read_only_after_the_repaired_sql_is_stored(self):
        real_repair, real_load, seen = self.rc.repair_all, self.rc.load_input, []

        def repair(items, db_dir):
            self.assertNotIn(SENTINEL, json.dumps(items))
            self.assertEqual({key for item in items for key in item}, {"question_id", "db_id", "sql"})
            seen.append("repair")
            return real_repair(items, db_dir)

        def load(split, path):
            stored = (self.out / "repaired_cal_a.jsonl").read_text("utf-8")
            self.assertEqual(stored.count("\n"), 5)
            self.assertNotIn(SENTINEL, stored)
            seen.append("gold")
            return real_load(split, path)

        real_read = self.rc.read_jsonl_lf
        self.patch(repair_all=repair, load_input=load, read_jsonl_lf=lambda path: (
            self.fail("data file parsed before scoring") if path == str(self.paths["cal_a"]["data"])
            else real_read(path)))
        self.run_main()
        self.assertEqual(seen, ["repair", "gold"])

    def test_gates_and_failing_gold(self):
        def refused(message):
            with self.assertRaisesRegex(SystemExit, message):
                self.run_main()
            self.assertFalse((self.out / "report_cal_a.json").exists())

        with patch.object(self.rc, "GATE", {"cal_a": (6, 2)}):
            refused("Gate: 6 rows, 1 right")
        with patch.object(self.rc, "TEST_QUESTIONS", 4):
            refused("Gate: 5 questions outside")
        self.write_inputs(self.questions, gold=lambda sql: "SELECT 2")  # the stored right answer is wrong here
        refused("retrieval_dev:5: the stored answer scores False, stored True")
        self.write_inputs(self.questions, gold=lambda sql: "SELECT nope" if sql == FIXABLE else "SELECT 1")
        refused("retrieval_dev:4: gold SQL does not execute")
        with open(self.paths["cal_a"]["data"], "ab") as f:
            f.write(b"\n")
        refused("sha256")


if __name__ == "__main__":
    unittest.main()
