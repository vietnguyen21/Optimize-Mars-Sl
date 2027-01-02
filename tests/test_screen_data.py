"""T98 phase B1: training files of the screens `schema` and `trace` (schema text, outline, builder); no Colab or network."""
import contextlib
import csv
import hashlib
import inspect
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts import build_screen_data
from scripts.prepare_bird import schema_ddl
from src.training import rich_schema, run_owner, screen_data, sql_trace

SHOP = """
CREATE TABLE person (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, city TEXT, "home town" TEXT);
CREATE TABLE Sale (sale_id INTEGER, person_id INTEGER REFERENCES person, amount REAL, PRIMARY KEY (sale_id, person_id));
CREATE TABLE visit (person_id INTEGER, place TEXT, FOREIGN KEY (person_id) REFERENCES person (id));
INSERT INTO person VALUES (1, 'Ann Lee', 'New York', 'visit'), (2, 'O''Hara', 'York', NULL), (3, 'Cy', NULL, 'Rome');
INSERT INTO Sale VALUES (1, 1, 5.0), (2, 1, 7.5);
INSERT INTO visit VALUES (1, 'a'), (2, 'New York');
"""
HEAD = "original_column_name,column_name,column_description\n"
QUESTION = "Who lives in new york after a visit?"
# Written by build_parts, match_values and schema_text of the T96 study (e5a7f0d) for the tables of SHOP without sqlite_*.
FULL_TEXT = """CREATE TABLE `person` (
    `id` INTEGER, -- the id, example: [1, 2]
    `name` TEXT, -- full, name, example: ['Ann Lee', 'O''Hara'], in question: ['O''Hara']
    `city` TEXT, -- example: ['New York', 'York'], in question: ['New York']
    `home town` TEXT, -- example: ['visit', 'Rome'], in question: ['visit']
    PRIMARY KEY (`id`)
);

CREATE TABLE `Sale` (
    `sale_id` INTEGER, -- café id, example: [1, 2]
    `person_id` INTEGER, -- example: [1]
    `amount` REAL, -- example: [5.0, 7.5]
    PRIMARY KEY (`sale_id`, `person_id`)
);

CREATE TABLE `visit` (
    `person_id` INTEGER, -- example: [1, 2]
    `place` TEXT -- example: ['a', 'New York'], in question: ['New York']
);

-- Join keys:
-- `Sale`.`person_id` = `person`.`id`
-- `visit`.`person_id` = `person`.`id`"""


class WordTokenizer:
    """One token per word or mark."""
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1] * len(re.findall(r"\w+|[^\w\s]", text))


def make_bird(root, names=("shop",)):
    """Databases, descriptions and manifest as after unpacking BIRD."""
    for name in names:
        folder = root / "bird" / "train" / "train_databases" / name / "database_description"
        folder.mkdir(parents=True)
        (folder / "Person.csv").write_text(HEAD + "id,,the  id\nname ,,\"full, name\"\nghost,,x\n", encoding="utf-8-sig")
        (folder / "sale.csv").write_bytes((HEAD + "sale_id,,caf\xe9 id\namount\n").encode("cp1252"))
        (folder / "visit.csv").write_text(HEAD, encoding="utf-8")
        (root / "db").mkdir(exist_ok=True)
        connection = sqlite3.connect(root / "db" / f"{name}.sqlite")
        connection.executescript(SHOP)
        connection.close()
    (root / "bird" / "dev_20240627" / "dev_databases" / "devdb").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "data" / "manifest.json").write_text(json.dumps(dict(cal_a_db_ids=["cala"], cal_b_db_ids=["calb"])))


class World(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_bird(self.root)
        self.connection = rich_schema.connect(self.root / "db" / "shop.sqlite")
        self.addCleanup(self.connection.close)
        self.schema = rich_schema.read_schema(self.connection)
        self.folder = rich_schema.description_folder(self.root / "bird", "shop")


class TestSchemaText(World):
    def setUp(self):
        super().setUp()
        self.parts = rich_schema.build_parts(self.connection, self.schema, self.folder)
        self.matched = rich_schema.match_values(self.connection, self.schema, [(QUESTION, "York; O'Hara")])[0]

    def test_text_equals_the_t96_study(self):
        self.assertEqual(rich_schema.schema_text(self.parts, self.matched), FULL_TEXT)
        small = rich_schema.schema_text(self.parts, self.matched, tables=["visit"])
        self.assertIn(small.split("\n);")[0], FULL_TEXT)
        self.assertEqual((small.count("CREATE TABLE"), "Join keys" in small), (1, False))
        for text in (FULL_TEXT, small):
            sqlite3.connect(":memory:").executescript(text)

    def test_system_tables_never_match(self):
        everything = self.connection.execute("SELECT name FROM sqlite_sequence").fetchall()
        self.assertEqual(everything, [("person",)])
        self.assertEqual([t["table"] for t in self.schema], ["person", "Sale", "visit"])
        self.assertEqual(rich_schema.match_values(self.connection, self.schema, [("person visit", None)])[0],
                         [("person", "home town", "visit")])

    def test_limits_of_the_matched_values(self):
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE t (" + ", ".join(f"c{i} TEXT" for i in range(7)) + ")")
        for value in ("red hat", "hat", "blue car", "sky"):
            connection.execute("INSERT INTO t VALUES (" + ", ".join("?" * 7) + ")", [value] * 7)
        schema = rich_schema.read_schema(connection)
        # Per column the two longest that are not part of a longer one; per question ten, the longest first.
        found, other = rich_schema.match_values(connection, schema, [("a RED HAT, a blue car and the sky", ""), ("sky", "")])
        self.assertEqual(found, sorted([("t", f"c{i}", "blue car") for i in range(7)] + [("t", f"c{i}", "red hat") for i in range(3)]))
        self.assertEqual(other, [("t", f"c{i}", "sky") for i in range(7)])

    def test_drop_order(self):
        sizes, seen = [], []

        def count(text):
            seen.append(text)
            return sizes[len(seen) - 1]
        for sizes, step in (([5], "all parts"), ([6, 5], "without values"), ([6, 6, 5], "without values and descriptions")):
            seen.clear()
            self.assertEqual(rich_schema.fitted_text(self.parts, self.matched, None, count, 5), (seen[-1], step))
        self.assertEqual(["New York" in text for text in seen], [True, False, False])
        self.assertEqual(["full, name" in text for text in seen], [True, True, False])
        self.assertEqual(["in question" in text or "example" in text for text in seen], [True, False, False])
        self.assertIn("Join keys", seen[-1])
        seen.clear()
        sizes = [6, 6, 6]
        with self.assertRaisesRegex(ValueError, "over 5 tokens"):
            rich_schema.fitted_text(self.parts, self.matched, None, count, 5)

    def test_descriptions_have_no_silent_fallback(self):
        with self.assertRaisesRegex(FileNotFoundError, "database_description is missing"):
            rich_schema.description_folder(self.root / "bird", "other")
        (self.folder / "visit.csv").write_text("a,b\n1,2\n")
        with self.assertRaisesRegex(ValueError, "lacks original_column_name"):
            rich_schema.build_parts(self.connection, self.schema, self.folder)
        (self.folder / "visit.csv").unlink()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            rich_schema.build_parts(self.connection, self.schema, self.folder)
        self.assertIn("No description file for table visit", output.getvalue())

    def test_gold_is_no_argument(self):
        functions = inspect.getmembers(rich_schema, inspect.isfunction)
        names = {name for _, f in functions for name in inspect.signature(f).parameters}
        self.assertFalse({name for name in names if re.search("gold|answer|sql", name, re.I)}, names)


class TestTrace(World):
    def trace(self, sql):
        return sql_trace.trace(sql, self.schema, self.connection)

    def test_outlines(self):
        for sql, tables, joins, columns in (
                ("SELECT NAME FROM Person WHERE city = 'York' ORDER BY name", "person", "none", "person.name, person.city"),
                ("SELECT COUNT(*) FROM visit", "visit", "none", ""),
                ("SELECT T2.amount FROM person AS T1 INNER JOIN sale AS t2 ON T1.id = T2.person_id WHERE T1.name = 'x'",
                 "person, Sale", "person.id = Sale.person_id", "Sale.amount, person.id, Sale.person_id, person.name"),
                ("SELECT name FROM person, visit WHERE (visit.person_id = person.id) AND place = \"a\"",
                 "person, visit", "visit.person_id = person.id", "person.name, visit.person_id, person.id, visit.place"),
                ("SELECT name FROM person WHERE id IN (SELECT person_id FROM Sale WHERE amount > 5 AND Sale.person_id = id)",
                 "person, Sale", "none", "person.name, person.id, Sale.person_id, Sale.amount"),
                ("SELECT T.n FROM (SELECT person_id AS p, COUNT(amount) AS n FROM Sale GROUP BY person_id) AS T "
                 "JOIN person ON T.p = person.id ORDER BY n", "Sale, person", "Sale.person_id = person.id",
                 "Sale.person_id, Sale.amount, person.id"),
                ("WITH w AS (SELECT * FROM (SELECT id, city FROM person)) SELECT w.city FROM w JOIN visit v ON v.person_id = w.id",
                 "person, visit", "visit.person_id = person.id", "person.id, person.city, visit.person_id"),
                ("SELECT city FROM person UNION SELECT place FROM visit ORDER BY city", "person, visit", "none",
                 "person.city, visit.place"),
                ("SELECT COUNT(name) AS city FROM person GROUP BY \"home town\" ORDER BY city", "person", "none",
                 "person.name, person.home town"),
                ("SELECT T1.name FROM person T1 JOIN person T2 ON T1.city = T2.\"home town\"", "person",
                 "person.city = person.home town", "person.name, person.city, person.home town")):
            with self.subTest(sql):
                self.assertEqual(self.trace(sql), f"tables: {tables}\njoins: {joins}\ncolumns: {columns}")

    def test_a_name_in_single_quotes(self):
        # sqlglot gives no position to such a name. SQLite: a column after a dot, a string without one.
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        connection.executescript('CREATE TABLE t("Group" TEXT, a INTEGER); CREATE TABLE u("Group" TEXT, b INTEGER);')
        schema = rich_schema.read_schema(connection)
        for sql, tables, joins, columns in (
                ("SELECT T1.'Group' FROM t AS T1", "t", "none", "t.Group"),
                ("SELECT T1.a, T1.'Group' FROM t AS T1 WHERE T1.a > 1", "t", "none", "t.a, t.Group"),
                ("SELECT T1.'Group', T1.a FROM t AS T1 ORDER BY T1.'Group'", "t", "none", "t.Group, t.a"),
                ("SELECT T2.b, T1.a FROM t AS T1 JOIN u AS T2 ON T1.'Group' = T2.'Group'", "t, u", "t.Group = u.Group",
                 "u.b, t.a, t.Group, u.Group"),
                ("SELECT T.'Group' FROM (SELECT T1.'Group' FROM t AS T1) AS T", "t", "none", "t.Group"),
                ("SELECT main.t.'Group' FROM t", "t", "none", "t.Group"),
                ("SELECT 'Group', a FROM 't'", "t", "none", "t.a"),
                ("SELECT \"Group\" FROM t", "t", "none", "t.Group")):
            with self.subTest(sql):
                self.assertEqual(sql_trace.trace(sql, schema, connection), f"tables: {tables}\njoins: {joins}\ncolumns: {columns}")
        with self.assertRaisesRegex(sql_trace.Unresolved, "a join without"):
            sql_trace.trace("SELECT T1.a FROM t AS T1 JOIN u AS T2 ON T1.'Group' = 'Group'", schema, connection)

    def test_no_outline_instead_of_a_guess(self):
        for sql in ("SELECT name FROM", "SELECT nope FROM person", "SELECT name FROM missing",
                    "SELECT person_id FROM Sale JOIN visit ON Sale.person_id = visit.person_id",  # Ambiguous.
                    "SELECT T2.id FROM person T2 JOIN Sale T2 ON T2.id = T2.person_id"):
            with self.subTest(sql), self.assertRaises(sql_trace.Unparsable):
                self.trace(sql)
        for sql in ("SELECT * FROM person", "SELECT name FROM person JOIN visit",
                    "SELECT name FROM person JOIN visit ON lower(name) = lower(place)",
                    "SELECT name FROM person JOIN visit ON id = person_id OR name = place",
                    "SELECT name FROM person JOIN Sale JOIN visit ON id = Sale.person_id",
                    "SELECT amount FROM Sale JOIN visit USING (person_id)", "SELECT amount FROM Sale NATURAL JOIN visit",
                    "SELECT name FROM person JOIN (SELECT MAX(person_id) AS m FROM visit) t ON t.m = person.id",
                    "SELECT rowid FROM person", "SELECT name FROM sqlite_sequence"):
            with self.subTest(sql), self.assertRaises(sql_trace.Unresolved):
                self.trace(sql)

    def test_sqlite_decides_about_every_column(self):
        with patch.object(sql_trace, "columns_read", return_value={("person", "name"), ("visit", "place")}), \
                self.assertRaisesRegex(sql_trace.Unresolved, "SQLite reads"):
            self.trace("SELECT name FROM person")


class TestBuild(World):
    N = 60

    def setUp(self):
        super().setUp()
        self.sft = self.root / "sft.jsonl"
        self.golds = ["SELECT name FROM person WHERE city = 'New York'", "SELECT * FROM person", "SELECT nope FROM person"]
        self.write()

    def write(self, golds=None):
        ddl, golds = schema_ddl(str(self.root / "db" / "shop.sqlite")), golds or self.golds
        rows = [dict(question_id=f"sft_train:{i}", db_id="shop", question=f"{QUESTION} No {i + 100}" + " x" * 3000 * (i == 4),
                     evidence="é", schema=ddl, answer=golds[0] if i > 2 else golds[i]) for i in range(self.N)]
        self.rows = [row for i, row in enumerate(rows) if i != 4]
        self.sft.write_bytes(screen_data.jsonl(rows))

    def build(self, out="out", expected=(59, 1), sha=None, **changes):
        options = dict(dict(data_dir=self.root / "data", db_dir=self.root / "db", bird_root=self.root / "bird",
                            tokenizer=WordTokenizer(), provenance=dict(commit="c")), **changes)
        with contextlib.redirect_stdout(io.StringIO()) as self.output:
            return screen_data.build(self.sft, sha or screen_data.dataset_fingerprint(self.sft), expected,
                                     out_dir=self.root / out, **options)

    def read(self, name, out="out"):
        return [json.loads(line) for line in (self.root / out / name).read_bytes().split(b"\n") if line]

    def test_rows_fields_and_counts(self):
        report = self.build()
        schema, trace = self.read("sft_schema.jsonl"), self.read("sft_trace.jsonl")
        self.assertEqual([dict(row, schema="") for row in schema], [dict(row, schema="") for row in self.rows])
        self.assertTrue(all("in question: ['New York']" in row["schema"] and "Join keys" in row["schema"] for row in schema))
        self.assertEqual([{k: v for k, v in row.items() if k != "think_steps"} for row in trace], self.rows)
        self.assertEqual([i for i, row in enumerate(trace) if "think_steps" not in row], [1, 2])
        self.assertEqual(trace[0]["think_steps"], "tables: person\njoins: none\ncolumns: person.name, person.city")
        self.assertEqual({k: report["trace"][k] for k in ("with_trace", "unparsable", "unresolved", "over_2048")},
                         dict(with_trace=57, unparsable=1, unresolved=1, over_2048=0))
        self.assertEqual(report["trace"]["output_cap"], 256)
        self.assertEqual(report["schema"]["rows_by_final_step"],
                         {"all parts": 59, "without values": 0, "without values and descriptions": 0})
        self.assertEqual(report["input"]["kept"], 59)
        self.assertEqual({k: v["rows"] for k, v in report["files"].items()},
                         {"sft_schema.jsonl": 59, "sft_trace.jsonl": 59, "trace_sheet.csv": 50})

    def test_two_builds_are_identical_and_a_finished_one_is_only_read(self):
        first = self.build("a")
        self.assertEqual(self.build("b"), first)
        with patch.object(screen_data, "build_trace", side_effect=AssertionError("built again")):
            self.assertEqual(self.build("a", tokenizer=None), first)
        path = self.root / "a" / "sft_trace.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(SystemExit, "differs from its report"):
            self.build("a")

    def test_a_cut_build_goes_on_and_overwrites_nothing(self):
        with patch.object(screen_data, "build_schema", side_effect=RuntimeError("cut")), self.assertRaises(RuntimeError):
            self.build()
        self.assertFalse((self.root / "out" / "report.json").exists())
        with patch.object(screen_data, "database_texts", side_effect=AssertionError("scanned again")):
            report = self.build()
        self.assertEqual(report, self.build("whole"))
        for name in ("report.json", "sft_schema.jsonl"):
            (self.root / "out" / name).unlink()
        (self.root / "out" / "sft_schema.jsonl").write_bytes(b"other")
        with self.assertRaisesRegex(SystemExit, "nothing was overwritten"):
            self.build()
        self.assertEqual((self.root / "out" / "sft_schema.jsonl").read_bytes(), b"other")

    def test_a_changed_gold_changes_nothing_in_the_schema_file(self):
        self.build("a")
        self.write(["SELECT id FROM person WHERE name = 'Ann Lee'", "SELECT 'Cy'", "SELECT place FROM visit"])
        self.build("b")
        texts = [[row["schema"] for row in self.read("sft_schema.jsonl", out)] for out in "ab"]
        self.assertEqual(*texts)
        self.assertEqual(*[(self.root / out / "databases" / "shop.json").read_bytes() for out in "ab"])
        for row in self.read("sft_schema.jsonl", "a"):
            self.assertNotIn("in question: ['Ann Lee']", row["schema"])

    def test_wrong_input_stops_before_anything_is_written(self):
        manifest = self.root / "data" / "manifest.json"
        for message, change in (("frozen sha256", dict(sha="0" * 64)), ("59 rows kept, 1 dropped", dict(expected=(58, 2)))):
            with self.assertRaisesRegex(SystemExit, message):
                self.build(**change)
        for held in (dict(cal_a_db_ids=["shop"], cal_b_db_ids=["y"]), dict(cal_a_db_ids=["x"], cal_b_db_ids=["shop"])):
            manifest.write_text(json.dumps(held))
            with self.assertRaisesRegex(SystemExit, "Held-out databases.*shop"):
                self.build()
        manifest.write_text(json.dumps(dict(cal_a_db_ids=["x"], cal_b_db_ids=["y"])))
        (self.root / "bird" / "dev_20240627" / "dev_databases" / "shop").mkdir()
        with self.assertRaisesRegex(SystemExit, "Held-out databases.*shop"):
            self.build()
        (self.root / "bird" / "dev_20240627" / "dev_databases" / "shop").rmdir()
        self.folder.rename(self.folder.with_name("gone"))
        with self.assertRaisesRegex(FileNotFoundError, "is missing"):
            self.build()
        self.folder.with_name("gone").rename(self.folder)
        with sqlite3.connect(self.root / "db" / "shop.sqlite") as connection:
            connection.execute("CREATE TABLE extra (x)")
        connection.close()
        with self.assertRaisesRegex(SystemExit, "schema of shop"):
            self.build()
        self.assertFalse((self.root / "out").exists())

    def test_an_outline_over_the_limit_is_left_out(self):
        rows, lengths = dict(enumerate(self.rows)), screen_data.Lengths(WordTokenizer())
        limit = lengths(self.rows[0])[0]
        with patch.object(screen_data, "CONTROL_TOKENS", limit):
            out, counts = screen_data.build_trace(rows, self.root / "db", lengths)
        self.assertEqual((counts["over_2048"], counts["with_trace"]), (57, 0))
        self.assertEqual(out, rows)
        self.assertEqual(counts["longest_completion"], max(lengths(row)[1] for row in self.rows))

    def test_rows_over_the_limit_lose_parts_and_are_counted(self):
        row, lengths = self.rows[0], screen_data.Lengths(WordTokenizer())
        texts = dict(shop=screen_data.database_texts("shop", {0: row}, self.root / "db", self.root / "bird"))
        sizes = [lengths(dict(row, schema=rich_schema.schema_text(texts["shop"]["parts"], texts["shop"]["matched"]["0"], **o)))[0]
                 for _, o in rich_schema.STEPS]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        for limit, over in ((sizes[0], [0, 0, 0]), (sizes[1], [1, 0, 0]), (sizes[2], [1, 1, 0])):
            _, counts = screen_data.build_schema({0: row}, texts, lengths, limit)
            self.assertEqual(list(counts["rows_over_limit_after_step"].values()), over)
            self.assertEqual(counts["longest_example"], limit)

    def test_the_bytes_of_both_files_equal_those_of_the_commit_before_the_joint_file(self):
        # Recorded by running this build on e58593b; the report without the SQLite version of the machine.
        report = self.build()
        del report["sqlite"]
        found = {name: hashlib.sha256((self.root / "out" / name).read_bytes()).hexdigest()[:16]
                 for name in ("sft_schema.jsonl", "sft_trace.jsonl", "trace_sheet.csv", "databases/shop.json")}
        found["report"] = hashlib.sha256(json.dumps(report).encode()).hexdigest()[:16]
        self.assertEqual(found, {
            "sft_schema.jsonl": "58a38bc8a72b2117", "sft_trace.jsonl": "dd77ae439f7eb3e9", "trace_sheet.csv": "cfe6fe545a02373f",
            "databases/shop.json": "01f69be149b8bb40", "report": "6d4b1e8f05cfd01d"})

    def test_output_cap(self):
        self.assertEqual([screen_data.output_cap(n) for n in (1, 204, 205, 256, 257, 512)], [256, 256, 320, 320, 384, 640])

    def test_the_report_and_the_log_hold_no_question_or_gold(self):
        self.build()
        text = (self.root / "out" / "report.json").read_text("utf-8") + self.output.getvalue()
        for part in ("Who lives", "SELECT", "New York", "sft_train:"):
            self.assertNotIn(part, text)

    def test_reading_sheet(self):
        self.build()
        rows = list(csv.reader(io.StringIO((self.root / "out" / "trace_sheet.csv").read_text("utf-8-sig"), newline="")))
        self.assertEqual((len(rows), rows[0]), (51, list(screen_data.SHEET_HEAD)))
        source = [json.loads(line) for line in self.sft.read_bytes().split(b"\n") if line]
        lines = [int(row[0]) for row in rows[1:]]
        self.assertEqual(lines, sorted(set(lines)))
        self.assertFalse({1, 2, 4} & set(lines))
        for row in rows[1:]:
            item = source[int(row[0])]
            self.assertEqual(row[1:4] + row[5:], [item["db_id"], item["question"], item["answer"], "", "", "", ""])
            self.assertTrue(row[4].startswith("tables: "))

    def test_qa_zip_rebuilds_the_schema_file(self):
        self.build()
        with zipfile.ZipFile(self.root / "out" / "qa.zip") as z:
            self.assertEqual(set(z.namelist()), {
                "sft_schema.jsonl", "sft_trace.jsonl", "trace_sheet.csv", "report.json", "databases/shop.json",
                "train_sqlite_master.json", *(f"descriptions/shop/{n}.csv" for n in ("Person", "sale", "visit"))})
            saved = json.loads(z.read("databases/shop.json"))
            self.assertIn("sqlite_sequence", [name for _, name, _, _ in json.loads(z.read("train_sqlite_master.json"))["shop"]])
        for (line, matched), row in zip(saved["matched"].items(), self.read("sft_schema.jsonl"), strict=True):
            self.assertEqual(rich_schema.schema_text(saved["parts"], matched), row["schema"], line)


class JointWorld(World):
    """60 rows of `shop`. Four of them are long: with the richer text they reach the limit of 3,072 tokens exactly with all
    parts (56), without values (57), without descriptions (58), and never (59). The control drops these four."""

    def runTest(self):
        """Lets another module use this world without a test of its own."""

    def setUp(self):
        super().setUp()
        # A description longer than an outline: row 57 then still fits with its outline, without descriptions.
        (self.folder / "Person.csv").write_text(HEAD + "name,,\"full, name" + " of the person" * 10 + "\"\n", encoding="utf-8")
        self.sft = self.root / "sft.jsonl"
        self.lengths = screen_data.Lengths(WordTokenizer())
        self.write()

    def row(self, line, words=0, gold="SELECT name FROM person WHERE city = 'New York'", db_id="shop"):
        return dict(question_id=f"sft_train:{line}", db_id=db_id, question=f"{QUESTION} No {line + 100}" + " x" * words,
                    evidence="", schema=schema_ddl(str(self.root / "db" / "shop.sqlite")), answer=gold)

    def sizes(self, row):
        """Tokens of the example after each step of the rule."""
        parts = rich_schema.build_parts(self.connection, self.schema, self.folder)
        matched = rich_schema.match_values(self.connection, self.schema, [(row["question"], "")])[0]
        return [self.lengths(dict(row, schema=rich_schema.schema_text(parts, matched, **options)))[0] for _, options in rich_schema.STEPS]

    def write(self, *more, gold="SELECT name FROM person WHERE city = 'New York'"):
        full, no_values, names = self.sizes(self.row(0))
        words = (3072 - full, 3072 - no_values, 3072 - names, 3073 - names)
        self.rows = [self.row(line, gold=gold) for line in range(56)] + [self.row(56 + i, n, gold) for i, n in enumerate(words)]
        self.rows[1]["answer"], self.rows[2]["answer"] = "SELECT * FROM person", "SELECT nope FROM person"
        self.rows += more
        self.sft.write_bytes(screen_data.jsonl(self.rows))

    def inputs(self, expected, out):
        return (self.sft, screen_data.dataset_fingerprint(self.sft), expected, self.root / "data", self.root / "db",
                self.root / "bird", WordTokenizer(), self.root / out, dict(commit="c"))

    def joint(self, out="joint", expected=(56, 4), **changes):
        """Both commands: the files of the two screens, then the joint files."""
        with contextlib.redirect_stdout(io.StringIO()) as self.output:
            if not (self.root / "screens").exists():
                screen_data.build(*self.inputs(expected, "screens"))
            path = self.root / "screens" / screen_data.SCHEMA_FILE
            last = dict(dict(schema_path=path, schema_sha256=screen_data.dataset_fingerprint(path)), **changes)
            return screen_data.build_joint(*self.inputs(expected, out), **last)

    def read(self, name, out="joint"):
        return {int(row["question_id"].split(":")[1]): row for row in screen_data.read_jsonl(self.root / out / name)}


class TestJoint(JointWorld):
    PLAIN, TRACE = screen_data.JOINT_FILE, screen_data.JOINT_TRACE_FILE
    SCHEMA_TRACE, LEN_TRACE = screen_data.SCHEMA_TRACE_FILE, screen_data.LEN3072_TRACE_FILE

    def test_the_rule_drops_values_then_descriptions_then_the_row(self):
        for line, over in ((56, 0), (57, 1), (58, 2), (59, 3)):
            self.assertEqual(sum(size > 3072 for size in self.sizes(self.rows[line])), over)
            self.assertGreater(self.lengths(self.rows[line])[0], 2048)
        files = self.joint()["files"]
        rows = self.read(self.PLAIN)
        self.assertEqual(list(rows), [*range(59)])  # In the order of the source; 56 to 58 are candidates again, 59 never fits.
        seen = [("example: [" in rows[line]["schema"], "full, name" in rows[line]["schema"]) for line in (0, 56, 57, 58)]
        self.assertEqual(seen, [(True, True), (True, True), (False, True), (False, False)])
        self.assertEqual([self.lengths(rows[line])[0] for line in (56, 57, 58)], [3072] * 3)
        self.assertEqual([dict(row, schema="") for row in rows.values()], [dict(row, schema="") for row in self.rows[:59]])
        report = files[self.PLAIN]
        self.assertEqual({k: report[k] for k in ("rows", "rows_left_out", "rows_left_out_by_database", "rows_the_control_drops",
                                                 "longest_example", "rows_with_outline", "limit", "output_cap")},
                         dict(rows=59, rows_left_out=1, rows_left_out_by_database=dict(shop=1), rows_the_control_drops=3,
                              longest_example=3072, rows_with_outline=0, limit=3072, output_cap=256))
        self.assertEqual(list(report["rows_by_final_step"].values()), [57, 1, 1])
        self.assertEqual(list(report["rows_over_limit_after_step"].values()), [3, 2, 1])
        longest = max(self.lengths(row)[0] - self.lengths(row)[1] for row in rows.values())
        self.assertEqual(report["longest_prompt"], longest)

    def test_the_outline_counts_towards_the_limit_and_is_kept(self):
        report = self.joint()
        plain, trace, old = self.read(self.PLAIN), self.read(self.TRACE), self.read("sft_trace.jsonl", "screens")
        self.assertEqual(list(trace), [*range(58)])  # 58 fits only without its outline.
        self.assertEqual([line for line, row in trace.items() if "think_steps" not in row], [1, 2])
        self.assertEqual({line: row.get("think_steps") for line, row in trace.items() if line < 56},
                         {line: row.get("think_steps") for line, row in old.items()})
        seen = [("example: [" in trace[line]["schema"], "full, name" in trace[line]["schema"]) for line in (0, 56, 57)]
        self.assertEqual(seen, [(True, True), (False, True), (False, False)])
        self.assertTrue(all(self.lengths(row)[0] <= 3072 for row in trace.values()))
        for line in range(56):
            self.assertEqual(trace[line]["schema"], plain[line]["schema"])
        item = report["files"][self.TRACE]
        longest = max(self.lengths(row)[1] for row in trace.values())
        self.assertEqual((item["rows"], item["rows_left_out"], item["rows_with_outline"], item["longest_completion"], item["output_cap"]),
                         (58, 2, 56, longest, screen_data.output_cap(longest)))
        self.assertEqual(report["candidates_without_outline"], dict(unparsable=1, unresolved=1))

    def test_schema_with_trace_holds_the_rows_of_the_control(self):
        # With this limit the control keeps 56 and 57 too: with their outline one loses the values, the other the descriptions.
        limit = self.lengths(self.rows[57])[0]
        with patch.object(screen_data, "CONTROL_TOKENS", limit):
            item = self.joint(expected=(58, 2))["files"][self.SCHEMA_TRACE]
        rows, three = self.read(self.SCHEMA_TRACE), self.read(self.TRACE)
        self.assertEqual(rows, {line: three[line] for line in range(58)})  # Same rule, other candidates.
        seen = [("example: [" in rows[line]["schema"], "full, name" in rows[line]["schema"]) for line in (0, 56, 57)]
        self.assertEqual(seen, [(True, True), (False, True), (False, False)])
        self.assertEqual([item[k] for k in ("candidates", "rows", "rows_left_out", "rows_the_control_drops", "rows_with_outline")],
                         [58, 58, 0, 0, 56])

    def test_schema_with_trace_leaves_out_a_row_that_never_fits(self):
        limit = self.lengths(self.rows[58])[0]
        with patch.object(screen_data, "CONTROL_TOKENS", limit):
            item = self.joint(expected=(59, 1))["files"][self.SCHEMA_TRACE]
        self.assertEqual(list(self.read(self.SCHEMA_TRACE)), [*range(58)])  # 58 fits only without its outline.
        self.assertEqual((item["candidates"], item["rows_left_out_by_database"]), (59, dict(shop=1)))

    def test_len3072_with_trace_keeps_the_schema_of_the_control(self):
        # 0 fits with its outline to the token, 3 by one token not; neither is shortened.
        for line, over in ((0, 0), (3, 1)):
            row = self.rows[line]
            outline = screen_data.build_trace({line: row}, self.root / "db", self.lengths, limit=10 ** 9)[0][line]
            row["question"] += " x" * (3072 - self.lengths(outline)[0] + over)
        self.sft.write_bytes(screen_data.jsonl(self.rows))
        item = self.joint(expected=(54, 6))["files"][self.LEN_TRACE]
        rows, source = self.read(self.LEN_TRACE), dict(enumerate(self.rows))
        fits = [line for line in range(60) if line != 3 and line in rows]
        self.assertEqual(list(rows), fits)
        self.assertEqual(self.lengths(rows[0])[0], 3072)
        for line, row in rows.items():
            self.assertEqual({k: v for k, v in row.items() if k != "think_steps"}, source[line])
        self.assertEqual([line for line, row in rows.items() if "think_steps" not in row], [1, 2])
        self.assertTrue(all(self.lengths(row)[0] <= 3072 for row in rows.values()))
        self.assertEqual([item[k] for k in ("candidates", "rows", "longest_example", "rows_left_out")], [60, len(rows), 3072, 60 - len(rows)])

    def test_a_name_in_single_quotes_does_not_stop_the_build(self):
        self.rows[56]["answer"] = "SELECT T1.'name' FROM person AS T1"  # Only the joint files hold this row.
        self.sft.write_bytes(screen_data.jsonl(self.rows))
        report = self.joint()
        self.assertEqual(self.read(self.TRACE)[56]["think_steps"], "tables: person\njoins: none\ncolumns: person.name")
        self.assertEqual([report["files"][name]["rows"] for name in (self.PLAIN, self.TRACE)], [59, 58])
        self.assertEqual(report["candidates_without_outline"], dict(unparsable=1, unresolved=1))

    def test_a_long_completion_raises_the_output_cap(self):
        self.rows[0]["answer"] = f"SELECT name FROM person WHERE id IN ({', '.join(['1'] * 200)})"
        self.sft.write_bytes(screen_data.jsonl(self.rows))
        files = self.joint()["files"]
        found = [(files[name]["longest_completion"], files[name]["output_cap"]) for name in (self.PLAIN, self.TRACE)]
        screen = json.loads((self.root / "screens" / "report.json").read_text("utf-8"))["trace"]
        self.assertEqual([*found, (screen["longest_completion"], screen["output_cap"])], [(423, 576), (438, 576), (438, 576)])

    def test_the_trainer_keeps_every_row_in_both_formats(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed")
        from src.training.train_sft_generator import run_sft_training
        files = self.joint()["files"]
        row = self.read(self.PLAIN)[56]  # At the limit as v2 and over it as v2chat: the trainer limits the v2 text only.
        chat = screen_data.CompletionOnlyDataCollator(WordTokenizer(), max_length=10 ** 9, prompt_format="v2chat").encode_example(row)
        self.assertEqual(self.lengths(row)[0], 3072)
        self.assertGreater(len(chat["input_ids"]), 3072)
        model = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=8), parameters=lambda: [])
        for name, item in files.items():
            for prompt_format in ("v2", "v2chat"):
                for expected, message in ((item["rows"], "after the filter"), (item["rows"] + 1, f"^{item['rows']} rows fit max_length")):
                    with self.subTest(name, prompt_format=prompt_format), self.assertRaisesRegex(ValueError, message), \
                            patch.dict(os.environ, PROMPT_FORMAT=prompt_format, SFT_EXPECTED_ROWS=str(expected)), \
                            patch("src.training.jepa_module.LLM_JEPAPredictor", side_effect=ValueError("after the filter")):
                        run_sft_training(data_path=str(self.root / "joint" / name), output_dir=str(self.root / "train"), model=model,
                                         tokenizer=WordTokenizer(), device="cpu", max_length=3072, max_steps=1)

    def test_rows_of_the_schema_screen_keep_their_text(self):
        # With this limit the control keeps row 56 too; with its outline that row loses the values.
        limit = self.lengths(self.rows[56])[0]
        with patch.object(screen_data, "CONTROL_TOKENS", limit):
            files = self.joint(expected=(57, 3))["files"]
        screen, plain, trace = self.read(screen_data.SCHEMA_FILE, "screens"), self.read(self.PLAIN), self.read(self.TRACE)
        self.assertEqual(list(screen), [*range(57)])
        self.assertEqual({line: plain[line] for line in screen}, screen)
        self.assertEqual([line for line in screen if trace[line]["schema"] != screen[line]["schema"]], [56])
        self.assertEqual([files[name]["rows_with_the_text_of_the_schema_screen"] for name in (self.PLAIN, self.TRACE)], [57, 56])

    def test_a_row_that_cannot_be_measured_is_not_left_out(self):
        del self.rows[59]["answer"]
        rows = {59: self.rows[59]}
        texts = dict(shop=screen_data.database_texts("shop", rows, self.root / "db", self.root / "bird"))
        with self.assertRaisesRegex(ValueError, "requires answer"):
            screen_data.build_schema(rows, texts, self.lengths, leave_out=True)

    def test_a_changed_gold_changes_no_schema_text(self):
        self.joint("a")
        self.write(gold="SELECT city FROM person WHERE name = 'Ann Lee'")  # As many tokens, so the same steps.
        with contextlib.redirect_stdout(io.StringIO()):
            screen_data.build(*self.inputs((56, 4), "screens_b"))
        path = self.root / "screens_b" / screen_data.SCHEMA_FILE
        self.joint("b", schema_path=path, schema_sha256=screen_data.dataset_fingerprint(path))
        for name in (self.PLAIN, self.TRACE, self.SCHEMA_TRACE, self.LEN_TRACE):
            a, b = self.read(name, "a"), self.read(name, "b")
            self.assertEqual({line: row["schema"] for line, row in a.items()}, {line: row["schema"] for line, row in b.items()})
            self.assertFalse([line for line, row in b.items() if "in question: ['Ann Lee']" in row["schema"]])
            self.assertNotEqual(a[0]["answer"], b[0]["answer"])

    def test_a_held_out_database_stops_the_build(self):
        manifest = self.root / "data" / "manifest.json"
        for held in ("cala", "calb", "devdb"):  # One long row: the control drops it, so the first builder does not stop.
            self.write(self.row(60, 3000, db_id=held))
            with self.subTest(held), self.assertRaisesRegex(SystemExit, f"Held-out databases.*{held}"):
                self.joint(expected=(56, 5))
        manifest.write_text(json.dumps(dict(cal_a_db_ids=[], cal_b_db_ids=["y"])))
        with self.assertRaisesRegex(SystemExit, "held-out databases are not known"):
            self.joint(expected=(56, 5))
        self.assertFalse((self.root / "joint").exists())

    def test_another_input_stops_before_anything_is_written(self):
        self.joint("first")
        for message, change in (("sft_schema.jsonl differs from the frozen sha256", dict(schema_sha256="0" * 64)),
                                ("56 rows kept, 4 dropped", dict(expected=(57, 3)))):
            with self.assertRaisesRegex(SystemExit, message):
                self.joint(**change)
        self.sft.write_bytes(self.sft.read_bytes() + b"\n")
        with patch.object(screen_data, "dataset_fingerprint", return_value="other"), self.assertRaisesRegex(SystemExit, "sft.jsonl differs"):
            screen_data.build_joint(self.sft, "0" * 64, *self.inputs((56, 4), "joint")[2:], schema_path="x", schema_sha256="other")
        self.assertFalse((self.root / "joint").exists())

    def test_a_cut_build_goes_on_and_a_finished_one_is_only_read(self):
        whole, real = self.joint("whole"), screen_data.build_schema

        def cut(*args, **kwargs):
            if (self.root / "joint" / self.PLAIN).exists():
                raise RuntimeError("cut")
            return real(*args, **kwargs)
        with patch.object(screen_data, "build_schema", cut), self.assertRaises(RuntimeError):
            self.joint()
        self.assertFalse((self.root / "joint" / "report.json").exists())
        with patch.object(screen_data, "database_texts", side_effect=AssertionError("scanned again")):
            self.assertEqual(self.joint(), whole)
        for name in (self.PLAIN, self.TRACE, self.SCHEMA_TRACE, self.LEN_TRACE, "report.json"):
            self.assertEqual(*[(self.root / out / name).read_bytes() for out in ("joint", "whole")])
        (self.root / "joint" / "qa.zip").unlink()
        with patch.object(screen_data, "build_trace", side_effect=AssertionError("built again")):
            self.assertEqual(self.joint(), whole)
        with zipfile.ZipFile(self.root / "joint" / "qa.zip") as z:
            self.assertLessEqual({self.PLAIN, self.TRACE, self.SCHEMA_TRACE, self.LEN_TRACE, "report.json", "databases/shop.json"}, set(z.namelist()))
        (self.root / "joint" / self.TRACE).write_bytes(b"other")
        with self.assertRaisesRegex(SystemExit, "differs from its report"):
            self.joint()

    def test_the_report_and_the_log_hold_no_question_or_gold(self):
        self.joint()
        text = (self.root / "joint" / "report.json").read_text("utf-8") + self.output.getvalue()
        for part in ("Who lives", "SELECT", "New York", "sft_train:"):
            self.assertNotIn(part, text)


class TestCommand(World):
    def test_one_folder_per_commit_and_only_a_clean_one(self):
        (self.root / "drive").mkdir()
        calls, clean = [], dict(commit="a" * 40, dirty=False, code_hash="h")

        def build(sft, sha, expected, data, db_dir, bird, tokenizer, out, provenance):
            calls.append((sha[:8], expected, out.relative_to(self.root / "drive").as_posix(), provenance, tokenizer))
            for name in ("report.json", "qa.zip"):
                (out / name).write_text("{}")
            return {}
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name, revision: (name, revision[:7]))
        bird = self.root / "local_bird"

        def unpack(drive_root):
            bird.mkdir()

        def run(provenance=clean):
            with patch.multiple(build_screen_data, build=build, code_provenance=lambda: dict(provenance), LOCAL_BIRD_ROOT=str(bird),
                                LOCAL_DB_DIR=str(self.root / "local_db"), ensure_databases=unpack), \
                    patch.dict(sys.modules, transformers=transformers), contextlib.redirect_stdout(io.StringIO()) as output, \
                    patch.object(sys, "argv", ["build", "--drive-root", str(self.root / "drive")]):
                build_screen_data.main()
            return output.getvalue()
        with self.assertRaisesRegex(SystemExit, "dirty"):
            run(dict(clean, dirty=True))
        bird.mkdir()  # Left by a cut unpacking.
        (bird / "half").write_text("x")
        self.assertIn("SCREEN_DATA_DONE", run())
        self.assertFalse((bird / "half").exists())
        run()  # Finished: no database, no tokenizer.
        expected = ("688eda7a", (6697, 942), "runs/m7-m32-data-seed42/" + "a" * 12, dict(commit="a" * 40, code_hash="h"))
        self.assertEqual(calls, [(*expected, ("Qwen/Qwen2.5-Coder-3B-Instruct", "488639f")), (*expected, None)])

    def test_the_joint_files_get_their_own_folder_and_one_owner(self):
        drive, calls = self.root / "drive", []
        drive.mkdir()
        out = drive / "runs" / "m7-m32-joint-seed42" / ("a" * 12)

        def joint(*args):
            calls.append([arg.relative_to(drive).as_posix() if isinstance(arg, Path) else arg for arg in args])
            for name in ("report.json", "qa.zip"):
                (out / name).write_text("{}")
            return {}
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name, revision: revision[:7])

        def run():
            with patch.multiple(build_screen_data, build=None, build_joint=joint, unpack_databases=lambda root: None,
                                code_provenance=lambda: dict(commit="a" * 40, dirty=False)), \
                    patch.object(run_owner, "SESSION_FILE", self.root / "session"), patch.dict(sys.modules, transformers=transformers), \
                    contextlib.redirect_stdout(io.StringIO()), patch.object(sys, "argv", ["build", "--joint", "--drive-root", str(drive)]):
                build_screen_data.main()
        out.mkdir(parents=True)
        owner = out / "owner.json"
        owner.write_text(json.dumps(dict(session="other", launch="x", heartbeat=time.time())))
        with self.assertRaisesRegex(SystemExit, "REFUSED: another session is running"):
            run()
        self.assertEqual((calls, [path.name for path in out.iterdir()]), ([], ["owner.json"]))
        owner.unlink()
        run()
        self.assertTrue(json.loads(owner.read_text())["released"])
        run()  # Finished: no database, no tokenizer.
        self.assertEqual([call[6] for call in calls], ["488639f", None])
        self.assertEqual([calls[0][i] for i in (0, 2, 3, 7, 8, 9, 10)], [
            "runs/m2-data-seed42/filter/sft_train_filtered.jsonl", (6697, 942), "data", "runs/m7-m32-joint-seed42/" + "a" * 12,
            dict(commit="a" * 40), "runs/m7-m32-data-seed42/47afcf1b0b26/sft_schema.jsonl",
            "121257cc6ea430f2b19754c5568dfc9cea2c25b6bf8047e2da877c3b4b4e3ddd"])


if __name__ == "__main__":
    unittest.main()
