"""T98 phase B1: training files of the screens `schema` and `trace` (schema text, outline, builder); no Colab or network."""
import contextlib
import csv
import inspect
import io
import json
import re
import sqlite3
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts import build_screen_data
from scripts.prepare_bird import schema_ddl
from src.training import rich_schema, screen_data, sql_trace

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


if __name__ == "__main__":
    unittest.main()
