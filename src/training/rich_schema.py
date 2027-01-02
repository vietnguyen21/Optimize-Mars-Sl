"""Schema text of the M32 `schema` screen: column descriptions, two example values, values matched to the question, join keys.

One set of functions for training (full schema) and evaluation (tables of S'). A value is chosen from the database, the
question and the evidence only: no function here takes a gold query. Text and limits are those of the T96 study, except that
sqlite_* tables are skipped before the value limits.
"""
import csv
import io
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

MAX_TOKENS = 3072
VALUE_CHARS = 100  # A longer value is cut, so that one text column cannot fill the prompt.
PHRASE_WORDS, PER_COLUMN, PER_QUESTION = 12, 2, 10
STOP_WORDS = set('a an and are as at be by do does for from has have how in is it its many me most no not of on or please than that the '
                 'their there these this to was were what when where which who whose will with yes true false null name list give all '
                 'each other max min count sum avg'.split())
PIECE = re.compile(r'\w+|[^\w\s]')
# What is dropped, in this order, while a text is too long.
STEPS = (('all parts', {}), ('without values', dict(values=False)),
         ('without values and descriptions', dict(values=False, describe=False)))


def connect(path):
    # cached_statements=0: SQLite calls no authorizer for a statement from the cache (src/training/sql_trace.py).
    connection = sqlite3.connect(f'file:{Path(path).resolve().as_posix()}?mode=ro', uri=True, cached_statements=0)
    connection.text_factory = lambda b: b.decode('utf-8', 'replace')
    return connection


def quote(name):
    return '`' + name.replace('`', '``') + '`'


def literal(value):
    if isinstance(value, bytes):
        return 'BLOB'
    if not isinstance(value, str):
        return repr(value)
    text = ' '.join(value.split())
    return "'" + (text[:VALUE_CHARS] + '...' if len(text) > VALUE_CHARS else text).replace("'", "''") + "'"


def read_schema(connection):
    """[dict(table, columns=[(name, type, pk)], keys=[(column, other table, other column)])] in database order.

    sqlite_* tables are left out: they are in the DDL but are no tables of BIRD."""
    names = [name for name, in connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")
             if not name.lower().startswith('sqlite_')]
    out = [dict(table=table, columns=connection.execute(
        'SELECT name, type, pk FROM pragma_table_info(?) ORDER BY cid', (table,)).fetchall()) for table in names]
    primary = {t['table'].lower(): [c for _, c in sorted((pk, c) for c, _, pk in t['columns'] if pk)] for t in out}
    for t in out:
        links = connection.execute('SELECT seq, "table", "from", "to" FROM pragma_foreign_key_list(?) ORDER BY id, seq', (t['table'],))
        # An empty "to" points at the primary key of the other table.
        keys = [(here, other, there or (primary.get(other.lower(), [])[seq:seq + 1] or [None])[0]) for seq, other, here, there in links]
        t['keys'] = [key for key in keys if key[2]]
    return out


def description_folder(bird_root, db_id):
    """Description folder of a BIRD database, from train (cal-A and cal-B too) or dev; a missing folder stops."""
    folders = [Path(bird_root) / parent / db_id / 'database_description'
               for parent in ('train/train_databases', 'dev_20240627/dev_databases')]
    found = next((folder for folder in folders if folder.is_dir()), None)
    if found is None:
        raise FileNotFoundError(f'{folders[0]} is missing, also in dev_20240627/dev_databases: unpack train.zip and dev.zip '
                                'again. The schema text is not built without descriptions')
    return found


def description_file(folder, table):
    files = {p.stem.strip().lower(): p for p in sorted(Path(folder).glob('*.csv'))}
    return files.get(table.strip().lower())


def descriptions(path):
    """Lower-case column name -> description of BIRD; an unreadable file stops."""
    data = path.read_bytes()
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = data.decode('cp1252')
    rows = csv.reader(io.StringIO(text, newline=''))
    head = [name.strip().lower() for name in next(rows, [])]
    if not {'original_column_name', 'column_description'} <= set(head):
        raise ValueError(f'{path} lacks original_column_name or column_description')
    name, about, out = head.index('original_column_name'), head.index('column_description'), {}
    for row in rows:
        if len(row) > name and row[name].strip():
            out[row[name].strip().lower()] = ' '.join(row[about].split()) if len(row) > about else ''
    return out


def build_parts(connection, schema, folder):
    """Per table: columns (definition, description, first two stored values), primary key, foreign keys.

    A table without its CSV gets no descriptions, as in T96; the line printed here names it."""
    out = []
    for t in schema:
        path, columns = description_file(folder, t['table']), []
        if path is None:
            print(f"No description file for table {t['table']} in {folder}", flush=True)
        about = descriptions(path) if path else {}
        for name, kind, _ in t['columns']:
            c = quote(name)
            # NOT INDEXED: the first two values in storage order, not in the order of an index.
            values = connection.execute(
                f"SELECT DISTINCT {c} FROM {quote(t['table'])} NOT INDEXED WHERE {c} IS NOT NULL LIMIT 2").fetchall()
            columns.append((name, f'{c} {kind}'.rstrip(), about.get(name.strip().lower(), ''), [literal(v) for v, in values]))
        primary = [quote(c) for _, c in sorted((pk, c) for c, _, pk in t['columns'] if pk)]
        out.append((t['table'], columns, primary, t['keys']))
    return out


# --------------------------------------------------------------------------- values matched to the question

def low(text):
    """Lower case for A-Z only, like lower() of SQLite."""
    return re.sub('[A-Z]+', lambda m: m.group().lower(), text).strip()


def phrases(text):
    """Every run of up to PHRASE_WORDS words or marks, lower case."""
    spans, out = [m.span() for m in PIECE.finditer(text)], set()
    for i, (start, _) in enumerate(spans):
        for _, end in spans[i:i + PHRASE_WORDS]:
            phrase = low(text[start:end])
            if (len(phrase) >= 2 and phrase not in STOP_WORDS and re.search(r'\w', phrase)
                    and not re.fullmatch(r'\d{1,2}', phrase)):
                out.add(phrase)
    return out


def scan(connection, schema, wanted):
    """{lower-case text: [(table, column, stored value)]} for the wanted texts; columns of a numeric type are skipped.

    T96 also bounded the stored length by the longest wanted text plus 20. That bound depends on the other questions of
    the call, so it is left out: a row gets the same values in training and evaluation."""
    hits = defaultdict(list)
    connection.execute('PRAGMA temp_store = MEMORY')
    connection.execute('DROP TABLE IF EXISTS temp.wanted')
    connection.execute('CREATE TEMP TABLE wanted (v TEXT PRIMARY KEY) WITHOUT ROWID')
    connection.executemany('INSERT INTO wanted VALUES (?)', ((w,) for w in wanted))
    for t in schema:
        for name, kind, _ in t['columns']:
            if re.search(r'INT|REAL|FLOA|DOUB', kind or '', re.I):
                continue
            c = quote(name)
            for value, in connection.execute(f"SELECT DISTINCT {c} FROM {quote(t['table'])} NOT INDEXED "
                                             f"WHERE typeof({c}) = 'text' AND trim(lower({c})) IN temp.wanted"):
                hits[low(value)].append((t['table'], name, value))
    return hits


def match_values(connection, schema, questions):
    """Per (question, evidence): the stored values shown in its schema text, [(table, column, value)]."""
    asked = [phrases(question) | phrases(evidence or '') for question, evidence in questions]
    hits, out = scan(connection, schema, set().union(*asked)), []
    for wanted in asked:
        found = defaultdict(set)
        for phrase in wanted:
            for table, column, value in hits.get(phrase, ()):
                found[table, column].add(value)
        short = []
        for (table, column), values in found.items():
            ranked = sorted(values, key=lambda v: (-len(v), v))
            # A value inside a longer matched one says nothing more.
            whole = [v for i, v in enumerate(ranked) if not any(low(v) in low(w) and low(v) != low(w) for w in ranked[:i])]
            short += [(table, column, v) for v in whole[:PER_COLUMN]]
        out.append(sorted(sorted(short, key=lambda x: (-len(x[2]), x))[:PER_QUESTION]))
    return out


# --------------------------------------------------------------------------- text

def schema_text(parts, matched=(), tables=None, values=True, describe=True):
    """CREATE TABLE statements with notes, then the join keys. tables: only these (None: all)."""
    found = defaultdict(list)
    for table, column, value in matched:
        found[table, column].append(literal(value))
    shown = [part for part in parts if tables is None or part[0] in tables]
    names, blocks, keys = {part[0].lower() for part in shown}, [], []
    for table, columns, primary, links in shown:
        lines = []
        for name, definition, about, examples in columns:
            notes = [about] if describe and about else []
            if values and examples:
                notes.append(f"example: [{', '.join(examples)}]")
            if values and found[table, name]:
                notes.append(f"in question: [{', '.join(found[table, name])}]")
            lines.append((definition, ', '.join(notes)))
        if primary:
            lines.append((f"PRIMARY KEY ({', '.join(primary)})", ''))
        body = '\n'.join(f"    {definition}{',' if i < len(lines) - 1 else ''}{' -- ' + note if note else ''}"
                         for i, (definition, note) in enumerate(lines))
        blocks.append(f'CREATE TABLE {quote(table)} (\n{body}\n);')
        keys += [f'-- {quote(table)}.{quote(here)} = {quote(other)}.{quote(there)}'
                 for here, other, there in links if other.lower() in names]
    return '\n\n'.join(blocks + (['-- Join keys:\n' + '\n'.join(dict.fromkeys(keys))] if keys else []))


def fitted_text(parts, matched, tables, count_tokens, limit=MAX_TOKENS):
    """(text, name of the step) of the first step of STEPS within the limit; none fits: stop.

    count_tokens(text) measures the whole training example or the whole prompt."""
    for step, options in STEPS:
        text = schema_text(parts, matched, tables, **options)
        if count_tokens(text) <= limit:
            return text, step
    raise ValueError(f'The schema text is over {limit} tokens even without values and descriptions; stop and report')
