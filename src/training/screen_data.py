"""Training files of the M32 screens `schema` and `trace`, built from the SFT file of the control.

Both hold exactly the rows the control keeps at 2,048 tokens, in the same order. `schema` changes only the field "schema";
`trace` only adds "think_steps". See rich_schema.py and sql_trace.py for the two texts.

build_joint writes the files for two or three of `schema`, `len3072` and `trace` (M33 P5, M35), at 3,072 tokens. With
`len3072` every filtered row is a candidate, else the rows the control keeps.
"""
import csv
import io
import json
import math
import os
import random
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

from src.training import rich_schema, sql_trace
from src.training.run_owner import check_owner
from src.training.runtime import dataset_fingerprint, resolve_db
from src.training.train_sft_generator import CompletionOnlyDataCollator

CONTROL_TOKENS = 2048
SCHEMA_FILE, TRACE_FILE, SHEET_FILE, REPORT_FILE = 'sft_schema.jsonl', 'sft_trace.jsonl', 'trace_sheet.csv', 'report.json'
JOINT_FILE, JOINT_TRACE_FILE = 'sft_schema_len3072.jsonl', 'sft_schema_len3072_trace.jsonl'
SCHEMA_TRACE_FILE, LEN3072_TRACE_FILE = 'sft_schema_trace.jsonl', 'sft_len3072_trace.jsonl'
QA_FILE = 'qa.zip'
SHEET_ROWS, SHEET_SEED = 50, 42
SHEET_HEAD = ('dòng (đếm từ 0 trong sft_train_filtered.jsonl)', 'database', 'câu hỏi', 'SQL mẫu', 'dàn ý',
              'đủ bảng chưa?', 'khoá nối đúng chưa?', 'cột gắn đúng bảng không?', 'có thừa gì không?')


def output_cap(longest_completion):
    """max_new_tokens of the trace screen: 1.25 x the longest completion, up to a multiple of 64, at least 256."""
    return max(256, -(-longest_completion * 5 // 256) * 64)


def write_once(path, data):
    """Writes through a temporary name; an existing file must hold the same bytes."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit(f'{path} exists with other content: nothing was overwritten; stop and report')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f'.part-{path.name}')
    part.write_bytes(data)
    check_owner()
    os.replace(part, path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_bytes().split(b'\n') if line]


def jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode('utf-8')


def as_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=1) + '\n').encode('utf-8')


class Lengths:
    """Token counts of training examples, as the trainer encodes them."""

    def __init__(self, tokenizer):
        self.collator = CompletionOnlyDataCollator(tokenizer, max_length=10 ** 9)

    def __call__(self, row):
        """(whole example, completion)."""
        item = self.collator.encode_example(row)
        return len(item['input_ids']), len(item['input_ids']) - item['pred_position'] - 1


def database_texts(db_id, rows, db_dir, bird_root):
    """Schema parts of one database and the matched values of its rows; rows = {line: row}. Reads no answer."""
    connection = rich_schema.connect(resolve_db(db_dir, db_id))
    try:
        schema = rich_schema.read_schema(connection)
        parts = rich_schema.build_parts(connection, schema, rich_schema.description_folder(bird_root, db_id))
        matched = rich_schema.match_values(connection, schema, [(row['question'], row.get('evidence')) for row in rows.values()])
    finally:
        connection.close()
    return dict(db_id=db_id, parts=parts, matched={str(line): values for line, values in zip(rows, matched)})


def build_trace(rows, db_dir, lengths, limit=None):
    """({line: row with its outline, or unchanged}, counts); rows = {line: row}. limit: of a whole example, CONTROL_TOKENS."""
    connections, out, longest = {}, {}, 0
    counts = dict(with_trace=0, unparsable=0, unresolved=0, over_2048=0)
    try:
        for line, row in rows.items():
            if row['db_id'] not in connections:
                connection = rich_schema.connect(resolve_db(db_dir, row['db_id']))
                connections[row['db_id']] = connection, rich_schema.read_schema(connection)
            connection, schema = connections[row['db_id']]
            try:
                new = dict(row, think_steps=sql_trace.trace(row['answer'], schema, connection))
                cause = 'with_trace' if lengths(new)[0] <= (limit or CONTROL_TOKENS) else 'over_2048'
            except sql_trace.Unparsable:
                cause = 'unparsable'
            except sql_trace.Unresolved:
                cause = 'unresolved'
            counts[cause] += 1
            out[line] = new if cause == 'with_trace' else row
            longest = max(longest, lengths(out[line])[1])
    finally:
        for connection, _ in connections.values():
            connection.close()
    return out, dict(counts, longest_completion=longest, output_cap=output_cap(longest))


def build_schema(rows, texts, lengths, limit=rich_schema.MAX_TOKENS, leave_out=False):
    """({line: row with the richer schema}, counts); texts = {db_id: database_texts(...)}.

    A row over the limit after every step stops the build, or is left out with leave_out."""
    out, steps, over = {}, {name: 0 for name, _ in rich_schema.STEPS}, {name: 0 for name, _ in rich_schema.STEPS}
    longest = 0
    for line, row in rows.items():
        sizes, saved = [], texts[row['db_id']]

        def count(text):
            sizes.append(lengths(dict(row, schema=text))[0])
            return sizes[-1]
        try:
            text, step = rich_schema.fitted_text(saved['parts'], saved['matched'][str(line)], None, count, limit)
        except ValueError:
            if not leave_out or len(sizes) < len(rich_schema.STEPS):  # Fewer sizes: the row could not be measured.
                raise
            step = None
        for name, size in zip(over, sizes):
            over[name] += size > limit
        if step is None:
            continue
        out[line] = dict(row, schema=text)
        steps[step] += 1
        longest = max(longest, sizes[-1])
    return out, {'rows_over_limit_after_step': over, 'rows_by_final_step': steps, 'limit': limit, 'longest_example': longest}


def build_plain(rows, lengths, limit=rich_schema.MAX_TOKENS):
    """As build_schema with leave_out, but the schema text of the control stays, so only a whole row can be left out."""
    sizes = {line: lengths(row)[0] for line, row in rows.items()}
    out = {line: row for line, row in rows.items() if sizes[line] <= limit}
    return out, {'rows_over_limit_after_step': {'schema of the control': len(rows) - len(out)},
                 'rows_by_final_step': {'schema of the control': len(out)}, 'limit': limit,
                 'longest_example': max(sizes[line] for line in out)}


def trace_sheet(rows):
    """CSV for the reader: SHEET_ROWS random rows with an outline; training rows only."""
    lines = sorted(random.Random(SHEET_SEED).sample([line for line, row in rows.items() if row.get('think_steps')], SHEET_ROWS))
    text = io.StringIO(newline='')
    writer = csv.writer(text)
    writer.writerow(SHEET_HEAD)
    for line in lines:
        row = rows[line]
        writer.writerow([line, row['db_id'], row['question'], row['answer'], row['think_steps'], '', '', '', ''])
    return text.getvalue().encode('utf-8-sig')  # The mark makes Excel read UTF-8.


def held_out_databases(data_dir, bird_root):
    """cal-A, cal-B and BIRD-dev databases: none may be in a training file."""
    manifest = json.loads((Path(data_dir) / 'manifest.json').read_text('utf-8'))
    dev = [p.name for p in (Path(bird_root) / 'dev_20240627' / 'dev_databases').iterdir() if p.is_dir()]
    if not (manifest['cal_a_db_ids'] and manifest['cal_b_db_ids'] and dev):
        raise SystemExit('The held-out databases are not known: check manifest.json and the unpacked dev.zip')
    return {*manifest['cal_a_db_ids'], *manifest['cal_b_db_ids'], *dev}


def write_qa_zip(path, out, report, db_dir, bird_root):
    """Everything needed to rebuild both files without the 32 GB of databases."""
    part, ddl = path.with_name(f'.part-{path.name}'), {}
    with zipfile.ZipFile(part, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in (*report['files'], REPORT_FILE):
            z.write(out / name, name)
        for db_id in report['databases']:
            z.write(out / 'databases' / f'{db_id}.json', f'databases/{db_id}.json')
            for file in sorted(rich_schema.description_folder(bird_root, db_id).glob('*.csv')):
                z.write(file, f'descriptions/{db_id}/{file.name}')
            connection = rich_schema.connect(resolve_db(db_dir, db_id))
            ddl[db_id] = connection.execute('SELECT type, name, tbl_name, sql FROM sqlite_master').fetchall()
            connection.close()
        z.writestr('train_sqlite_master.json', as_json(ddl))
    os.replace(part, path)


def finished_report(out, provenance, db_dir, bird_root):
    """Report of a finished folder after a check of its files; None when the build is not finished."""
    if not (out / REPORT_FILE).exists():
        return None
    report = json.loads((out / REPORT_FILE).read_text('utf-8'))
    wrong = [name for name, item in report['files'].items() if dataset_fingerprint(out / name) != item['sha256']]
    if wrong or report['code'] != provenance:
        raise SystemExit(f'{out} differs from its report ({", ".join(wrong) or "code"}): stop and report')
    if not (out / QA_FILE).exists():
        write_qa_zip(out / QA_FILE, out, report, db_dir, bird_root)
    return report


def read_frozen(path, sha256):
    if dataset_fingerprint(path) != sha256:
        raise SystemExit(f'{path} differs from the frozen sha256; stop and report')
    return read_jsonl(path)


def control_rows(source, expected, lengths):
    """{line: row} of the rows the control keeps; expected = (rows it keeps, rows it drops)."""
    rows = {line: row for line, row in enumerate(source) if lengths(row)[0] <= CONTROL_TOKENS}
    if (len(rows), len(source) - len(rows)) != tuple(expected):
        raise SystemExit(f'{len(rows)} rows kept, {len(source) - len(rows)} dropped at {CONTROL_TOKENS} tokens, '
                         f'expected {tuple(expected)}; stop and report')
    return rows


def rows_by_database(rows, data_dir, db_dir, bird_root):
    """{db_id: {line: row}}; stops at a held-out database, a missing description folder or another schema."""
    from scripts.prepare_bird import schema_ddl
    by_db = {}
    for line, row in rows.items():
        by_db.setdefault(row['db_id'], {})[line] = row
    leaked = held_out_databases(data_dir, bird_root) & set(by_db)
    if leaked:
        raise SystemExit(f'Held-out databases in the training file: {sorted(leaked)}; stop and report')
    for db_id, group in by_db.items():
        rich_schema.description_folder(bird_root, db_id)  # Missing: stop here, not after the long part.
        if {row['schema'] for row in group.values()} != {schema_ddl(resolve_db(db_dir, db_id))}:
            raise SystemExit(f'The schema of {db_id} in the training file differs from its database; stop and report')
    return by_db


def saved_texts(by_db, out, db_dir, bird_root):
    """{db_id: database_texts(...)}, each written to the folder, so that a later launch reads it back."""
    texts = {}
    for i, db_id in enumerate(sorted(by_db), 1):
        saved = out / 'databases' / f'{db_id}.json'
        if not saved.exists():
            print(f'values of database {i}/{len(by_db)}: {db_id}', flush=True)
            write_once(saved, as_json(database_texts(db_id, by_db[db_id], db_dir, bird_root)))
        texts[db_id] = json.loads(saved.read_text('utf-8'))
    return texts


def build(sft_path, sft_sha256, expected, data_dir, db_dir, bird_root, tokenizer, out_dir, provenance):
    """Writes both files, the reading sheet, the report and the zip for qa into out_dir; returns the report.

    expected = (rows the control keeps, rows it drops). A finished folder is only read. After a cut the databases already
    scanned are read back; every other file is built again and must come out identical."""
    out = Path(out_dir)
    report = finished_report(out, provenance, db_dir, bird_root)
    if report:
        return report
    source, lengths = read_frozen(sft_path, sft_sha256), Lengths(tokenizer)
    rows = control_rows(source, expected, lengths)
    by_db = rows_by_database(rows, data_dir, db_dir, bird_root)

    print(f'{len(rows)} rows, {len(by_db)} databases; building {TRACE_FILE}', flush=True)
    trace_rows, trace_counts = build_trace(rows, db_dir, lengths)
    write_once(out / TRACE_FILE, jsonl(trace_rows.values()))
    write_once(out / SHEET_FILE, trace_sheet(trace_rows))
    texts = saved_texts(by_db, out, db_dir, bird_root)
    print(f'building {SCHEMA_FILE}', flush=True)
    schema_rows, schema_counts = build_schema(rows, texts, lengths)
    write_once(out / SCHEMA_FILE, jsonl(schema_rows.values()))

    no_csv = [f'{db_id}.{part[0]}' for db_id, saved in texts.items() for part in saved['parts']
              if rich_schema.description_file(rich_schema.description_folder(bird_root, db_id), part[0]) is None]
    files = {name: dict(rows=n, sha256=dataset_fingerprint(out / name)) for name, n in (
        (SCHEMA_FILE, len(schema_rows)), (TRACE_FILE, len(trace_rows)), (SHEET_FILE, SHEET_ROWS))}
    report = dict(code=provenance, input=dict(sha256=sft_sha256, rows=len(source), kept=len(rows), dropped=len(source) - len(rows)),
                  sqlite=sqlite3.sqlite_version, files=files, schema=dict(schema_counts, tables_without_description_file=no_csv),
                  trace=trace_counts, databases=sorted(by_db))
    write_once(out / REPORT_FILE, as_json(report))
    write_qa_zip(out / QA_FILE, out, report, db_dir, bird_root)
    return report


def build_joint(sft_path, sft_sha256, expected, data_dir, db_dir, bird_root, tokenizer, out_dir, provenance,
                schema_path, schema_sha256):
    """As build, for the four sets of two or three of `schema`, `len3072` and `trace`. schema_path: the file of the
    `schema` screen, read only to count the rows that keep its text.

    The outline counts towards the limit and is never dropped: M33 P5 names values, descriptions, then the row."""
    out = Path(out_dir)
    report = finished_report(out, provenance, db_dir, bird_root)
    if report:
        return report
    source, lengths = read_frozen(sft_path, sft_sha256), Lengths(tokenizer)
    control = control_rows(source, expected, lengths)
    screen = dict(zip(control, read_frozen(schema_path, schema_sha256), strict=True))
    rows = dict(enumerate(source))
    by_db = rows_by_database(rows, data_dir, db_dir, bird_root)

    print(f'{len(rows)} rows, {len(by_db)} databases', flush=True)
    traced, trace_counts = build_trace(rows, db_dir, lengths, limit=math.inf)
    texts, files = saved_texts(by_db, out, db_dir, bird_root), {}
    for name, candidates in ((JOINT_FILE, rows), (JOINT_TRACE_FILE, traced),
                             (SCHEMA_TRACE_FILE, {line: traced[line] for line in control}), (LEN3072_TRACE_FILE, traced)):
        print(f'building {name}', flush=True)
        built, counts = (build_plain(candidates, lengths) if name == LEN3072_TRACE_FILE else
                         build_schema(candidates, texts, lengths, leave_out=True))
        write_once(out / name, jsonl(built.values()))
        sizes = [lengths(row) for row in built.values()]
        longest = max(completion for _, completion in sizes)
        left_out = Counter(row['db_id'] for line, row in candidates.items() if line not in built)
        files[name] = dict(
            counts, candidates=len(candidates), rows=len(built), sha256=dataset_fingerprint(out / name), rows_left_out=left_out.total(),
            rows_left_out_by_database=dict(sorted(left_out.items())), rows_the_control_drops=len(built.keys() - control.keys()),
            rows_with_the_text_of_the_schema_screen=sum(built[line]['schema'] == row['schema'] for line, row in screen.items() if line in built),
            rows_with_outline=sum('think_steps' in row for row in built.values()),
            longest_prompt=max(whole - completion for whole, completion in sizes),
            longest_completion=longest, output_cap=output_cap(longest))
    report = dict(code=provenance, input=dict(sha256=sft_sha256, rows=len(source), schema_screen_sha256=schema_sha256),
                  sqlite=sqlite3.sqlite_version, files=files,
                  candidates_without_outline={cause: trace_counts[cause] for cause in ('unparsable', 'unresolved')},
                  databases=sorted(by_db))
    write_once(out / REPORT_FILE, as_json(report))
    write_qa_zip(out / QA_FILE, out, report, db_dir, bird_root)
    return report
