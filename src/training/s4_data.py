"""Prepare S4.4 input from the reviewed S2 source and Pass@4 decisions."""
import json
from pathlib import Path

from src.training.s4_pipeline import sha256


S2_APPROVED_ROWS = 7639
S2_SHA256_PREFIX = "68d90d1df8ac11e5"
S2_FIRST_QUESTION_ID = "grpo_train:0"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def verify_approved_s2_digest(source):
    digest = sha256(source)
    if not digest.startswith(S2_SHA256_PREFIX):
        raise ValueError(f"Wrong S2 GRPO SHA-256: {source}; got {digest}, expected prefix {S2_SHA256_PREFIX}")
    return digest


def read_approved_s2(source):
    rows = list(read_jsonl(source))
    if len(rows) != S2_APPROVED_ROWS:
        raise ValueError(f"Expected {S2_APPROVED_ROWS} approved S2 rows, found {len(rows)}: {source}")
    if rows[0].get("question_id") != S2_FIRST_QUESTION_ID:
        raise ValueError(f"Expected first S2 GRPO question_id {S2_FIRST_QUESTION_ID}: {source}")
    seen = set()
    for row in rows:
        question_id = row.get("question_id")
        if (not isinstance(question_id, str) or not question_id.startswith("grpo_train:")
                or question_id in seen
                or not row.get("db_id") or not row.get("question")
                or not (row.get("SQL") or row.get("sql") or row.get("answer"))):
            raise ValueError(f"Invalid or duplicate S2 record: {question_id!r}")
        seen.add(question_id)
    return rows


def load_verified_s2(source):
    """The approved S2 source is checked in repository entry points."""
    digest = verify_approved_s2_digest(source)
    rows = read_approved_s2(source)
    if sha256(source) != digest:
        raise ValueError("Approved S2 source changed while being read")
    return rows, digest


def with_sft_schema(s2_rows, sft_path):
    """(S2 rows with the schema text of the same row of an SFT file, question ids without such a row).

    Only the field schema is copied: the outline and the answer of the SFT file come from gold."""
    texts = {}
    for row in read_jsonl(sft_path):
        question_id = row["question_id"].replace("sft_train:", "grpo_train:", 1)
        if question_id in texts or not row.get("schema"):
            raise ValueError(f"{sft_path}: duplicate row or row without schema: {row['question_id']!r}")
        texts[question_id] = tuple(row.get(key) or "" for key in ("db_id", "question", "evidence")), row["schema"]
    out, missing = [], set()
    for row in s2_rows:
        same_row, schema = texts.get(row["question_id"], (None, None))
        if same_row is None:
            missing.add(row["question_id"])
        elif same_row != tuple(row.get(key) or "" for key in ("db_id", "question", "evidence")):
            raise ValueError(f"{sft_path}: another question under the number of {row['question_id']!r}")
        out.append(row if same_row is None else dict(row, schema=schema))
    return out, frozenset(missing)


def apply_pass_at_4(s2_rows, signal_path):
    known_ids = {row["question_id"] for row in s2_rows}
    decisions = {}
    for row in read_jsonl(signal_path):
        question_id = row.get("question_id")
        correct = row.get("n_correct")
        if question_id not in known_ids or question_id in decisions:
            raise ValueError(f"Pass@4 ID absent from approved S2 source or duplicated: {question_id!r}")
        if (row.get("n_samples") != 4 or type(correct) is not int or not 0 <= correct <= 4
                or row.get("pass_at_4") != correct / 4 or row.get("keep") is not (0 < correct < 4)):
            raise ValueError(f"Invalid Pass@4 decision for {question_id!r}")
        decisions[question_id] = row["keep"]
    selected = [row for row in s2_rows if decisions.get(row["question_id"], False)]
    if not selected:
        raise ValueError(f"No approved S2 rows passed the signal filter: {signal_path}")
    return selected
