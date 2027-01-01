"""Build the Spider files of T105 from the official spider_data.zip (sha256 checked).

  spider_test.jsonl    the 2,147 questions of test.json, in its order
  spider_smoke.jsonl   the first question of each of the 20 dev databases, in the order of dev.json
  spider_manifest.json counts, database ids, sha256, the rows of test.json that differ from test_gold.sql
  <db-dir>/<db_id>.sqlite  the databases of these questions only

Row: db_id, question, evidence (empty), SQL (the `query` of the archive). The outputs hold gold SQL: never commit them.

Usage:
  python scripts/prepare_spider.py --zip spider_data.zip --data-dir <spider data> --db-dir /content/spider_db
"""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.eval_s53_stats import read_jsonl_lf  # noqa: E402

ZIP_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
# split: (rows, databases, sha256 of <split>.jsonl)
SPIDER_SPLITS: Dict[str, Tuple[int, int, str]] = {
    "spider_test": (2147, 40, "f9cc43e07c41728db024d619b4c82199621a27f1eb962be602443a84a7d3c754"),
    "spider_smoke": (20, 20, "cffaf487bcc98e9ad7ceb2b210b29cb63f32fb018aa8439318d16f7a3873501c"),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_rows(path: Path, split: str) -> Tuple[List[Dict[str, Any]], str]:
    """Rows and sha256 of a Spider file; raises if it is not the pinned one."""
    rows, sha = read_jsonl_lf(Path(path)), sha256_file(path)
    found, expected = (len(rows), len({row["db_id"] for row in rows}), sha), SPIDER_SPLITS[split]
    if found != expected:
        raise ValueError(f"{path} is not the pinned {split} file: (rows, databases, sha256) = {found}, expected {expected}")
    return rows, sha


def gold_differences(test: List[Dict[str, Any]], gold_sql: str) -> List[Dict[str, Any]]:
    """Rows of test.json whose query or database differs from the same line of test_gold.sql."""
    lines = gold_sql.removesuffix("\n").split("\n")
    if len(lines) != len(test):
        raise ValueError(f"test_gold.sql has {len(lines)} lines, test.json has {len(test)} rows")
    found = []
    for index, (row, line) in enumerate(zip(test, lines)):
        query, _, db_id = line.rpartition("\t")
        if (row["query"].strip(), row["db_id"]) != (query.strip(), db_id.strip()):
            found.append({"index": index, "db_id": row["db_id"], "test_json": row["query"],
                          "test_gold_sql": query, "test_gold_db_id": db_id.strip()})
    return found


def prepare(zip_path: Path, data_dir: Path, db_dir: Path) -> Dict[str, Any]:
    zip_sha = sha256_file(zip_path)
    if zip_sha != ZIP_SHA256:
        raise ValueError(f"{zip_path} has sha256 {zip_sha}, expected {ZIP_SHA256}")
    data_dir, db_dir = Path(data_dir), Path(db_dir)
    with zipfile.ZipFile(zip_path) as archive:
        test = json.loads(archive.read("spider_data/test.json"))
        first_by_db: Dict[str, Dict[str, Any]] = {}
        for row in json.loads(archive.read("spider_data/dev.json")):
            first_by_db.setdefault(row["db_id"], row)
        sources = {"spider_test": (test, "test_database"), "spider_smoke": (list(first_by_db.values()), "database")}
        members = {row["db_id"]: f"spider_data/{folder}/{row['db_id']}/{row['db_id']}.sqlite"
                   for rows, folder in sources.values() for row in rows}
        # Some BIRD databases may share a name with a Spider one: never write into another database folder.
        foreign = sorted(path.name for path in db_dir.glob("*.sqlite") if path.stem not in members)
        if foreign:
            raise ValueError(f"{db_dir} holds databases that are not part of these files: {foreign[:3]}")

        data_dir.mkdir(parents=True, exist_ok=True)
        db_dir.mkdir(parents=True, exist_ok=True)
        manifest: Dict[str, Any] = {"zip_sha256": zip_sha, "files": {}}
        for split, (rows, _) in sources.items():
            path = data_dir / f"{split}.jsonl"
            path.write_bytes("".join(json.dumps(
                {"db_id": row["db_id"], "question": row["question"], "evidence": "", "SQL": row["query"]},
                ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))  # Bytes: LF on Windows too.
            _, sha = verified_rows(path, split)
            db_ids = sorted({row["db_id"] for row in rows})
            manifest["files"][path.name] = {"rows": len(rows), "databases": len(db_ids), "sha256": sha, "db_ids": db_ids}
        for db_id, member in members.items():
            (db_dir / f"{db_id}.sqlite").write_bytes(archive.read(member))
        manifest["differs_from_test_gold_sql"] = gold_differences(
            test, archive.read("spider_data/test_gold.sql").decode("utf-8"))
    (data_dir / "spider_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--db-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    manifest = prepare(args.zip, args.data_dir, args.db_dir)
    for name, entry in manifest["files"].items():
        print(name, entry["rows"], "rows", entry["databases"], "databases", entry["sha256"])
    print("rows that differ from test_gold.sql:", [row["index"] for row in manifest["differs_from_test_gold_sql"]])


if __name__ == "__main__":
    main()
