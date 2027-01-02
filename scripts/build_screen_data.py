"""
Builds the training files of the M32 screens `schema` and `trace` on Google Colab (CPU runtime is enough).

Output: <drive-root>/runs/m7-m32-data-seed42/<first 12 characters of the commit>/ with both files, the sheet of 50 outlines,
report.json and qa.zip. Nothing is overwritten: a finished folder only prints its report, a cut build goes on.
--joint builds the four files for two or three of `schema`, `len3072` and `trace` in runs/m7-m32-joint-seed42/ instead.

Example:
  python scripts/build_screen_data.py
  python scripts/build_screen_data.py --joint
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.colab.run_screen import CHECK20, CONTROL, FACTORS  # noqa: E402
from scripts.colab.run_stage import (DEFAULT_DRIVE_ROOT, LOCAL_BIRD_ROOT, LOCAL_DB_DIR, code_provenance,  # noqa: E402
                                     ensure_databases, ensure_drive)
from src.training.run_owner import owned  # noqa: E402
from src.training.screen_data import QA_FILE, REPORT_FILE, build, build_joint  # noqa: E402

RUN_ID = "m7-m32-data-seed42"
JOINT_RUN_ID = "m7-m32-joint-seed42"


def unpack_databases(drive_root: str) -> None:
    """ensure_databases, but a folder left half unpacked by a cut on this machine is unpacked again."""
    ready = Path(LOCAL_BIRD_ROOT) / "unpacked_ok"
    if not ready.exists():
        for folder in (LOCAL_BIRD_ROOT, LOCAL_DB_DIR):
            shutil.rmtree(folder, ignore_errors=True)
        ensure_databases(drive_root)
        ready.touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--joint", action="store_true", help="the files for two or three of schema, len3072 and trace")
    args = parser.parse_args()
    ensure_drive(args.drive_root)
    root, provenance = Path(args.drive_root), code_provenance()
    if provenance.pop("dirty"):
        raise SystemExit("Refusing a dirty working tree: the files must be traceable to a commit.")
    out = root / "runs" / (JOINT_RUN_ID if args.joint else RUN_ID) / str(provenance["commit"])[:12]

    def run(tokenizer=None):
        inputs = (root / str(CONTROL["sft_data"]), CONTROL["sft_sha256"], (CONTROL["expected_rows"], CHECK20["dropped_rows"]),
                  root / "data", LOCAL_DB_DIR, LOCAL_BIRD_ROOT, tokenizer, out, provenance)
        if args.joint:
            return build_joint(*inputs, root / str(FACTORS["schema"]["sft_data"]), FACTORS["schema"]["sft_sha256"])
        return build(*inputs)
    if (out / REPORT_FILE).exists() and (out / QA_FILE).exists():
        report = run()
    else:
        out.mkdir(parents=True, exist_ok=True)
        with owned([out]):
            unpack_databases(args.drive_root)
            from transformers import AutoTokenizer
            report = run(AutoTokenizer.from_pretrained(CONTROL["generator"], revision=CONTROL["model_revision"]))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"SCREEN_DATA_DONE {out}", flush=True)


if __name__ == "__main__":
    main()
