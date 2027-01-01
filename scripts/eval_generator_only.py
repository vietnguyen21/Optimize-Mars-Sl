"""Run one generator-only baseline (B0-B5) on cal-A 300, cal-A 662, cal-B (353), Spider, or BIRD-dev via NB05 S5.4.

B0  python scripts/eval_generator_only.py --run-dir <Drive>/runs/m5-eval-b0-seed42 --baseline b0 \\
        --checkpoint Qwen/Qwen2.5-Coder-3B-Instruct --schema-mode full --data-dir <Drive>/data
B1  ... --baseline b1 --checkpoint Qwen/Qwen2.5-Coder-3B-Instruct --schema-mode sprime --sprime-file <s_prime_cal_a.jsonl>
B2  ... --baseline b2 --checkpoint <SFT100> --schema-mode sprime --sprime-file <s_prime_cal_a.jsonl> --prompt-format v1

Diagnostics on cal-A 300: --base-weights fp16 loads the base without 4-bit quantization; --schema-mode
gold_tables shows only the tables of the gold query (ORACLE upper bound, never a system result).
--schema-mode sprime_rich (M32 `schema` screen): the tables of S' with column descriptions, values and join keys; needs
the BIRD folders unpacked under --bird-root.

Results go to <run-dir>/{cal_a300,cal_a662,cal_b,bird_dev,spider_test,spider_smoke}/{full,sprime,sprime_rich,gold_tables}[_fp16]/ (QUC U4). Rerunning the same command resumes.
BIRD-dev (--split bird_dev) is restricted to the S5.4 cell of notebooks/05_end_to_end_evaluation.ipynb.
Spider (--split spider_test, spider_smoke) reads the files of scripts/prepare_spider.py; --data-dir and --db-dir name its outputs.
Provenance (commit, dirty, code_hash) is written to launch-<stamp>.json like run_stage; a number from a
dirty tree or from work/ code is a check number, not a main number (QUC s2.4 item 4).
"""
import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.colab.run_stage import (DEFAULT_GENERATOR, LOCAL_BIRD_ROOT, LOCAL_DB_DIR, code_provenance,  # noqa: E402
                                     ensure_databases)
from scripts.prepare_spider import SPIDER_SPLITS, verified_rows  # noqa: E402
from src.evaluation.generator_only import (evaluate_generator_only, full_schema, gold_tables,  # noqa: E402
                                           make_hf_generate_fn, make_rich_schema_fn, make_sprime_schema_fn,
                                           read_jsonl_lf, sha256_file, verified_cal_a_300,
                                           verified_cal_a_662)
from src.training.runtime import PROMPT_FORMATS, build_prompt, resolve_db  # noqa: E402

BIRD_DEV_SIZE = 1534
BIRD_DEV_NUM_DBS = 11
CAL_B_SIZE = 353
NB05_S54_CELL_ID = "05-cell-s54-birddev"
CHECKPOINT_REQUIRED_BASELINES = frozenset({"b2", "b3", "b4", "b5"})


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def check_nb05_s54_gate() -> None:
    """Refuse --split bird_dev unless invoked from the S5.4 cell of NB05."""
    if os.environ.get("NB05_S54_BIRD_DEV") != "1" or os.environ.get("NB05_CELL_ID") != NB05_S54_CELL_ID:
        raise SystemExit(
            "Refusing --split bird_dev: BIRD-dev evaluation may only be run from the S5.4 cell "
            f"({NB05_S54_CELL_ID}) of notebooks/05_end_to_end_evaluation.ipynb (QUC s7)."
        )


def verified_bird_dev(
    data_path: Path,
    expected_n: int = BIRD_DEV_SIZE,
    expected_dbs: int = BIRD_DEV_NUM_DBS,
) -> Tuple[List[Dict[str, Any]], List[int], str]:
    """Read test.jsonl via read_jsonl_lf and assert exact row count (1,534) and dev DB count (11)."""
    rows = read_jsonl_lf(data_path)
    if len(rows) != expected_n:
        raise ValueError(f"{data_path} has {len(rows)} rows, expected {expected_n} for bird_dev")
    dbs = {r["db_id"] for r in rows}
    if len(dbs) != expected_dbs:
        raise ValueError(f"{data_path} covers {len(dbs)} DBs, expected {expected_dbs} for bird_dev")
    return rows, list(range(len(rows))), sha256_file(data_path)


def verified_cal_b(
    data_path: Path,
    expected_n: int = CAL_B_SIZE,
    expected_dbs: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[int], str]:
    """Read cal_b.jsonl via read_jsonl_lf and assert exact row count (353)."""
    rows = read_jsonl_lf(data_path)
    if len(rows) != expected_n:
        raise ValueError(f"{data_path} has {len(rows)} rows, expected {expected_n} for cal_b")
    if expected_dbs is not None:
        dbs = {r["db_id"] for r in rows}
        if len(dbs) != expected_dbs:
            raise ValueError(f"{data_path} covers {len(dbs)} DBs, expected {expected_dbs} for cal_b")
    return rows, list(range(len(rows))), sha256_file(data_path)


def load_sprime_entries(path: Any) -> Dict[str, Dict[str, Any]]:
    """Read an S' JSONL file via read_jsonl_lf, keyed by question_id with db_id and tables."""
    out: Dict[str, Dict[str, Any]] = {}
    for row in read_jsonl_lf(path):
        for key in ("question_id", "db_id", "tables"):
            if key not in row:
                raise ValueError(f"{path}: row lacks {key!r}")
        qid = row["question_id"]
        if qid in out:
            raise ValueError(f"{path}: duplicate question_id {qid}")
        out[qid] = {"db_id": row["db_id"], "tables": list(row["tables"])}
    return out


def check_sprime_coverage(
    sprime_entries: Dict[str, Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    line_indices: Optional[Sequence[int]] = None,
    stem: str = "test",
    expected_dbs: Optional[int] = None,
) -> None:
    """Join S' strictly by f'{stem}:{idx}' (never positional order or raw integer question_id),
    verify db_id match and DB coverage."""
    indices = list(range(len(eval_rows))) if line_indices is None else list(line_indices)
    if len(indices) != len(eval_rows):
        raise ValueError(f"line_indices length ({len(indices)}) != eval_rows length ({len(eval_rows)})")

    expected_pairs = [
        (f"{stem}:{idx}", row)
        for idx, row in zip(indices, eval_rows)
    ]
    missing_ids = [qid for qid, _ in expected_pairs if qid not in sprime_entries]
    if missing_ids:
        raise ValueError(
            f"S' is missing {len(missing_ids)} question_ids for {stem} (first 5: {missing_ids[:5]})"
        )

    for qid, row in expected_pairs:
        entry = sprime_entries[qid]
        if not isinstance(entry, dict) or "db_id" not in entry:
            raise ValueError(f"S' entry for {qid} must include 'db_id'")
        if entry["db_id"] != row["db_id"]:
            raise ValueError(
                f"S' db_id mismatch for {qid}: S' has {entry['db_id']!r}, eval row has {row['db_id']!r}"
            )

    eval_dbs = {row["db_id"] for row in eval_rows}
    covered_dbs = {sprime_entries[qid]["db_id"] for qid, _ in expected_pairs}
    missing_dbs = eval_dbs - covered_dbs
    if missing_dbs:
        raise ValueError(f"S' is missing DBs for {stem}: {sorted(missing_dbs)}")
    if expected_dbs is not None and len(covered_dbs) != expected_dbs:
        raise ValueError(f"S' covers {len(covered_dbs)} DBs, expected {expected_dbs}")


def check_train_eval_no_overlap(
    train_paths: Sequence[Path],
    eval_rows: Sequence[Dict[str, Any]],
) -> None:
    """Fail if any train file is missing or any question overlaps between train manifests and eval_rows."""
    if not train_paths:
        raise ValueError("train_paths must be non-empty for train/eval overlap check")
    for train_path in train_paths:
        if not train_path.is_file():
            raise FileNotFoundError(f"Train data file not found for overlap check: {train_path}")

    eval_pairs = {(r["db_id"], _norm_text(r["question"])) for r in eval_rows}
    eval_questions = {_norm_text(r["question"]) for r in eval_rows}
    for train_path in train_paths:
        for row in read_jsonl_lf(train_path):
            q_norm = _norm_text(row.get("question", ""))
            if (row.get("db_id"), q_norm) in eval_pairs or q_norm in eval_questions:
                raise ValueError(
                    f"Train/eval question overlap detected with {train_path}: {row.get('question', '')[:80]}"
                )


def adapter_rank(checkpoint: str) -> Optional[int]:
    """LoRA rank recorded with the adapter; None for a base model."""
    config = Path(checkpoint) / "adapter_config.json"
    return json.loads(config.read_text(encoding="utf-8"))["r"] if config.is_file() else None


def run_eval_generator_only(
    args: argparse.Namespace,
    generate_fn: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
    expected_bird_dev_n: int = BIRD_DEV_SIZE,
    expected_bird_dev_dbs: int = BIRD_DEV_NUM_DBS,
    expected_cal_b_n: int = CAL_B_SIZE,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """generate_fn replaces the model; sprime_rich then also needs `tokenizer`, to measure the prompts."""
    if args.schema_mode in ("sprime", "sprime_rich") and not args.sprime_file:
        raise SystemExit(f"--sprime-file is required for --schema-mode {args.schema_mode}")
    if args.schema_mode == "gold_tables" and args.split != "cal_a300":
        raise SystemExit("--schema-mode gold_tables is an oracle: it is allowed on --split cal_a300 only")

    if args.baseline in CHECKPOINT_REQUIRED_BASELINES:
        if not args.checkpoint or not str(args.checkpoint).strip() or args.checkpoint == DEFAULT_GENERATOR:
            raise SystemExit(
                f"--checkpoint is required for baseline {args.baseline} "
                f"(cannot be empty or default base model {DEFAULT_GENERATOR})"
            )
        checkpoint = args.checkpoint
    else:
        checkpoint = args.checkpoint or DEFAULT_GENERATOR

    if args.split == "bird_dev":
        check_nb05_s54_gate()
        if args.limit is not None:
            raise SystemExit("--limit is forbidden for --split bird_dev (no smoke runs on test.jsonl)")
        if not args.train_data:
            raise SystemExit("--train-data is required for --split bird_dev")
    elif args.split in SPIDER_SPLITS:
        if args.split == "spider_test" and args.limit is not None:
            raise SystemExit("--limit is forbidden for --split spider_test (smoke runs use --split spider_smoke)")
        if not args.train_data:
            raise SystemExit(f"--train-data is required for --split {args.split}")
        if Path(args.db_dir).resolve() == Path(LOCAL_DB_DIR).resolve():
            raise SystemExit(f"--split {args.split} needs its own --db-dir, not the BIRD folder {LOCAL_DB_DIR}")

    from src.training.run_owner import check_owner
    from src.training.runtime import check_prompt_format, load_causal_model, seed_everything
    check_owner()
    if generate_fn is None:
        check_prompt_format(checkpoint, args.prompt_format)  # refuse an adapter trained on another prompt
        seed_everything(args.seed)

    run_dir = Path(args.run_dir)
    # A --limit smoke check never shares a folder with the real run (its meta would block resuming it).
    split_dir = "smoke_limit" if args.limit else args.split
    out_dir = run_dir / split_dir / (args.schema_mode + ("_fp16" if args.base_weights == "fp16" else ""))
    provenance = code_provenance()
    partial = out_dir / "generations.partial.jsonl"
    launches = sorted(run_dir.glob("launch-*.json"))
    if partial.exists() and launches:
        previous = json.loads(launches[-1].read_text()).get("code_hash")
        if previous != provenance["code_hash"]:
            raise SystemExit(f"Refusing to resume {run_dir}: code_hash {previous} != {provenance['code_hash']}. "
                             "Restore that code or use a new run id.")
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (run_dir / f"launch-{stamp}.json").write_text(json.dumps(
        {"stage": "generator_only", "argv": sys.argv[1:], **provenance, "started": stamp}, indent=2))

    if Path(args.db_dir).resolve() == Path(LOCAL_DB_DIR).resolve():  # rebuild /content/bird_db from BIRD zips on Drive
        ensure_databases(str(Path(args.data_dir).resolve().parent))

    sprime_entries = load_sprime_entries(args.sprime_file) if args.schema_mode in ("sprime", "sprime_rich") else None
    sprime_tables = (
        {qid: entry["tables"] for qid, entry in sprime_entries.items()}
        if sprime_entries is not None else None
    )

    if args.split == "bird_dev":
        data_path = Path(args.data_dir) / "test.jsonl"
        all_rows, indices, data_sha = verified_bird_dev(
            data_path, expected_n=expected_bird_dev_n, expected_dbs=expected_bird_dev_dbs
        )
        eval_indices = indices
        eval_rows = all_rows
        expected_sprime_dbs: Optional[int] = expected_bird_dev_dbs
        sha_key = "test_sha256"
    elif args.split == "cal_b":
        data_path = Path(args.data_dir) / "cal_b.jsonl"
        all_rows, indices, data_sha = verified_cal_b(data_path, expected_n=expected_cal_b_n)
        eval_indices = indices[:args.limit] if args.limit is not None else indices
        eval_rows = [all_rows[i] for i in eval_indices]
        expected_sprime_dbs = None
        sha_key = "cal_b_sha256"
    elif args.split in SPIDER_SPLITS:
        data_path = Path(args.data_dir) / f"{args.split}.jsonl"
        all_rows, data_sha = verified_rows(data_path, args.split)
        indices = list(range(len(all_rows)))
        eval_indices = indices[:args.limit] if args.limit is not None else indices
        eval_rows = [all_rows[i] for i in eval_indices]
        expected_sprime_dbs = None
        sha_key = f"{args.split}_sha256"
    else:
        data_path = Path(args.data_dir) / "retrieval_dev.jsonl"
        verified = verified_cal_a_662 if args.split == "cal_a662" else verified_cal_a_300
        indices, data_sha = verified(data_path)  # stops if the sample or file differs from QUC s3.3
        all_rows = read_jsonl_lf(data_path)
        eval_indices = indices[:args.limit] if args.limit is not None else indices
        eval_rows = [all_rows[i] for i in eval_indices]
        expected_sprime_dbs = None
        sha_key = "retrieval_dev_sha256"

    if args.train_data:
        check_train_eval_no_overlap([Path(p) for p in args.train_data], eval_rows)

    if sprime_entries is not None:
        check_sprime_coverage(
            sprime_entries,
            eval_rows,
            line_indices=eval_indices,
            stem=data_path.stem,
            expected_dbs=expected_sprime_dbs,
        )

    if args.schema_mode == "sprime":
        assert sprime_tables is not None
        schema_fn = make_sprime_schema_fn(sprime_tables, args.db_dir)
    elif args.schema_mode == "sprime_rich":
        assert sprime_tables is not None

        def count_tokens(question: str, schema: str, evidence: str) -> int:  # `tokenizer` is loaded with the model below.
            prompt = build_prompt(question, schema, evidence, prompt_format=args.prompt_format)
            return len(tokenizer.encode(prompt, add_special_tokens=True))
        schema_fn = make_rich_schema_fn(
            sprime_tables, args.db_dir, args.bird_root,
            {f"{data_path.stem}:{i}": {k: row.get(k) for k in ("db_id", "question", "evidence")}
             for i, row in zip(eval_indices, eval_rows)}, count_tokens, args.max_prompt_length)
    elif args.schema_mode == "gold_tables":  # The only place where gold reaches the prompt; cal-A 300 only.
        schema_fn = make_sprime_schema_fn(
            {f"{data_path.stem}:{i}": gold_tables(row.get("SQL") or row["sql"], resolve_db(args.db_dir, row["db_id"]))
             for i, row in zip(eval_indices, eval_rows)}, args.db_dir)
    else:
        schema_fn = lambda row, row_id: full_schema(row, args.db_dir)  # noqa: E731

    gpu: Optional[str] = None
    torch_version: Optional[str] = None
    dtype: Optional[str] = None
    if generate_fn is None:
        import torch
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        model, tokenizer = load_causal_model(checkpoint, training=False, device=device,
                                              base_weights=args.base_weights)
        generate_fn = make_hf_generate_fn(model, tokenizer, args.prompt_format,
                                          args.max_prompt_length, args.max_new_tokens)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        torch_version = torch.__version__
        # load_causal_model quantizes on CUDA only; float16 is the compute type of both variants there.
        dtype = args.base_weights if str(device).startswith("cuda") else "float32"

    meta = {"baseline": args.baseline, "split": args.split, "checkpoint": checkpoint,
            "commit": provenance["commit"], "seed": args.seed, "prompt_format": args.prompt_format, "gpu": gpu,
            "schema_mode": args.schema_mode, "max_prompt_length": args.max_prompt_length,
            "max_new_tokens": args.max_new_tokens, "decoding": "greedy",
            sha_key: data_sha, "sprime_file": args.sprime_file,
            "oracle": args.schema_mode == "gold_tables", "dtype": dtype, "lora_rank": adapter_rank(checkpoint),
            "torch": torch_version, "runtime": {"python": platform.python_version(),
                                                "colab_release": os.environ.get("COLAB_RELEASE_TAG")}}
    metrics = evaluate_generator_only(str(data_path), indices, args.db_dir, generate_fn, schema_fn,
                                      str(out_dir), meta, limit=args.limit)
    print(json.dumps(metrics, indent=2))
    if provenance["dirty"] or args.limit:
        print("NOTE: dirty tree or --limit: this is a check number, not a main number.")
    return metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="runs/<run_id> assigned by the Leader (U27)")
    parser.add_argument("--baseline", required=True, choices=["b0", "b1", "b2", "b3", "b4", "b5"])
    parser.add_argument("--split", choices=["cal_a300", "cal_a662", "cal_b", "bird_dev", *SPIDER_SPLITS], default="cal_a300",
                        help="Evaluation split (default: cal_a300; bird_dev requires NB05 S5.4)")
    parser.add_argument("--checkpoint", default=None,
                        help="base model id or adapter folder (required for b2-b5; defaults to base generator for b0-b1)")
    parser.add_argument("--schema-mode", required=True, choices=["full", "sprime", "sprime_rich", "gold_tables"],
                        help="gold_tables: ORACLE diagnostic, cal_a300 only")
    parser.add_argument("--sprime-file", help="s_prime_<split>.jsonl from S1 (required for sprime and sprime_rich)")
    parser.add_argument("--bird-root", default=LOCAL_BIRD_ROOT, help="unpacked BIRD zips (column descriptions, sprime_rich)")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--db-dir", default=LOCAL_DB_DIR)
    parser.add_argument("--train-data", nargs="+", default=None,
                        help="Train JSONL path(s) for overlap check (required for bird_dev and Spider; missing files raise error)")
    parser.add_argument("--prompt-format", choices=PROMPT_FORMATS, default="v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="override device (default: cuda:0 if available else cpu)")
    parser.add_argument("--base-weights", choices=["nf4", "fp16"], default="nf4",
                        help="fp16: no 4-bit quantization of the base model (GPU only)")
    parser.add_argument("--max-prompt-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, help="first N questions (smoke check only; forbidden on bird_dev and spider_test)")
    return parser.parse_args(argv)


def main() -> None:
    run_eval_generator_only(parse_args())


if __name__ == "__main__":
    main()
