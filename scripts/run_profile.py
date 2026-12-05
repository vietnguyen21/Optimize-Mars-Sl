"""S7 profiling of one generator (QUC s9/s11): batch 1, on cal-A 300; full schema and prompt v2 by default.

B0  python scripts/run_profile.py --baseline B0 --data-dir <Drive>/data \\
        --out-dir <Drive>/runs/m7-profile-b0-seed42
    (add --checkpoint <adapter folder> for a trained generator)
S'  ... --schema-mode sprime --sprime-file <s_prime_cal_a.jsonl> [--prompt-format v1]
    (same options and meaning as scripts/eval_generator_only.py)

Measured questions = cal300[::6] (50), warm-up = cal300[1:4] (U23). Writes
<out-dir>/cal_a300/<schema-mode>/profile.json once; an existing profile.json is never overwritten.
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.colab.run_stage import (DEFAULT_GENERATOR, LOCAL_DB_DIR, code_provenance,  # noqa: E402
                                     ensure_databases)
from scripts.profile_pipeline import profile_pipeline  # noqa: E402
from src.evaluation.generator_only import (full_schema, load_sprime, make_hf_generate_fn,  # noqa: E402
                                           make_sprime_schema_fn, read_jsonl_lf, verified_cal_a_300)


def profile_path(out_dir, schema_mode="full") -> Path:
    return Path(out_dir) / "cal_a300" / schema_mode / "profile.json"


def run_profile(data_path, db_dir, generate_fn, out_dir, baseline, commit, schema_mode="full",
                schema_fn=None) -> dict:
    """generate_fn(question, schema, evidence) -> {"sql", "tokens_in", "tokens_out", "overlength"}; no gold.
    schema_fn(row, row_id) as in generator_only (row id = "<file stem>:<line>"); default: full schema."""
    if schema_fn is None:
        schema_fn = lambda row, row_id: full_schema(row, db_dir)  # noqa: E731
    path = profile_path(out_dir, schema_mode)
    if path.exists():
        raise FileExistsError(f"{path} exists; profiles are never overwritten, use a new out dir")
    cal300, _ = verified_cal_a_300(data_path)  # stops if the sample or file differs from QUC s3.3
    rows = read_jsonl_lf(data_path)

    def run_one(index):
        # Explicit allowlist: gold SQL never reaches generation. Schema build is part of the per-question cost.
        row = {k: rows[index][k] for k in ("question", "db_id", "evidence") if k in rows[index]}
        schema = schema_fn(row, f"{Path(data_path).stem}:{index}")
        result = generate_fn(row["question"], schema, row.get("evidence", "") or "")
        return {"tokens_in": int(result["tokens_in"]), "tokens_out": int(result["tokens_out"]),
                "n_calls": 0 if result["overlength"] else 1}  # same rule as generator_only

    profile = profile_pipeline(run_one, cal300[::6], baseline, commit, warmup=cal300[1:4])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:  # 'x': never overwrite an earlier profile
        json.dump(profile, f, indent=2)
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True, help="label written to profile.json, e.g. B0")
    parser.add_argument("--checkpoint", default=DEFAULT_GENERATOR, help="base model id or adapter folder")
    parser.add_argument("--data-dir", required=True, help="folder holding retrieval_dev.jsonl")
    parser.add_argument("--db-dir", default=LOCAL_DB_DIR)
    parser.add_argument("--out-dir", required=True, help="runs/<run_id> assigned by the Leader (U27)")
    parser.add_argument("--commit", help="code commit (default: HEAD of this clone)")
    parser.add_argument("--schema-mode", choices=["full", "sprime"], default="full")
    parser.add_argument("--sprime-file", help="s_prime_cal_a.jsonl from S1 (required for sprime)")
    parser.add_argument("--prompt-format", choices=["v1", "v2"], default="v2")
    args = parser.parse_args()
    if args.schema_mode == "sprime" and not args.sprime_file:
        raise SystemExit("--sprime-file is required for --schema-mode sprime")
    path = profile_path(args.out_dir, args.schema_mode)
    if path.exists():  # fail before loading the model
        raise SystemExit(f"{path} exists; use a new out dir")
    schema_fn = None
    if args.schema_mode == "sprime":
        schema_fn = make_sprime_schema_fn(load_sprime(args.sprime_file), args.db_dir)

    from src.training.runtime import check_prompt_format, load_causal_model, seed_everything
    check_prompt_format(args.checkpoint, args.prompt_format)  # refuse an adapter trained on another prompt
    seed_everything(42)
    provenance = code_provenance()
    commit = args.commit or provenance["commit"]
    if Path(args.db_dir).resolve() == Path(LOCAL_DB_DIR).resolve():  # rebuild /content/bird_db from BIRD zips on Drive
        ensure_databases(str(Path(args.data_dir).resolve().parent))
    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_causal_model(args.checkpoint, training=False, device=device)
    generate_fn = make_hf_generate_fn(model, tokenizer, args.prompt_format)
    profile = run_profile(Path(args.data_dir) / "retrieval_dev.jsonl", args.db_dir, generate_fn,
                          args.out_dir, args.baseline, commit, args.schema_mode, schema_fn)
    print(json.dumps(profile, indent=2))
    if provenance["dirty"]:
        print("NOTE: dirty tree: this is a check number, not a main number.")


if __name__ == "__main__":
    main()
