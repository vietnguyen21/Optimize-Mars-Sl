"""
Reduced GRPO on the seed-42 checkpoint of the final recipe (T100): Pass@4 filter in parts, merge, training.

Prompt format, schema text and token limits come from final_recipe.json through run_screen.py; while the recipe is locked
nothing runs. Reward, loss, group size and steps are those of m4-grpo-b5-seed42.
  --start A --end B  positions [A, B) of the seed-42 order, one range per account; the same command goes on after a cut
  --merge            one signal file and the GRPO rows from all finished parts (CPU)
  --train            100 GRPO steps; the same command resumes the newest checkpoint
Outputs: <drive-root>/runs/m4-final-pass4-seed42/ (parts/<A>-<B>/ and the merged files) and runs/m4-final-grpo-seed42/.
Start --start and --train on a new runtime: the gold cache checks the file times of the databases, which only
s4_pipeline.ensure_dbs sets.

Example:
  python scripts/colab/run_final_grpo.py --start 0 --end 1300
  python scripts/colab/run_final_grpo.py --merge
  python scripts/colab/run_final_grpo.py --train
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.colab.run_screen import (check_inputs, claim_run, finished_checkpoint, installed_env,  # noqa: E402
                                      repair_training, screen_config, train_run_id, training_dir)
from scripts.colab.run_stage import DEFAULT_DRIVE_ROOT, LOCAL_DB_DIR, code_provenance, ensure_drive  # noqa: E402
from src.training.run_owner import check_owner, owned  # noqa: E402
from src.training.s4_data import apply_pass_at_4  # noqa: E402
from src.training.s4_pass_at_4 import (PART_FILE, check_range, checkpoint_weights, merge_parts, prepare,  # noqa: E402
                                       sample_part)
from src.training.s4_pipeline import save_once, sha256  # noqa: E402

NAME = "final-jepa"
S2_FILE = "runs/m2-data-seed42/filter/grpo_train_filtered.jsonl"
GOLD_CACHE = "runs/m4-passk-sft-seed42/gold_cache"
FILTER_RUN, GRPO_RUN = "m4-final-pass4-seed42", "m4-final-grpo-seed42"
B5_OUTPUT_TOKENS = 256
# m4-grpo-b5-seed42; the learning rate (5e-6), clipping and KL weight are trainer defaults.
B5 = dict(GROUP_SIZE=4, ROLLOUT_BATCH=4, GRAD_ACCUM=8, MAX_STEPS=100, SAVE_STEPS=10, SEED=42)
# What the sampler needs from the training run; another value there means another recipe.
TRAINED = ("sft_sha256", "prompt_format", "max_length", "max_steps", "seed", "lambda_jepa", "factors", "recipe_sha256")


def output_cap(config: Dict[str, object], chosen: Optional[int]) -> int:
    """Output tokens of a sample. A recipe with a longer answer than B5 needs an explicit choice."""
    if chosen is None and config["max_new_tokens"] != B5_OUTPUT_TOKENS:
        raise SystemExit(f"Refusing: the recipe answers with up to {config['max_new_tokens']} tokens, B5 sampled "
                         f"{B5_OUTPUT_TOKENS}. Give the decided cap with --max-new-tokens, the same for every command.")
    cap = B5_OUTPUT_TOKENS if chosen is None else chosen
    if not 0 < cap < config["max_length"]:
        raise SystemExit(f"Refusing an output cap of {cap} tokens: prompt and output share {config['max_length']}.")
    return cap


def sft_checkpoint(config: Dict[str, object], root: Path) -> Path:
    checkpoint = finished_checkpoint(training_dir(root, NAME), config["max_steps"])
    if checkpoint is None:
        raise SystemExit(f"Refusing: {train_run_id(NAME)} is not finished in {root}, or its final checkpoint is damaged.")
    trained = json.loads((root / "runs" / train_run_id(NAME) / "screen.json").read_text(encoding="utf-8"))["config"]
    changed = [key for key in TRAINED if trained.get(key) != config[key]]
    if changed:
        raise SystemExit(f"Refusing: {train_run_id(NAME)} was trained with another {', '.join(changed)}.")
    return checkpoint


def sample(root: str, checkpoint: str, folder: str, start: str, end: str, commit: str, settings: str) -> None:
    """One part, in its own process after the pinned packages are installed."""
    rows, cache = prepare(root, Path(root) / S2_FILE, LOCAL_DB_DIR, Path(root) / GOLD_CACHE)
    done = sample_part(rows, cache, LOCAL_DB_DIR, checkpoint, folder, int(start), int(end), commit, **json.loads(settings))
    print(f"PART_DONE {done}", flush=True)


def merge(config: Dict[str, object], root: Path, checkpoint: Path, cap: int) -> Path:
    """Writes the signal file, its summary and the kept S2 rows; returns the file of the kept rows."""
    from src.training.grpo_reward import open_s4_gold_cache
    from src.training.s4_data import load_verified_s2
    rows, _ = load_verified_s2(root / S2_FILE)
    run_dir = root / "runs" / FILTER_RUN
    report = merge_parts(rows, open_s4_gold_cache(root / S2_FILE, root / GOLD_CACHE),
                         sorted(run_dir.glob(f"parts/*/{PART_FILE}")), run_dir / "signal.jsonl",
                         checkpoint_sha256=sha256(checkpoint_weights(checkpoint)), prompt_format=config["prompt_format"],
                         sft_data_sha256=config["sft_sha256"], max_length=config["max_length"], max_new_tokens=cap)
    kept = run_dir / "grpo_train_filtered.jsonl"
    save_once(kept, "".join(json.dumps(row, ensure_ascii=False) + "\n"
                            for row in apply_pass_at_4(rows, run_dir / "signal.jsonl")).encode("utf-8"))
    print(json.dumps({key: value for key, value in report.items() if key != "skipped"}, indent=2), flush=True)
    print(f"MERGE_DONE {kept} sha256 {sha256(kept)}", flush=True)
    return kept


def grpo_env(config: Dict[str, object], root: Path, checkpoint: Path, data: Path, cap: int) -> Dict[str, str]:
    """Notebook 03 variables; every setting is explicit, so the shell cannot change one."""
    return {**{key: str(value) for key, value in B5.items()},
            "SFT_CHECKPOINT": checkpoint.as_posix(), "GRPO_DATA": data.as_posix(),
            "S4_S2_SOURCE": (root / S2_FILE).as_posix(), "S4_GOLD_CACHE_DIR": (root / GOLD_CACHE).as_posix(),
            "S4_SFT_DATA": (root / str(config["sft_data"])).as_posix(), "S4_DRIVE_CHECKPOINT_DIR": "",
            "PROMPT_FORMAT": str(config["prompt_format"]), "MAX_LENGTH": str(config["max_length"]), "MAX_NEW_TOKENS": str(cap)}


def train_command(root: Path, env: Dict[str, str]) -> List[str]:
    return [sys.executable, str(REPO / "scripts" / "colab" / "run_stage.py"), "--stage", "grpo", "--run-id", GRPO_RUN,
            "--drive-root", str(root), *(arg for key, value in env.items() for arg in ("--set", f"{key}={value}"))]


def train(config: Dict[str, object], root: Path, checkpoint: Path, cap: int, provenance: Dict[str, object]) -> None:
    data = merge(config, root, checkpoint, cap)
    env = grpo_env(config, root, checkpoint, data, cap)
    run_dir = root / "runs" / GRPO_RUN
    out = run_dir / "train" / "grpo_3b"
    record = dict(config=env, data_sha256=sha256(data), commit=provenance["commit"], code_hash=provenance["code_hash"])
    with claim_run(run_dir, record):
        if finished_checkpoint(out, B5["MAX_STEPS"]) is None:
            repair_training(out)
            # First: the databases get the file times of the gold cache; run_stage.py keeps databases it finds.
            prepare(root, root / S2_FILE, LOCAL_DB_DIR, root / GOLD_CACHE)
            check_owner()
            subprocess.run(train_command(root, env), check=True, cwd=str(REPO))
        done = finished_checkpoint(out, B5["MAX_STEPS"])
        if done is None:
            raise SystemExit(f"GRPO ended before step {B5['MAX_STEPS']}; read the executed notebook.")
    print(f"GRPO_DONE {done}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--start", type=int, help="first position of this part; needs --end")
    action.add_argument("--merge", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--end", type=int, help="position after the last one of this part")
    parser.add_argument("--max-new-tokens", type=int, help="output cap of a sample; needed if the recipe's differs from 256")
    parser.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    args = parser.parse_args()
    if (args.start is None) != (args.end is None):
        parser.error("--start and --end belong together")
    if args.start is not None:
        check_range(args.start, args.end)
    config = screen_config(NAME)
    cap = output_cap(config, args.max_new_tokens)
    ensure_drive(args.drive_root)
    root, provenance = Path(args.drive_root), code_provenance()
    if provenance["dirty"]:
        raise SystemExit("Refusing a dirty working tree: a run must be traceable to a commit.")
    if args.merge:
        merge(config, root, sft_checkpoint(config, root), cap)
        return
    check_inputs(config, root)
    import torch
    if torch.cuda.get_device_name(0) != "Tesla T4":
        raise SystemExit(f"The filter and GRPO run on a Tesla T4, as in B5, not {torch.cuda.get_device_name(0)}.")
    checkpoint = sft_checkpoint(config, root)
    if args.train:
        train(config, root, checkpoint, cap, provenance)
        return
    folder = root / "runs" / FILTER_RUN / "parts" / f"{args.start:05d}-{args.end:05d}"
    settings = dict(prompt_format=config["prompt_format"], sft_data=str(root / str(config["sft_data"])),
                    max_length=config["max_length"], max_new_tokens=cap)
    with owned([folder]):
        code = "import sys; from scripts.colab.run_final_grpo import sample; sample(*sys.argv[1:])"
        subprocess.run([sys.executable, "-c", code, str(root), str(checkpoint), str(folder), str(args.start), str(args.end),
                        str(provenance["commit"]), json.dumps(settings)], check=True, cwd=str(REPO), env=installed_env(str(folder)))


if __name__ == "__main__":
    main()
