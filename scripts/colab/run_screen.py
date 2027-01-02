"""
Runs one frozen M32 configuration on Google Colab: training (Notebook 02), then cal-A 662, greedy, with S'.

Each screen changes one factor of the control. Rerunning the same command after a cut session resumes the
training and the evaluation; another commit or configuration under the same run id is refused. What a cut left damaged is
renamed to .damaged-<name>-<UTC time>, never deleted.
Outputs: <drive-root>/runs/m3-m32-<screen>-seed42/ (training) and runs/m5-eval-m32-<screen>-seed42/ (evaluation).
--seed 43 and --seed 44 repeat the control only; their run ids end in that seed.
owner.json in both folders keeps a second machine out while this one is alive (src/training/run_owner.py).

Four more names are not screens:
  check20      training only: 20 steps of the control recipe, killed after step 12, resumed from the save at step 10 in
               a new process; the losses of steps 11 and 12 must repeat
  fp16         evaluation only: the finished control on cal-A 300 with 16-bit base weights
  gold_tables  evaluation only: the finished control on cal-A 300 with the gold tables as schema (ORACLE, no result)
  mem3072      memory check for the two 3,072-token screens on a T4: 3 steps of the control recipe on the 24 longest rows
               that fit, then one answer to the longest prompt that fits; no score

final-jepa and final-nojepa train the final recipe with and without the JEPA loss, seeds 42, 43 and 44. Its factors are
named in final_recipe.json; both names refuse to run until the state in that file is "frozen".
Outputs: <drive-root>/runs/m3-final-<jepa|nojepa>-seed<seed>/ and runs/m5-eval-final-<jepa|nojepa>-seed<seed>/.

The 16 runs of M35 are named m35-<factors>, factors in the order cosine, chat, schema, len3072, trace, each with the one
seed of CELLS. Outputs: <drive-root>/runs/m3-m35-<factors>-seed<seed>/ and runs/m5-eval-m35-<factors>-seed<seed>/.
m35-mem is mem3072 for all five factors together: the longest rows of their joint file, no score.

--split cal_b or bird_dev evaluates a finished final run (cal_b also the finished control, seed 42) on that split and
trains nothing. The training and the cal-A 662 evaluation must be finished, with the same commit and configuration; the
control may also be the stored one (CONTROL_CODE).
BIRD-dev runs through the S5.4 cell of Notebook 05. Outputs: <split>/<schema mode>/ in the evaluation folder of the run.

Example:
  python scripts/colab/run_screen.py --screen check20
  python scripts/colab/run_screen.py --screen control
  python scripts/colab/run_screen.py --screen control --seed 43
  python scripts/colab/run_screen.py --screen final-jepa --seed 43
  python scripts/colab/run_screen.py --screen final-jepa --seed 43 --split bird_dev
  python scripts/colab/run_screen.py --screen m35-cosine-chat-schema --seed 43
  python scripts/colab/run_screen.py --screen cosine --cpu-check   # same flow, tiny random model, no Drive or GPU
"""

import argparse
import contextlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.colab.run_stage import (DEFAULT_DRIVE_ROOT, DEFAULT_GENERATOR, LOCAL_BIRD_ROOT, LOCAL_DB_DIR,  # noqa: E402
                                     build_env, code_provenance, ensure_drive, has_checkpoint, parse_overrides)
from src.training.checkpoint_sync import digest, verify  # noqa: E402
from src.training.run_owner import check_owner, owned  # noqa: E402

# The B4 recipe. The peak learning rate (2e-4), batch size 1 and LoRA alpha (2 x rank) are trainer defaults.
CONTROL = dict(
    sft_data="runs/m2-data-seed42/filter/sft_train_filtered.jsonl",
    sft_sha256="688eda7abe7e84b5fdd3194100326debf6e6350e6c6705c0c7fe43aaf0a93cbe",
    expected_rows=6697, generator=DEFAULT_GENERATOR, model_revision="488639f1ff808d1d3d0ba301aef8c11461451ec5",
    seed=42, lambda_jepa=0.1, accumulation=8, max_length=2048, max_steps=838, lr_schedule="constant",
    warmup_steps=0, lora_rank=16, prompt_format="v2", start_from=None,
    # Saving does not change the training. 100 keeps rank 64 (about 1.4 GB per checkpoint) under 15 GB of Drive.
    save_steps=100,
    split="cal_a662", schema_mode="sprime", base_weights="nf4", max_prompt_length=2048, max_new_tokens=256,
    sprime_file="runs/m1-grounding-seed42-r2/export/s_prime_cal_a.jsonl",
    sprime_sha256="3a42211bf614eb1f4b99a3c64c165fb76ad2c33307a34e69cab167dce42eaa65",
    torch="2.11.0+cu128",  # Colab runtime 2026.07
)
SCREEN_DATA = "runs/m7-m32-data-seed42/47afcf1b0b26"  # Built by scripts/build_screen_data.py at 47afcf1.
# None in sft_data or max_new_tokens: not fixed yet, the screen cannot run.
FACTORS = {
    "control": {},
    "cosine": dict(lr_schedule="cosine", warmup_steps=42),
    "epoch2": dict(start_from="control", max_steps=1676),
    "rank64": dict(lora_rank=64),
    "schema": dict(sft_data=f"{SCREEN_DATA}/sft_schema.jsonl",
                   sft_sha256="121257cc6ea430f2b19754c5568dfc9cea2c25b6bf8047e2da877c3b4b4e3ddd",
                   max_length=3072, max_prompt_length=3072, schema_mode="sprime_rich"),
    # 512: output_cap of src/training/screen_data.py for the longest completion of the file, 381 tokens.
    "trace": dict(sft_data=f"{SCREEN_DATA}/sft_trace.jsonl",
                  sft_sha256="32577c8914179bff4a9efea496b0c50be0aabae42f26e5fc4dc4e591412194f0", max_new_tokens=512),
    "len3072": dict(max_length=3072, max_steps=897, expected_rows=7176),  # ceil(7,176 / 8) steps: one pass, as the control
    "chat": dict(prompt_format="v2chat"),
    "longcot": dict(sft_data=None, sft_sha256=None, max_new_tokens=None),
}
# Evaluations of the finished control; they choose no factor.
DIAGNOSTICS = {
    "fp16": dict(split="cal_a300", base_weights="fp16"),
    "gold_tables": dict(split="cal_a300", schema_mode="gold_tables"),
}
CHECK20 = dict(max_steps=20, save_steps=10, dropped_rows=942)  # One save before the end, so a resume starts there.
CHECK20_TOLERANCE = 0.001  # Largest absolute loss difference of a repeated step; fixed before the first run.
# Three steps: the last one follows a save, so it holds all a long run holds. Rows: 3 steps x 8.
MEM3072 = dict(max_length=3072, max_prompt_length=3072, max_steps=3, save_steps=2, expected_rows=24, fitting_rows=7176)
RUNS = {**FACTORS, **DIAGNOSTICS, "check20": CHECK20, "mem3072": MEM3072}
SEED = CONTROL["seed"]
CONTROL_SEEDS = (SEED, 43, 44)  # T97-S: the control is repeated, no screen is.
# The final recipe (T100): its two arms differ in this value only.
FINAL = {"final-jepa": CONTROL["lambda_jepa"], "final-nojepa": 0}
FINAL_FACTORS = ("cosine", "epoch2", "schema", "trace", "len3072", "chat")
# M35: every combination of an odd number of the five factors. Each factor is in 8 runs, 4 per seed; seed 43 holds the runs
# with both or none of cosine and chat, so that pair cannot be told from the seed.
M35_FACTORS = ("cosine", "chat", "schema", "len3072", "trace")
CELLS = {
    **dict.fromkeys(("m35-schema", "m35-trace", "m35-len3072", "m35-schema-len3072-trace", "m35-cosine-chat-schema",
                     "m35-cosine-chat-trace", "m35-cosine-chat-len3072", "m35-cosine-chat-schema-len3072-trace"), 43),
    **dict.fromkeys(("m35-cosine", "m35-cosine-schema-trace", "m35-cosine-schema-len3072", "m35-cosine-len3072-trace",
                     "m35-chat", "m35-chat-schema-trace", "m35-chat-schema-len3072", "m35-chat-len3072-trace"), 44),
}
MEMORY_CHECKS = ("mem3072", "m35-mem")
OWN_DATA = {"schema", "trace", "len3072"}  # Each has its own training rows; together they need a file of JOINT_DATA.
JOINT_FILES = "runs/m7-m32-joint-seed42/c0d756ca68e5"  # Built by scripts/build_screen_data.py --joint at c0d756c.
# Rows and sha256 as in report.json of that folder. A set with a value None is refused.
JOINT_DATA = {
    frozenset({"schema", "len3072"}): dict(sft_data=f"{JOINT_FILES}/sft_schema_len3072.jsonl",
        sft_sha256="42c54507ef01334ce483cb1b7bb6807413227e5e8e1df31eb8e29af547fca6fe", expected_rows=6996),
    # max_new_tokens: output_cap of this file in report.json.
    frozenset({"schema", "len3072", "trace"}): dict(sft_data=f"{JOINT_FILES}/sft_schema_len3072_trace.jsonl",
        sft_sha256="be5073121e97107515ba8264937f6447cb00550d0af23f34b58db59793cc3748", expected_rows=6979, max_new_tokens=512),
    frozenset({"schema", "trace"}): dict(sft_data=f"{JOINT_FILES}/sft_schema_trace.jsonl",
        sft_sha256="6bf9cc97e0106dcbeaa60374e8aa3a5bfb07519a4a01d10494710578f77e39dd", expected_rows=6697, max_new_tokens=512),
    frozenset({"len3072", "trace"}): dict(sft_data=f"{JOINT_FILES}/sft_len3072_trace.jsonl",
        sft_sha256="5773c4b588d09dd74685589b6dfb1e39228c08104c4708408f179339d61bf47d", expected_rows=7155, max_new_tokens=512),
}
# What an evaluation after cal-A changes in the configuration of its run; data_sha256 as in data/manifest.json.
SPLITS = {
    "cal_b": dict(split="cal_b", sprime_file="runs/m1-grounding-seed42-r2/export/s_prime_cal_b.jsonl",
                  sprime_sha256="1c2b2294557824a85a0424b642c41d944c126bdf1460a13d05283dbfeab498e0",
                  data_file="data/cal_b.jsonl", data_sha256="8c2a175513ca4e14b8e1ffeaa76a53b08274230b20f5809d1c29612f63b067d6"),
    "bird_dev": dict(split="bird_dev", sprime_file="runs/m1-grounding-seed42-r2/export/s_prime_test.jsonl",
                     sprime_sha256="c2709f0e4d2e88379a4cddb392851eb38ee2bb6e58641d2f94902fb66a8fcab5",
                     data_file="data/test.jsonl", data_sha256="c95d7c38b797fdfa2b5658f294710a888963d1d132c8abaa5a12de3b61736bff"),
}
# The stored control of seed 42, the only run of other code that is evaluated on a split (cal_b); same configuration.
CONTROL_CODE = dict(commit="c67c57e16ccb4139f7dba04b5c357afdc5f4201b", code_hash="e3cb10a5945e1ceb8b4677291f11c9d6c7c2ea2704ecb0e55bcc6af2349322eb")
# Variable of the S5.4 cell of Notebook 05 -> the evaluation option it carries.
S54_OPTIONS = {"S54_RUN_DIR": "--run-dir", "S54_BASELINE": "--baseline", "S54_SCHEMA_MODE": "--schema-mode",
               "S54_MAX_PROMPT_LENGTH": "--max-prompt-length", "S54_MAX_NEW_TOKENS": "--max-new-tokens",
               "SPRIME_FILE": "--sprime-file", "GENERATOR_CHECKPOINT": "--checkpoint", "DATA_DIR": "--data-dir",
               "TRAINING_DATA_PATHS": "--train-data", "PROMPT_FORMAT": "--prompt-format", "SEED": "--seed"}
RECIPE = Path(__file__).with_name("final_recipe.json")
CPU_RECIPE = dict(state="frozen", factors=["cosine", "chat"], sha256="cpu-check")  # Tests the flow; chooses nothing.


def unique_keys(pairs: List[tuple]) -> Dict[str, object]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("a key is repeated")  # json would keep the last one silently.
    return dict(pairs)


def read_recipe() -> Dict[str, object]:
    try:
        recipe = json.loads(RECIPE.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        if not isinstance(recipe, dict) or set(recipe) != {"state", "factors"}:
            raise ValueError("it must be an object with the keys state and factors only")
        if not isinstance(recipe["factors"], list) or not all(isinstance(factor, str) for factor in recipe["factors"]):
            raise ValueError("factors must be a list of names")
        return dict(recipe, sha256=digest(RECIPE))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Refusing the final recipe: {RECIPE.name} is not valid ({exc}). Nothing was written or trained.") from exc


def final_config(name: str, seed: int, recipe: Dict[str, object]) -> Dict[str, object]:
    """The control with every factor of the frozen recipe."""
    if seed not in CONTROL_SEEDS:
        raise SystemExit(f"Refusing {name} with seed {seed}: the final recipe runs with seeds {CONTROL_SEEDS}.")
    factors = recipe["factors"]
    if recipe["state"] != "frozen":
        raise SystemExit(f"Refusing {name}: the final recipe is {recipe['state']}, not frozen. Nothing was written or "
                         f"trained. The factors are fixed in {RECIPE.name} after the meeting.")
    refused = [factor for factor in factors if factor not in FINAL_FACTORS]
    if refused or not factors or len(set(factors)) != len(factors):
        raise SystemExit(f"Refusing {name}: {factors} must be one or more different names of {FINAL_FACTORS}.")
    return {**combined_config(name, factors), "seed": seed, "lambda_jepa": FINAL[name], "factors": factors,
            "recipe_sha256": recipe["sha256"]}


def combined_config(name: str, factors: List[str]) -> Dict[str, object]:
    """The control with every factor of the list. The step counts follow from the rows and the M34 rule."""
    own = OWN_DATA & set(factors)
    joint: Dict[str, object] = JOINT_DATA.get(frozenset(own), {})
    if len(own) > 1 and not joint:
        raise SystemExit(f"Refusing {name}: a joint data file for {sorted(own)} is missing.")
    if None in joint.values():
        raise SystemExit(f"Refusing {name}: the joint data file for {sorted(own)} is not pinned yet. Nothing was written "
                         "or trained. Build it, then fill in JOINT_DATA in run_screen.py.")
    if "epoch2" in factors and "cosine" not in factors:
        raise SystemExit(f"Refusing {name}: epoch2 without cosine has no rule for one fresh run.")
    changes: Dict[str, object] = {}
    for factor in factors:
        for key, value in FACTORS[factor].items():
            if key in joint or key in ("start_from", "max_steps", "warmup_steps"):
                continue  # Set below for the combination.
            if changes.setdefault(key, value) != value:
                raise SystemExit(f"Refusing {name}: two factors of {factors} set {key} to different values.")
    config = {**CONTROL, **changes, **joint}
    # M34: epoch2 with cosine is one fresh run of two epochs; one decay to the last step, warm-up 5 % of the steps.
    config["max_steps"] = math.ceil(config["expected_rows"] / config["accumulation"]) * (2 if "epoch2" in factors else 1)
    if "cosine" in factors:
        config["warmup_steps"] = round(0.05 * config["max_steps"])
    return config


def screen_config(name: str, seed: int = SEED, recipe: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    if name in FINAL:
        return final_config(name, seed, recipe or read_recipe())
    if name in CELLS:
        if seed != CELLS[name]:
            raise SystemExit(f"Refusing {name} with seed {seed}: M35 runs it with seed {CELLS[name]} only.")
        factors = name.split("-")[1:]
        return {**combined_config(name, factors), "seed": seed, "factors": factors}
    if seed != SEED and (name != "control" or seed not in CONTROL_SEEDS):
        raise SystemExit(f"Refusing {name} with seed {seed}: only the control runs with seeds {CONTROL_SEEDS}, "
                         f"everything else with {SEED}.")
    if name == "m35-mem":  # 5 % of three steps: no warm-up.
        config = combined_config(name, list(M35_FACTORS))
        return {**config, **MEM3072, "fitting_rows": config["expected_rows"], "warmup_steps": 0, "factors": list(M35_FACTORS)}
    config = {**CONTROL, **RUNS[name], "seed": seed}
    if config["sft_data"] is None or config["max_new_tokens"] is None:
        raise SystemExit(f"Screen {name} is not ready: its data file and settings are not fixed yet.")
    return config


def split_config(name: str, config: Dict[str, object], split: str) -> Dict[str, object]:
    """The configuration of a run, evaluated on another split."""
    if name not in FINAL and (name, config["seed"], split) != ("control", SEED, "cal_b"):
        raise SystemExit(f"Refusing {name} with seed {config['seed']} on {split}: only the final recipe is evaluated there, "
                         f"and the control with seed {SEED} on cal_b.")
    return {**config, **SPLITS[split]}


def run_name(name: str, seed: object) -> str:
    return f"{name if name in FINAL or name.startswith('m35-') else f'm32-{name}'}-seed{seed}"


def train_run_id(name: str, seed: object = SEED) -> str:
    return f"m3-{run_name(name, seed)}"


def evaluation_dir(root: Path, name: str, seed: object = SEED) -> Path:
    return root / "runs" / f"m5-eval-{run_name(name, seed)}"


def training_dir(root: Path, name: str, seed: object = SEED) -> Path:
    return root / "runs" / train_run_id(name, seed) / "train" / "sft_jepa_3b"


def training_env(config: Dict[str, object], root: Path) -> Dict[str, str]:
    """Notebook 02 variables of a configuration; every factor is explicit, so the shell cannot change one."""
    return {"SFT_DATA": f"{root.as_posix()}/{config['sft_data']}", "GENERATOR_MODEL": str(config["generator"]),
            "MODEL_REVISION": str(config["model_revision"]), "SEED": str(config["seed"]),
            "LAMBDA_JEPA": str(config["lambda_jepa"]), "GRAD_ACCUM": str(config["accumulation"]),
            "MAX_LENGTH": str(config["max_length"]), "MAX_STEPS": str(config["max_steps"]),
            "SAVE_STEPS": str(config["save_steps"]), "LR_SCHEDULE": str(config["lr_schedule"]),
            "WARMUP_STEPS": str(config["warmup_steps"]), "LORA_RANK": str(config["lora_rank"]),
            "PROMPT_FORMAT": str(config["prompt_format"]), "SFT_EXPECTED_ROWS": str(config["expected_rows"] or "")}


def evaluation_args(name: str, config: Dict[str, object], root: Path, checkpoint: Path) -> List[str]:
    sprime = ["--sprime-file", str(root / str(config["sprime_file"]))] if config["schema_mode"] != "gold_tables" else []
    overlap = ["--train-data", str(root / "data" / "train.jsonl")] if config["split"] in SPLITS else []
    return ["--run-dir", str(evaluation_dir(root, name, config["seed"])), "--baseline", "b4",
            "--split", str(config["split"]), "--checkpoint", str(checkpoint),
            "--schema-mode", str(config["schema_mode"]), *sprime,
            "--data-dir", str(root / "data"), "--prompt-format", str(config["prompt_format"]),
            "--seed", str(config["seed"]), "--base-weights", str(config["base_weights"]),
            "--max-prompt-length", str(config["max_prompt_length"]), "--max-new-tokens", str(config["max_new_tokens"]),
            *overlap]


def launch_record(name: str, config: Dict[str, object], provenance: Dict[str, object]) -> Dict[str, object]:
    return {"screen": name, "config": config, "commit": provenance["commit"], "code_hash": provenance["code_hash"]}


def changed_keys(path: Path, record: Dict[str, object]) -> List[str]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    return sorted(k for k in {*saved, *record} if saved.get(k) != record.get(k))


@contextlib.contextmanager
def claim_run(run_dir: Path, record: Dict[str, object], *more: Path) -> Iterator[None]:
    """The first launch fixes commit and configuration of a run id; a later one must match them.

    Owns run_dir and the folders in `more` for the block; nothing is written before every check passed."""
    path = run_dir / "screen.json"
    first = not path.exists()
    changed = [] if first else changed_keys(path, record)
    if changed:
        raise SystemExit(f"Refusing {run_dir}: it was started with another {', '.join(changed)}. "
                         "Restore that code or use a new run id.")
    if first and any(run_dir.glob("launch-*.json")):
        raise SystemExit(f"Refusing {run_dir}: it holds a run that this command did not start.")
    with owned([run_dir, *more]):
        if first:
            with path.open("x", encoding="utf-8") as f:
                json.dump(record, f, indent=2)
        yield


def drive_unreadable(path: Path, exc: OSError) -> SystemExit:
    return SystemExit(f"STOPPED: Drive could not be read at {path} ({exc!r}). It was left as it is; "
                      "run the same command again.")


def set_aside(path: Path, label: str = "damaged") -> None:
    """Renames, never deletes. The leading dot hides the result from every checkpoint search."""
    target = path.with_name(f".{label}-{path.name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    check_owner()
    path.rename(target)
    print(f"SET ASIDE {path} as {target.name}", flush=True)


def valid_checkpoint(path: Path) -> bool:
    """False when missing or damaged. Stops when Drive cannot be read: that says nothing about the checkpoint."""
    def fail(exc: OSError) -> None:
        raise exc
    try:
        if not path.is_dir():
            return False
        try:
            return verify(path) is not None  # The trainer always writes a manifest; without one the save was cut.
        except ValueError:
            for _ in os.walk(path, onerror=fail):  # A folder that cannot be listed looks like missing files.
                pass
            return False
    except OSError as exc:
        raise drive_unreadable(path, exc) from exc


def repair_training(out: Path) -> None:
    """Makes the run's own training folder resumable after a cut."""
    for path in sorted(out.glob("checkpoint-*")):
        if re.fullmatch(r"checkpoint-\d+", path.name) and not valid_checkpoint(path):
            set_aside(path)
    log = out / "metrics.jsonl"
    if log.exists() and not log.read_bytes().endswith(b"\n"):
        with log.open("ab") as f:
            f.write(b"\n")  # Else the first row of the next launch joins the torn line and is lost.


def read_metrics(out: Path) -> List[Dict[str, object]]:
    rows = []
    path = out / "metrics.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass  # A cut session can leave a torn line.
    return rows


def finished_checkpoint(out: Path, max_steps: object) -> Optional[Path]:
    """Final checkpoint of a completed training, else None, also when that checkpoint is damaged."""
    if not any(r.get("event") == "finished" and r["optimizer_steps"] == max_steps for r in read_metrics(out)):
        return None
    checkpoint = out / f"checkpoint-{max_steps}"
    return checkpoint if valid_checkpoint(checkpoint) else None


def control_checkpoint(name: str, config: Dict[str, object], root: Path, provenance: Dict[str, object]) -> Path:
    """Final checkpoint of the control that `name` builds on: finished, same code, same configuration."""
    checkpoint = finished_checkpoint(training_dir(root, "control"), CONTROL["max_steps"])
    if checkpoint is None:
        raise SystemExit(f"{name} needs the control, which is not finished in {root}, or its final checkpoint is damaged. "
                         "Run --screen control first; it continues or repairs its own folder.")
    path = root / "runs" / train_run_id("control") / "screen.json"
    if not path.exists():
        raise SystemExit(f"Refusing {name}: {path} is missing, so the control cannot be traced to its code.")
    expected = {**config, **{key: CONTROL[key] for key in RUNS[name]}}  # The configuration without its own factor.
    changed = changed_keys(path, launch_record("control", expected, provenance))
    if changed:
        raise SystemExit(f"Refusing {name}: the control was trained with another {', '.join(changed)}. "
                         f"Run {name} from the commit written in {path}.")
    return checkpoint


def start_checkpoint(name: str, config: Dict[str, object], root: Path, control: Optional[Path] = None) -> Optional[str]:
    """Explicit checkpoint for a first launch; None when run_stage decides (own checkpoint, or step 0)."""
    out = training_dir(root, name, config["seed"])
    if has_checkpoint(out):
        return None
    if any(r.get("optimizer_updated") and r["step"] % config["save_steps"] == 0 for r in read_metrics(out)):
        print(f"RESTART: {out} was trained past a save but holds no valid checkpoint. "
              f"Training starts again from {control or 'step 0'}.", flush=True)
    return str(control) if control else None


def results_dir(name: str, config: Dict[str, object], root: Path) -> Path:
    folder = str(config["schema_mode"]) + ("_fp16" if config["base_weights"] == "fp16" else "")
    return evaluation_dir(root, name, config["seed"]) / str(config["split"]) / folder


def readable_json(path: Path) -> Optional[Dict[str, object]]:
    """None when the file is missing or torn."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    except OSError as exc:
        raise drive_unreadable(path, exc) from exc


def evaluation_finished(results: Path) -> bool:
    """All three result files are whole; a cut can leave any of them missing or torn."""
    metrics, cost = readable_json(results / "metrics.json"), readable_json(results / "cost.json")
    if metrics is None or cost is None:
        return False
    try:
        lines = (results / "predictions.jsonl").read_text(encoding="utf-8").split("\n")
        return len([json.loads(line) for line in lines if line]) == metrics.get("n")
    except (FileNotFoundError, ValueError):
        return False
    except OSError as exc:
        raise drive_unreadable(results, exc) from exc


def evaluate_checkpoint(name: str, config: Dict[str, object], root: Path, checkpoint: Path,
                        evaluate: Callable[[List[str]], None]) -> Path:
    """Runs the evaluation unless it is finished. Returns the folder with the evaluation files."""
    results = results_dir(name, config, root)
    if not evaluation_finished(results):
        # The evaluation writes these again from generations.partial.jsonl; stored answers are not generated again.
        for file in ("predictions.jsonl", "metrics.json", "cost.json"):
            if (results / file).exists():
                set_aside(results / file)
        if (results / "meta.json").exists() and readable_json(results / "meta.json") is None:
            set_aside(results / "meta.json")
        print(f"SCREEN {name}: evaluating {checkpoint}", flush=True)
        check_owner()
        evaluate(evaluation_args(name, config, root, checkpoint))
    return results


def run_screen(name: str, config: Dict[str, object], root: Path, provenance: Dict[str, object],
               train: Callable[[str, Dict[str, str]], None], evaluate: Callable[[List[str]], None]) -> Path:
    """Training, then evaluation; finished parts are skipped. Returns the folder with the evaluation files."""
    run_id, out = train_run_id(name, config["seed"]), training_dir(root, name, config["seed"])
    control = control_checkpoint(name, config, root, provenance) if config["start_from"] else None
    with claim_run(root / "runs" / run_id, launch_record(name, config, provenance), evaluation_dir(root, name, config["seed"])):
        checkpoint = finished_checkpoint(out, config["max_steps"])
        if checkpoint is None:
            repair_training(out)
            if results_dir(name, config, root).exists():  # Its answers come from a final checkpoint that is gone.
                set_aside(results_dir(name, config, root), "replaced")
            env, source = training_env(config, root), start_checkpoint(name, config, root, control)
            if source:
                env["RESUME_FROM_CHECKPOINT"] = source
            print(f"SCREEN {name}: training,", f"from {source}" if source else
                  "resuming the newest checkpoint" if has_checkpoint(out) else "from step 0", flush=True)
            check_owner()
            train(run_id, env)
            checkpoint = finished_checkpoint(out, config["max_steps"])
            if checkpoint is None:
                raise SystemExit(f"Training of {name} ended before step {config['max_steps']}; "
                                 "read the executed notebook.")
        results = evaluate_checkpoint(name, config, root, checkpoint, evaluate)
    print(f"SCREEN_DONE {name} {results}", flush=True)
    return results


def check_cal_a(name: str, config: Dict[str, object], root: Path, provenance: Dict[str, object]) -> Path:
    """Final checkpoint of a run that finished its training and cal-A 662 with this code and configuration. Only reads."""
    checkpoint, results = finished_checkpoint(training_dir(root, name, config["seed"]), config["max_steps"]), results_dir(name, config, root)
    meta = readable_json(results / "meta.json") if evaluation_finished(results) else None
    if checkpoint is None or meta is None or not (root / "runs" / train_run_id(name, config["seed"]) / "screen.json").exists():
        raise SystemExit(f"Refusing {name}: its training or its cal-A 662 evaluation is not finished in {root}, or a file is "
                         "damaged. Nothing was written. Run the same command without --split first.")
    expected = {"commit": provenance["commit"], **{key: config[key] for key in (
        "split", "seed", "prompt_format", "schema_mode", "max_prompt_length", "max_new_tokens")}}
    changed = sorted(key for key in expected if meta.get(key) != expected[key])
    if changed:
        raise SystemExit(f"Refusing {name}: {results} was made with another {', '.join(changed)}. Nothing was written.")
    return checkpoint


def run_split(name: str, config: Dict[str, object], split: str, root: Path, provenance: Dict[str, object],
              evaluate: Callable[[List[str]], None]) -> Path:
    """Evaluates a finished run on a split after cal-A; config is that of the run itself. Trains nothing."""
    target, run_dir = split_config(name, config, split), root / "runs" / train_run_id(name, config["seed"])
    saved = readable_json(run_dir / "screen.json") if name == "control" else None
    code = CONTROL_CODE if saved and saved.get("commit") == CONTROL_CODE["commit"] else provenance
    checkpoint = check_cal_a(name, config, root, code)
    with claim_run(run_dir, launch_record(name, config, code),
                   evaluation_dir(root, name, config["seed"])):
        results = evaluate_checkpoint(name, target, root, checkpoint, evaluate)
    if not evaluation_finished(results):  # A notebook that skipped its cell ends without an error.
        raise SystemExit(f"The evaluation of {name} on {split} ended without complete results in {results}; read the output above.")
    print(f"SPLIT_DONE {name} {split} {results}", flush=True)
    return results


def run_diagnostic(name: str, config: Dict[str, object], root: Path, provenance: Dict[str, object],
                   evaluate: Callable[[List[str]], None]) -> Path:
    """One evaluation of the finished control in its own folder; the control is only read."""
    checkpoint = control_checkpoint(name, config, root, provenance)
    with claim_run(evaluation_dir(root, name), launch_record(name, config, provenance)):
        results = evaluate_checkpoint(name, config, root, checkpoint, evaluate)
    label = "ORACLE upper bound, never a system result: " if config["schema_mode"] == "gold_tables" else ""
    print(f"DIAGNOSTIC_DONE {name} {label}{results}", flush=True)
    return results


def read_launches(out: Path) -> List[Dict[str, object]]:
    """Rows and the loss per step of every training launch in the log."""
    launches: List[Dict[str, object]] = []
    for row in read_metrics(out):
        if row.get("event") == "config":
            launches.append(dict(rows=(row["config"]["examples"], row["config"]["dropped_overlength"]), losses={}))
        elif row.get("optimizer_updated") and launches:
            launches[-1]["losses"][row["step"]] = row["loss"]
    return launches


def repeated_steps(config: Dict[str, object]) -> List[int]:
    """Two steps past the save. The first depends on weights and random state, the second also on the optimizer state.

    shortcut: a lost optimizer state can change the second loss by less than the tolerance (0.00008 on the CPU model);
    compare the optimizer tensors themselves if that must be excluded."""
    return [config["save_steps"] + 1, config["save_steps"] + 2]


def killed_launch(launches: List[Dict[str, object]], config: Dict[str, object]) -> Optional[Dict[str, object]]:
    """The launch that wrote the save, if it also logged both later steps; only it shows them without a resume."""
    writer = next((launch for launch in reversed(launches) if config["save_steps"] in launch["losses"]), None)
    return writer if writer and all(step in writer["losses"] for step in repeated_steps(config)) else None


def check_resume_log(out: Path, config: Dict[str, object]) -> Optional[str]:
    """Proof from the training log that the last launch continued the save; None when the log lacks a needed step."""
    launches, save, rows = read_launches(out), config["save_steps"], (config["expected_rows"], config["dropped_rows"])
    last = next((launch for launch in reversed(launches) if launch["losses"]), None)
    if last is None:
        return None
    first = min(last["losses"])
    if first != save + 1:
        raise SystemExit(f"CHECK20_FAILED: the last launch started at step {first}, not at {save + 1} after "
                         f"checkpoint-{save}. Do not start the control; report {out}.")
    seen = {launch["rows"] for launch in launches}
    if seen != {rows}:
        raise SystemExit(f"CHECK20_FAILED: rows kept / dropped {sorted(seen)}, expected {rows}. "
                         f"Do not start the control; report {out}.")
    killed = killed_launch(launches, config)
    if killed is None or any(step not in last["losses"] for step in repeated_steps(config)):
        return None
    pairs = [(step, killed["losses"][step], last["losses"][step]) for step in repeated_steps(config)]
    text = ", ".join(f"step {step} {before:.6f} / {after:.6f}" for step, before, after in pairs)
    if not all(abs(before - after) <= CHECK20_TOLERANCE for _, before, after in pairs):
        raise SystemExit(f"CHECK20_FAILED: loss before the kill / after the resume: {text}; allowed difference "
                         f"{CHECK20_TOLERANCE}. Do not start the control; report {out}.")
    return (f"stopped after checkpoint-{save}, resumed at step {first} in a new process, finished step "
            f"{config['max_steps']}; rows {rows[0]} kept / {rows[1]} dropped; loss before / after the resume: {text}")


def run_check20(config: Dict[str, object], root: Path, provenance: Dict[str, object], train: Callable[..., None]) -> None:
    """Trains two steps past the first save, kills the training, resumes it in a new process and checks the log."""
    run_id, out, save = train_run_id("check20"), training_dir(root, "check20"), config["save_steps"]
    saved, target = out / f"checkpoint-{save}", repeated_steps(config)[-1]

    def past_save() -> bool:
        launches = read_launches(out)
        return (saved / "COMPLETE").is_file() and bool(launches) and target in launches[-1]["losses"]

    with claim_run(root / "runs" / run_id, launch_record("check20", config, provenance)):
        finished = finished_checkpoint(out, config["max_steps"]) is not None
        if not finished:
            repair_training(out)
        proof = check_resume_log(out, config) if finished else None
        if proof is None:
            # A launch cut before `target` cannot be continued into a proof: both sides would then come from a resume.
            if finished or not saved.is_dir() or killed_launch(read_launches(out), config) is None:
                if out.exists() and read_launches(out):
                    print(f"CHECK20: no launch holds a valid checkpoint-{save} and the losses up to step {target}; "
                          "starting again from step 0", flush=True)
                for path in sorted(out.glob("checkpoint-*")):
                    set_aside(path, "replaced")
                print(f"CHECK20: training from step 0, will be killed after step {target}", flush=True)
                check_owner()
                train(run_id, training_env(config, root), past_save)
            print("CHECK20: resuming the newest checkpoint in a new process", flush=True)
            check_owner()
            train(run_id, training_env(config, root))
            if finished_checkpoint(out, config["max_steps"]) is None:
                raise SystemExit(f"CHECK20_FAILED: training ended before step {config['max_steps']}; report {out}.")
            proof = check_resume_log(out, config)
        if proof is None:
            raise SystemExit(f"CHECK20_INCOMPLETE: the log lacks the loss of a step in {repeated_steps(config)}. "
                             "Run the same command again; it repeats the check from step 0.")
    print(f"CHECK20_OK {run_id}: {proof}", flush=True)


def run_and_kill(command: List[str], ready: Callable[[], bool]) -> None:
    """Kills the command and all its children, without cleanup, as soon as ready() holds: a cut session."""
    import psutil
    process = subprocess.Popen(command, cwd=str(REPO))
    try:
        while process.poll() is None and not ready():
            time.sleep(1)
        code = process.poll()
    finally:
        with contextlib.suppress(psutil.NoSuchProcess):
            parent = psutil.Process(process.pid)
            tree = [parent, *parent.children(recursive=True)]  # The notebook kernel has its own process group.
            for member in tree:
                with contextlib.suppress(psutil.NoSuchProcess):
                    member.kill()
            psutil.wait_procs(tree, timeout=60)
        process.wait()
    if code is not None:
        raise SystemExit(f"Training ended by itself (exit code {code}) before the planned stop; read the output above.")
    print("Training killed on purpose after the save.", flush=True)


class GpuOutOfMemory(Exception):
    """The GPU ran out of memory in a child process."""


def run_for_memory(command: List[str], **options) -> None:
    """subprocess.run(check=True) that shows the output and tells an out-of-memory error from any other failure."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                               errors="replace", **options)
    line_of_error = None
    with process.stdout:
        for line in process.stdout:
            print(line, end="", flush=True)
            if re.search(r"CUDA (error: )?out of memory", line, re.I):
                line_of_error = line_of_error or re.sub(r"\x1b\[[\d;]*m", "", line).strip()
    code = process.wait()
    if code and line_of_error:
        raise GpuOutOfMemory(line_of_error)
    if code:
        raise SystemExit(f"The command ended with exit code {code}, not for lack of GPU memory. This says nothing about "
                         "the 3,072-token screens; read the output above, then run the same command again.")


def longest_rows(rows: List[Dict[str, object]], tokenizer, count: int, limit: int) -> Dict[str, object]:
    """Lines (from 0) and token counts of the `count` longest training examples and of the longest prompt that fit."""
    from src.training.train_sft_generator import CompletionOnlyDataCollator
    collator = CompletionOnlyDataCollator(tokenizer, max_length=10**9)
    items = [collator.encode_example(row) for row in rows]
    examples = sorted(((len(item["input_ids"]), -i) for i, item in enumerate(items) if len(item["input_ids"]) <= limit), reverse=True)
    prompts = [(item["pred_position"] + 1, -i) for i, item in enumerate(items) if item["pred_position"] < limit]
    return dict(fitting_rows=len(examples), lines=[-i for _, i in examples[:count]], row_tokens=[n for n, _ in examples[:count]],
                prompt_line=-max(prompts)[1], prompt_tokens=max(prompts)[0])


def pick_mem3072_rows(root: str, name: str, tokenizer=None) -> None:
    """Writes longest_rows.jsonl (training input) and longest_rows.json (lengths) into the run folder."""
    root, config = Path(root), screen_config(name)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["generator"], revision=config["model_revision"])
    source = [line for line in (root / str(config["sft_data"])).read_bytes().split(b"\n") if line]
    picked = longest_rows([json.loads(line) for line in source], tokenizer, config["expected_rows"], config["max_length"])
    if picked["fitting_rows"] != config["fitting_rows"]:
        raise SystemExit(f"{picked['fitting_rows']} rows fit {config['max_length']} tokens, expected "
                         f"{config['fitting_rows']}; stop and report")
    run_dir = root / "runs" / train_run_id(name)
    check_owner()
    (run_dir / "longest_rows.jsonl").write_bytes(b"".join(source[i] + b"\n" for i in picked["lines"]))
    (run_dir / "longest_rows.json").write_text(json.dumps(picked), encoding="utf-8")


def answer_longest_prompt(root: str, name: str, checkpoint: str) -> None:
    """One answer with the trained weights, loaded as in the evaluation; writes generation.json into the run folder."""
    import types
    try:
        import resource  # noqa: F401
    except ImportError:  # Windows: see cpu_check.
        sys.modules["resource"] = types.ModuleType("resource")
    import torch
    from src.evaluation.generator_only import make_hf_generate_fn
    from src.training.runtime import load_causal_model
    config, run_dir = screen_config(name), Path(root) / "runs" / train_run_id(name)
    line = json.loads((run_dir / "longest_rows.json").read_text(encoding="utf-8"))["prompt_line"]
    source = [text for text in (Path(root) / str(config["sft_data"])).read_bytes().split(b"\n") if text]
    row = json.loads(source[line])
    model, tokenizer = load_causal_model(checkpoint, training=False, device="cuda:0", base_weights=str(config["base_weights"]))
    generate = make_hf_generate_fn(model, tokenizer, str(config["prompt_format"]), config["max_prompt_length"], config["max_new_tokens"])
    started = time.perf_counter()
    result = generate(row["question"], row["schema"], row.get("evidence") or "")
    if result["overlength"]:
        raise SystemExit("The prompt was not generated from: it is over the limit.")
    check_owner()
    (run_dir / "generation.json").write_text(json.dumps(dict(
        prompt_tokens=result["tokens_in"], output_tokens=result["tokens_out"], seconds=time.perf_counter() - started,
        gpu=torch.cuda.get_device_name(0), peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(0))), encoding="utf-8")


def training_memory(out: Path) -> Dict[str, object]:
    """Peaks and seconds per step of the last training launch in the log."""
    rows = read_metrics(out)
    first = max((i for i, row in enumerate(rows) if row.get("event") == "config"), default=len(rows))
    steps = [row for row in rows[first:] if "step" in row]
    times = [row["time_unix"] for row in [*rows[first:first + 1], *steps]]
    return dict(steps=[row["step"] for row in steps], seconds_per_step=[round(b - a, 1) for a, b in zip(times, times[1:])],
                **{key: max((row.get(name) or 0 for row in steps), default=0) for key, name in (
                    ("peak_allocated_bytes", "peak_vram_bytes"), ("peak_reserved_bytes", "peak_reserved_bytes"))})


def run_mem3072(name: str, config: Dict[str, object], root: Path, provenance: Dict[str, object], train: Callable[..., None],
                call: Callable[..., None]) -> None:
    """Trains on the longest rows, then answers the longest prompt. Only a GPU out-of-memory error means FAILED."""
    run_dir, out = root / "runs" / train_run_id(name), training_dir(root, name)
    saved = run_dir / "memory.json"
    with claim_run(run_dir, launch_record(name, config, provenance)):
        report = readable_json(saved)
        if report is None:
            if not all((run_dir / file).exists() for file in ("longest_rows.jsonl", "longest_rows.json")):
                call("pick_mem3072_rows", str(root), name)
            report = dict(result="MEM3072_OK", error=None)
            try:
                checkpoint = finished_checkpoint(out, config["max_steps"])
                if checkpoint is None:
                    for path in sorted(out.glob("checkpoint-*")):  # A resumed launch would not show its first steps.
                        set_aside(path, "replaced")
                    check_owner()
                    train(train_run_id(name),
                          dict(training_env(config, root), SFT_DATA=(run_dir / "longest_rows.jsonl").as_posix()))
                    checkpoint = finished_checkpoint(out, config["max_steps"])
                    if checkpoint is None:
                        raise SystemExit(f"Training of {name} ended before step {config['max_steps']}; read the executed notebook.")
                call("answer_longest_prompt", str(root), name, str(checkpoint))
            except GpuOutOfMemory as exc:
                report.update(result="MEM3072_FAILED", error=str(exc))
            generation = readable_json(run_dir / "generation.json") if report["error"] is None else None
            picked = readable_json(run_dir / "longest_rows.json")
            report.update(row_tokens=picked["row_tokens"], prompt_tokens=picked["prompt_tokens"],
                          training=training_memory(out), generation=generation)
            check_owner()
            saved.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    line = f"{report['result']} {train_run_id(name)} {saved}"
    if report["result"] != "MEM3072_OK":
        raise SystemExit(f"{line}: {report['error']}")
    print(line, flush=True)


def check_inputs(config: Dict[str, object], root: Path) -> None:
    import torch
    if torch.__version__ != config["torch"] or not torch.cuda.is_available():
        raise SystemExit(f"Wrong runtime: torch {torch.__version__}, CUDA {torch.cuda.is_available()}; "
                         f"need torch {config['torch']} on a GPU (Colab runtime 2026.07).")
    for file, sha in (("sft_data", "sft_sha256"), ("sprime_file", "sprime_sha256"), ("data_file", "data_sha256")):
        if file not in config:  # Only a split after cal-A names its data file; the evaluation checks that of cal-A.
            continue
        path = root / str(config[file])
        if digest(path) != config[sha]:
            raise SystemExit(f"{path} differs from the frozen sha256; stop and report.")


def checked_run(command: List[str], **options) -> None:
    subprocess.run(command, check=True, **options)


def colab_train(root: Path, run: Callable[..., None] = checked_run, stage: str = "sft") -> Callable[..., None]:
    def train(run_id: str, env: Dict[str, str], stop: Optional[Callable[[], bool]] = None) -> None:
        pairs = [arg for key, value in env.items() for arg in ("--set", f"{key}={value}")]
        command = [sys.executable, str(REPO / "scripts" / "colab" / "run_stage.py"), "--stage", stage,
                   "--run-id", run_id, "--drive-root", str(root), *pairs]
        if stop:
            run_and_kill(command, stop)
        else:
            run(command, cwd=str(REPO))
    return train


def installed_env(run_dir: str) -> Dict[str, str]:
    # A new session that only evaluates has not run Notebook 02, which installs the pinned packages.
    env = dict(os.environ, PIPELINE_MODE="train", INSTALL_DEPS="1", KAGGLE_OUTPUT_DIR=run_dir, HF_HOME="/content/hf-cache")
    install = "from src.training.kaggle import install_dependencies; install_dependencies('.', 'sft_jepa_3b')"
    subprocess.run([sys.executable, "-c", install], check=True, cwd=str(REPO), env=env)
    return env


def colab_evaluate(args: List[str]) -> None:
    env = installed_env(args[1])
    subprocess.run([sys.executable, str(REPO / "scripts" / "eval_generator_only.py"), *args, "--db-dir", LOCAL_DB_DIR],
                   check=True, cwd=str(REPO), env=env)


def colab_evaluate_dev(root: Path, run: Callable[..., None] = checked_run) -> Callable[[List[str]], None]:
    """BIRD-dev through the S5.4 cell of Notebook 05 (QUC s7); only that cell opens the gate of the evaluation."""
    def evaluate(args: List[str]) -> None:
        options = dict(zip(args[::2], args[1::2]))
        # The last three are explicit, so the shell cannot add V1 or V0-F or move the descriptions.
        env = {**{key: options[flag] for key, flag in S54_OPTIONS.items()}, "RUN_S54_BIRD_DEV": "1", "RUN_S54_V1": "0",
               "RUN_S54_V0F": "0", "S54_BIRD_ROOT": LOCAL_BIRD_ROOT}
        colab_train(root, run, "evaluation")(Path(options["--run-dir"]).name, env)
    return evaluate


def colab_call(function: str, root: str, name: str, *args: str) -> None:
    """One function of this module in its own process, which frees the GPU at its end."""
    code = f"import sys; from scripts.colab.run_screen import {function}; {function}(*sys.argv[1:])"
    run_for_memory([sys.executable, "-c", code, root, name, *args], cwd=str(REPO),
                   env=installed_env(str(Path(root) / "runs" / train_run_id(name))))


# --------------------------------------------------------------------------- CPU check

class SimulatedCut(Exception):
    """A session cut in the middle of training or evaluation."""


def tiny_config(config: Dict[str, object]) -> Dict[str, object]:
    """Same factors, a few steps: 838 and 897 become 4, 1,676 becomes 8, warm-up 42 becomes 1."""
    tiny = dict(config, sft_data="sft.jsonl", sprime_file="s_prime.jsonl", expected_rows=8, accumulation=2, save_steps=2,
                max_steps=int(config["max_steps"]) * 4 // 838, warmup_steps=min(1, config["warmup_steps"]),
                max_new_tokens=8)
    if "fitting_rows" in config:  # A memory check keeps its steps.
        return dict(tiny, max_steps=3, expected_rows=6, fitting_rows=8)
    # check20 keeps its shape: one save, halfway.
    return dict(tiny, max_steps=6, save_steps=3, dropped_rows=0) if "dropped_rows" in config else tiny


def tiny_model():
    """Random one-layer Qwen2 and a byte tokenizer: no download, and no LoRA, so the rank is not exercised."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    core = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    core.pre_tokenizer, core.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    # Transformers 4.51 also returns token_type_ids by default, which Qwen2 generate refuses.
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                        model_input_names=["input_ids", "attention_mask"])
    torch.manual_seed(42)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)), tokenizer


def tiny_train(root: Path, run_id: str, env: Dict[str, str], wrap: Callable[[Callable], Callable]) -> None:
    """Notebook 02 with the tiny model; `wrap` wraps its forward pass, to cut the training."""
    from unittest.mock import patch
    from src.training.train_sft_generator import optional_training_kwargs, run_sft_training
    model, tokenizer = tiny_model()
    model.forward = wrap(model.forward)
    out = root / "runs" / run_id / "train" / "sft_jepa_3b"
    resume = env.get("RESUME_FROM_CHECKPOINT") or ("latest" if has_checkpoint(out) else "none")
    with patch.dict(os.environ, env):
        run_sft_training(data_path=env["SFT_DATA"], output_dir=str(out), model=model, tokenizer=tokenizer,
                         device="cpu", max_steps=env["MAX_STEPS"], max_length=int(env["MAX_LENGTH"]),
                         save_steps=int(env["SAVE_STEPS"]), seed=int(env["SEED"]),
                         gradient_accumulation_steps=int(env["GRAD_ACCUM"]), lambda_jepa=float(env["LAMBDA_JEPA"]),
                         resume_from_checkpoint=resume, **optional_training_kwargs(env))


def tiny_train_process(root: str, run_id: str, env: str, hang: str) -> None:
    """One training process of the check20 CPU check; `hang` makes it wait, two steps past the save, to be killed."""
    settings, calls = json.loads(env), []

    def wrap(forward: Callable) -> Callable:
        def wrapped(*args, **kwargs):
            calls.append(1)
            if hang and len(calls) > (int(settings["SAVE_STEPS"]) + 2) * int(settings["GRAD_ACCUM"]):
                time.sleep(600)
            return forward(*args, **kwargs)
        return wrapped
    tiny_train(Path(root), run_id, settings, wrap)


def s54_command(command: List[str]) -> tuple:
    """(command, environment) that Notebook 05 starts for this run_stage command. Runs the cell; starts nothing."""
    import types
    from unittest.mock import patch
    options = list(zip(command, command[1:]))
    pairs = [value for flag, value in options if flag == "--set"]
    env = build_env("evaluation", dict(options)["--drive-root"], dict(options)["--run-id"], parse_overrides(pairs), False)
    cells = json.loads((REPO / "notebooks" / "05_end_to_end_evaluation.ipynb").read_text(encoding="utf-8"))["cells"]
    source = "".join(next(cell for cell in cells if cell.get("id") == "05-cell-s54-birddev")["source"])
    started = []
    with patch.dict(os.environ, env, clear=True), \
            patch("subprocess.run", lambda command, **options: started.append((command, options["env"]))):
        exec(source, dict(os=os, sys=sys, Path=Path, REPO_DIR=REPO, SMOKE=False, SEED=int(env["SEED"]),
                          paths=types.SimpleNamespace(data_dir=Path(env["KAGGLE_DATA_DIR"]))))
    (result,) = started
    return result


def cpu_check(name: str, seed: int = SEED, split: Optional[str] = None) -> None:
    """The real flow, trainer and evaluation on a tiny model, with one cut in training and one in evaluation.

    With a split: the run is finished without a cut, then its evaluation on the split is cut once."""
    import sqlite3
    import types
    from unittest.mock import patch
    try:
        import resource  # noqa: F401
    except ImportError:  # Windows: src.evaluation.metrics imports this POSIX module; stubbed as in the tests.
        sys.modules["resource"] = types.ModuleType("resource")
    from scripts.eval_generator_only import parse_args, run_eval_generator_only
    from src.evaluation import generator_only
    cuts = ({"evaluate"} if split or name in DIAGNOSTICS else {"train", "evaluate"} if name in FACTORS or name in FINAL
            or name in CELLS else set())

    def cut_once(part: str, call: Callable, at: int) -> Callable:
        calls = []

        def wrapped(*args, **kwargs):
            calls.append(1)
            if part in cuts and len(calls) == at:
                cuts.remove(part)
                raise SimulatedCut(part)
            return call(*args, **kwargs)
        return wrapped

    def train(run_id: str, env: Dict[str, str], stop: Optional[Callable[[], bool]] = None) -> None:
        if name == "check20":  # Real processes, really killed.
            code = "import sys; from scripts.colab.run_screen import tiny_train_process; tiny_train_process(*sys.argv[1:])"
            command = [sys.executable, "-c", code, str(root), run_id, json.dumps(env), "1" if stop else ""]
            run_and_kill(command, stop) if stop else subprocess.run(command, check=True, cwd=str(REPO))
        else:  # The cut comes after the first save of this launch.
            tiny_train(root, run_id, env, lambda forward: cut_once("train", forward, 6))

    def evaluate(argv: List[str]) -> None:
        args = parse_args([*argv, "--db-dir", str(root), "--bird-root", str(root)])
        model, tokenizer = tiny_model()
        generate = generator_only.make_hf_generate_fn(type(model).from_pretrained(args.checkpoint), tokenizer,
                                                      args.prompt_format, args.max_prompt_length, args.max_new_tokens)
        data = root / "data" / "retrieval_dev.jsonl"
        with patch.multiple(generator_only, CAL_A_SIZE=size, CAL_A_SHA256=generator_only.sha256_file(data)):
            run_eval_generator_only(args, generate_fn=cut_once("evaluate", generate, 3), tokenizer=tokenizer,
                                    expected_bird_dev_n=size, expected_bird_dev_dbs=1, expected_cal_b_n=size)

    def notebook05(command: List[str], **options) -> None:
        started, env = s54_command(command)
        with patch.dict(os.environ, env):
            evaluate(started[2:])

    config = tiny_config(screen_config(name, seed, CPU_RECIPE))
    size = 662 if name in DIAGNOSTICS else 4  # The cal-A 300 sample is defined on the full file only.
    stems = {"retrieval_dev": "s_prime.jsonl", **{Path(s["data_file"]).stem: s["sprime_file"] for s in SPLITS.values()}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data").mkdir()
        connection = sqlite3.connect(root / "tiny.sqlite")
        connection.execute("CREATE TABLE t(x)")
        connection.close()
        (root / "train" / "train_databases" / "tiny" / "database_description").mkdir(parents=True)
        row = dict(db_id="tiny", evidence="", schema="CREATE TABLE t(x);", SQL="SELECT COUNT(*) FROM t")
        for path, rows in {
            root / "sft.jsonl": [dict(row, question=f"Train {i}?") for i in range(8)],
            root / "data" / "train.jsonl": [dict(row, question=f"Train {i}?") for i in range(8)],
            **{root / "data" / f"{stem}.jsonl": [dict(row, question=f"Test {i}?") for i in range(size)] for stem in stems},
            **{root / file: [dict(question_id=f"{stem}:{i}", db_id="tiny", tables=["t"]) for i in range(size)]
               for stem, file in stems.items()},
        }.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
        with patch.dict(CONTROL, max_steps=4), patch.dict(os.environ, CHECKPOINT_SYNC_ENABLED="0"):
            if name == "check20":
                for _ in range(2):  # The second time it only reads the log again.
                    run_check20(config, root, code_provenance(), train)
                print("CPU_CHECK_OK check20 (tiny random model: not a result)", flush=True)
                return
            if name in MEMORY_CHECKS:
                def call(function: str, *args: str) -> None:  # The trained model has no LoRA adapter to load here.
                    with patch.dict(globals(), screen_config=lambda name: config):
                        if function == "pick_mem3072_rows":
                            pick_mem3072_rows(*args, tokenizer=tiny_model()[1])
                        else:
                            (root / "runs" / train_run_id(name) / "generation.json").write_text('{"gpu": null}')
                for _ in range(2):  # The second time it only prints the saved report.
                    run_mem3072(name, config, root, code_provenance(), train, call)
                print(f"CPU_CHECK_OK {name} (tiny random model: no memory measured, no answer generated)", flush=True)
                return
            if config["start_from"] or name in DIAGNOSTICS:
                kept, cuts = cuts, set()
                run_screen("control", tiny_config(screen_config("control")) | {"max_steps": 4}, root,
                           code_provenance(), train, lambda argv: None)
                cuts = kept
            if split:
                kept, cuts = cuts, set()
                run_screen(name, config, root, code_provenance(), train, evaluate)
                cuts = kept
            for _ in range(3):
                try:
                    results = (run_split(name, config, split, root, code_provenance(),
                                         colab_evaluate_dev(root, notebook05) if split == "bird_dev" else evaluate) if split
                               else run_diagnostic(name, config, root, code_provenance(), evaluate) if name in DIAGNOSTICS
                               else run_screen(name, config, root, code_provenance(), train, evaluate))
                except SimulatedCut as cut:
                    print(f"CPU_CHECK simulated cut in {cut}; same command again", flush=True)
            meta = json.loads((results / "meta.json").read_text(encoding="utf-8"))
        assert not cuts, f"no cut happened in {cuts}"
        assert len((results / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == min(size, 300)
        assert meta["split"] == (split or config["split"])
        print(f"CPU_CHECK_OK {name}{f' {split}' if split else ''} {Path(meta['checkpoint']).name} (tiny random model: not a result)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screen", required=True, choices=[*RUNS, *FINAL, *CELLS, "m35-mem"], help="a screen, or one of the names above")
    parser.add_argument("--seed", type=int, default=SEED, help="43 or 44: the control, the final recipe and the runs of M35 only")
    parser.add_argument("--split", choices=list(SPLITS), help="evaluate a finished run on this split instead; trains nothing")
    parser.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--cpu-check", action="store_true", help="tiny model in a temporary folder; writes nothing to Drive")
    args = parser.parse_args()
    config = screen_config(args.screen, args.seed, CPU_RECIPE if args.cpu_check else None)
    inputs = split_config(args.screen, config, args.split) if args.split else config
    if args.cpu_check:
        cpu_check(args.screen, args.seed, *([args.split] if args.split else []))
        return
    ensure_drive(args.drive_root)
    root, provenance = Path(args.drive_root), code_provenance()
    if provenance["dirty"]:
        raise SystemExit("Refusing a dirty working tree: a screen must be traceable to a commit.")
    check_inputs(inputs, root)
    if args.split:
        run_split(args.screen, config, args.split, root, provenance,
                  colab_evaluate_dev(root) if args.split == "bird_dev" else colab_evaluate)
    elif args.screen == "check20":
        run_check20(config, root, provenance, colab_train(root))
    elif args.screen in MEMORY_CHECKS:
        import torch
        if torch.cuda.get_device_name(0) != "Tesla T4":
            raise SystemExit(f"The memory check is for a Tesla T4, not {torch.cuda.get_device_name(0)}.")
        run_mem3072(args.screen, config, root, provenance, colab_train(root, run_for_memory), colab_call)
    elif args.screen in DIAGNOSTICS:
        run_diagnostic(args.screen, config, root, provenance, colab_evaluate)
    else:
        run_screen(args.screen, config, root, provenance, colab_train(root), colab_evaluate)


if __name__ == "__main__":
    main()
