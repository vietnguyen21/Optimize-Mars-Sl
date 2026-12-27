"""
Runs one frozen M32 configuration on Google Colab: training (Notebook 02), then cal-A 662, greedy, with S'.

Each screen changes one factor of the control. Rerunning the same command after a cut session resumes the
training and the evaluation; another commit or configuration under the same run id is refused.
Outputs: <drive-root>/runs/m3-m32-<screen>-seed42/ (training) and runs/m5-eval-m32-<screen>-seed42/ (evaluation).

Example:
  python scripts/colab/run_screen.py --screen control
  python scripts/colab/run_screen.py --screen cosine --cpu-check   # same flow, tiny random model, no Drive or GPU
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.colab.run_stage import (DEFAULT_DRIVE_ROOT, DEFAULT_GENERATOR, LOCAL_DB_DIR,  # noqa: E402
                                     code_provenance, ensure_drive, has_checkpoint)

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
# None in sft_data or max_new_tokens: not fixed yet (T98 phase B), the screen cannot run.
FACTORS = {
    "control": {},
    "cosine": dict(lr_schedule="cosine", warmup_steps=42),
    "epoch2": dict(start_from="control", max_steps=1676),
    "rank64": dict(lora_rank=64),
    "schema": dict(sft_data=None, sft_sha256=None, max_length=3072, max_prompt_length=3072),
    "trace": dict(sft_data=None, sft_sha256=None, max_new_tokens=None),
    "len3072": dict(max_length=3072, max_steps="epoch", expected_rows=None),  # epoch: ceil(kept rows / accumulation)
    "chat": dict(prompt_format="v2chat"),
    "longcot": dict(sft_data=None, sft_sha256=None, max_new_tokens=None),
}


def screen_config(name: str) -> Dict[str, object]:
    config = {**CONTROL, **FACTORS[name]}
    if config["sft_data"] is None or config["max_new_tokens"] is None:
        raise SystemExit(f"Screen {name} is not ready: T98 phase B has not fixed its data file and settings yet.")
    return config


def train_run_id(name: str) -> str:
    return f"m3-m32-{name}-seed42"


def training_dir(root: Path, name: str) -> Path:
    return root / "runs" / train_run_id(name) / "train" / "sft_jepa_3b"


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
    return ["--run-dir", str(root / "runs" / f"m5-eval-m32-{name}-seed42"), "--baseline", "b4",
            "--split", str(config["split"]), "--checkpoint", str(checkpoint),
            "--schema-mode", str(config["schema_mode"]), "--sprime-file", str(root / str(config["sprime_file"])),
            "--data-dir", str(root / "data"), "--prompt-format", str(config["prompt_format"]),
            "--seed", str(config["seed"]), "--base-weights", str(config["base_weights"]),
            "--max-prompt-length", str(config["max_prompt_length"]), "--max-new-tokens", str(config["max_new_tokens"])]


def claim_run(run_dir: Path, record: Dict[str, object]) -> None:
    """The first launch fixes commit and configuration of a run id; a later one must match them."""
    path = run_dir / "screen.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k in {*saved, *record} if saved.get(k) != record.get(k))
        if changed:
            raise SystemExit(f"Refusing {run_dir}: it was started with another {', '.join(changed)}. "
                             "Restore that code or use a new run id.")
        return
    if any(run_dir.glob("launch-*.json")):
        raise SystemExit(f"Refusing {run_dir}: it holds a run that this command did not start.")
    run_dir.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)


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
    """Final checkpoint of a completed training, else None. "epoch" takes the step count the trainer recorded."""
    rows = read_metrics(out)
    if max_steps == "epoch":
        max_steps = next((r["config"]["max_steps"] for r in reversed(rows) if r.get("event") == "config"), None)
    if not any(r.get("event") == "finished" and r["optimizer_steps"] == max_steps for r in rows):
        return None
    checkpoint = out / f"checkpoint-{max_steps}"
    if not (checkpoint / "COMPLETE").is_file():
        raise SystemExit(f"{out} is finished but {checkpoint.name} is not complete on Drive; stop and report.")
    return checkpoint


def start_checkpoint(name: str, config: Dict[str, object], root: Path) -> Optional[str]:
    """Explicit checkpoint for a first launch; None when run_stage decides (own checkpoint, or step 0)."""
    out = training_dir(root, name)
    if has_checkpoint(out):
        return None
    if any(r.get("optimizer_updated") and r["step"] % config["save_steps"] == 0 for r in read_metrics(out)):
        raise SystemExit(f"{out} trained past a save but holds no checkpoint; refusing a silent restart. Report it.")
    if config["start_from"] is None:
        return None
    source = finished_checkpoint(training_dir(root, str(config["start_from"])), CONTROL["max_steps"])
    if source is None:
        raise SystemExit(f"Screen {name} continues from {config['start_from']}, which is not finished in {root}.")
    return str(source)


def run_screen(name: str, config: Dict[str, object], root: Path, provenance: Dict[str, object],
               train: Callable[[str, Dict[str, str]], None], evaluate: Callable[[List[str]], None]) -> Path:
    """Training, then evaluation; finished parts are skipped. Returns the folder with the evaluation files."""
    run_dir, out = root / "runs" / train_run_id(name), training_dir(root, name)
    claim_run(run_dir, {"screen": name, "config": config,
                        "commit": provenance["commit"], "code_hash": provenance["code_hash"]})
    checkpoint = finished_checkpoint(out, config["max_steps"])
    if checkpoint is None:
        env, source = training_env(config, root), start_checkpoint(name, config, root)
        if source:
            env["RESUME_FROM_CHECKPOINT"] = source
        print(f"SCREEN {name}: training,", f"from {source}" if source else
              "resuming the newest checkpoint" if has_checkpoint(out) else "from step 0", flush=True)
        train(train_run_id(name), env)
        checkpoint = finished_checkpoint(out, config["max_steps"])
        if checkpoint is None:
            raise SystemExit(f"Training of {name} ended before step {config['max_steps']}; read the executed notebook.")
    args = evaluation_args(name, config, root, checkpoint)
    results = Path(args[1]) / str(config["split"]) / str(config["schema_mode"])
    if not (results / "cost.json").exists():  # Written last.
        if (results / "predictions.jsonl").exists():
            raise SystemExit(f"{results} was cut while the result files were written; stop and report.")
        print(f"SCREEN {name}: evaluating {checkpoint}", flush=True)
        evaluate(args)
    print(f"SCREEN_DONE {name} {results}", flush=True)
    return results


def check_inputs(config: Dict[str, object], root: Path) -> None:
    import torch
    from src.training.checkpoint_sync import digest
    if torch.__version__ != config["torch"] or not torch.cuda.is_available():
        raise SystemExit(f"Wrong runtime: torch {torch.__version__}, CUDA {torch.cuda.is_available()}; "
                         f"need torch {config['torch']} on a GPU (Colab runtime 2026.07).")
    for key in ("sft", "sprime"):
        path = root / str(config["sft_data" if key == "sft" else "sprime_file"])
        if digest(path) != config[f"{key}_sha256"]:
            raise SystemExit(f"{path} differs from the frozen sha256; stop and report.")


def colab_train(root: Path) -> Callable[[str, Dict[str, str]], None]:
    def train(run_id: str, env: Dict[str, str]) -> None:
        pairs = [arg for key, value in env.items() for arg in ("--set", f"{key}={value}")]
        subprocess.run([sys.executable, str(REPO / "scripts" / "colab" / "run_stage.py"), "--stage", "sft",
                        "--run-id", run_id, "--drive-root", str(root), *pairs], check=True, cwd=str(REPO))
    return train


def colab_evaluate(args: List[str]) -> None:
    # A new session that only evaluates has not run Notebook 02, which installs the pinned packages.
    env = dict(os.environ, PIPELINE_MODE="train", INSTALL_DEPS="1", KAGGLE_OUTPUT_DIR=args[1], HF_HOME="/content/hf-cache")
    install = "from src.training.kaggle import install_dependencies; install_dependencies('.', 'sft_jepa_3b')"
    subprocess.run([sys.executable, "-c", install], check=True, cwd=str(REPO), env=env)
    subprocess.run([sys.executable, str(REPO / "scripts" / "eval_generator_only.py"), *args, "--db-dir", LOCAL_DB_DIR],
                   check=True, cwd=str(REPO), env=env)


# --------------------------------------------------------------------------- CPU check

class SimulatedCut(Exception):
    """A session cut in the middle of training or evaluation."""


def tiny_config(config: Dict[str, object]) -> Dict[str, object]:
    """Same factors, a few steps: 838 becomes 4, 1,676 becomes 8, warm-up 42 becomes 1."""
    steps = config["max_steps"]
    return dict(config, sft_data="sft.jsonl", sprime_file="s_prime.jsonl", expected_rows=8, accumulation=2, save_steps=2,
                max_steps=steps if steps == "epoch" else int(steps) * 4 // 838, warmup_steps=min(1, config["warmup_steps"]),
                max_new_tokens=8)


def tiny_model():
    """Random one-layer Qwen2 and a byte tokenizer: no download, and no LoRA, so the rank is not exercised."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    core = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    core.pre_tokenizer, core.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    torch.manual_seed(42)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)), tokenizer


def cpu_check(name: str) -> None:
    """The real flow, trainer and evaluation on a tiny model, with one cut in training and one in evaluation."""
    import sqlite3
    import types
    from unittest.mock import patch
    try:
        import resource  # noqa: F401
    except ImportError:  # Windows: src.evaluation.metrics imports this POSIX module; stubbed as in the tests.
        sys.modules["resource"] = types.ModuleType("resource")
    from scripts.eval_generator_only import parse_args, run_eval_generator_only
    from src.evaluation import generator_only
    from src.training.train_sft_generator import optional_training_kwargs, run_sft_training
    cuts = {"train", "evaluate"}

    def cut_once(part: str, call: Callable, at: int) -> Callable:
        calls = []

        def wrapped(*args, **kwargs):
            calls.append(1)
            if part in cuts and len(calls) == at:
                cuts.remove(part)
                raise SimulatedCut(part)
            return call(*args, **kwargs)
        return wrapped

    def train(run_id: str, env: Dict[str, str]) -> None:
        model, tokenizer = tiny_model()
        model.forward = cut_once("train", model.forward, 6)  # After the first save of this launch.
        out = root / "runs" / run_id / "train" / "sft_jepa_3b"
        resume = env.get("RESUME_FROM_CHECKPOINT") or ("latest" if has_checkpoint(out) else "none")
        with patch.dict(os.environ, env):
            run_sft_training(data_path=env["SFT_DATA"], output_dir=str(out), model=model, tokenizer=tokenizer,
                             device="cpu", max_steps=env["MAX_STEPS"], max_length=int(env["MAX_LENGTH"]),
                             save_steps=int(env["SAVE_STEPS"]), seed=int(env["SEED"]),
                             gradient_accumulation_steps=int(env["GRAD_ACCUM"]), lambda_jepa=float(env["LAMBDA_JEPA"]),
                             resume_from_checkpoint=resume, **optional_training_kwargs(env))

    def evaluate(argv: List[str]) -> None:
        args = parse_args([*argv, "--db-dir", str(root)])
        model, tokenizer = tiny_model()
        generate = generator_only.make_hf_generate_fn(type(model).from_pretrained(args.checkpoint), tokenizer,
                                                      args.prompt_format, args.max_prompt_length, args.max_new_tokens)
        data = root / "data" / "retrieval_dev.jsonl"
        with patch.multiple(generator_only, CAL_A_SIZE=4, CAL_A_SHA256=generator_only.sha256_file(data)):
            run_eval_generator_only(args, generate_fn=cut_once("evaluate", generate, 3))

    config = tiny_config(screen_config(name))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data").mkdir()
        connection = sqlite3.connect(root / "tiny.sqlite")
        connection.execute("CREATE TABLE t(x)")
        connection.close()
        row = dict(db_id="tiny", evidence="", schema="CREATE TABLE t(x);", SQL="SELECT COUNT(*) FROM t")
        for path, rows in {
            root / "sft.jsonl": [dict(row, question=f"Train {i}?") for i in range(8)],
            root / "data" / "retrieval_dev.jsonl": [dict(row, question=f"Test {i}?") for i in range(4)],
            root / "s_prime.jsonl": [dict(question_id=f"retrieval_dev:{i}", db_id="tiny", tables=["t"]) for i in range(4)],
        }.items():
            path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
        with patch.dict(CONTROL, max_steps=4), patch.dict(os.environ, CHECKPOINT_SYNC_ENABLED="0"):
            if config["start_from"]:
                kept, cuts = cuts, set()
                run_screen("control", tiny_config(screen_config("control")) | {"max_steps": 4}, root,
                           code_provenance(), train, evaluate)
                cuts = kept
            for _ in range(3):
                try:
                    results = run_screen(name, config, root, code_provenance(), train, evaluate)
                except SimulatedCut as cut:
                    print(f"CPU_CHECK simulated cut in {cut}; same command again", flush=True)
            meta = json.loads((results / "meta.json").read_text(encoding="utf-8"))
        assert not cuts, f"no cut happened in {cuts}"
        assert len((results / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 4
        print(f"CPU_CHECK_OK {name} {Path(meta['checkpoint']).name} (tiny random model: not a result)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screen", required=True, choices=list(FACTORS))
    parser.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--cpu-check", action="store_true", help="tiny model in a temporary folder; writes nothing to Drive")
    args = parser.parse_args()
    config = screen_config(args.screen)
    if args.cpu_check:
        cpu_check(args.screen)
        return
    ensure_drive(args.drive_root)
    root, provenance = Path(args.drive_root), code_provenance()
    if provenance["dirty"]:
        raise SystemExit("Refusing a dirty working tree: a screen must be traceable to a commit.")
    check_inputs(config, root)
    run_screen(args.screen, config, root, provenance, colab_train(root), colab_evaluate)


if __name__ == "__main__":
    main()
