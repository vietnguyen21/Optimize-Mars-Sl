"""
Runs the Spider test (T105) on Google Colab: S' once, then B4 seed 42 and the base model on the same 2,147 questions.

Order: files and databases from spider_data.zip, S' of both splits, its retrieval metrics and prompt lengths, the smoke of
both arms on 20 dev questions, the full run of B4, the full run of the base model, the scores.
Rerunning the same command after a cut session goes on where it stopped: a finished part is never run again, nothing is
overwritten, and another commit, configuration or runtime is refused. S', its metrics, the prompt lengths and scores.json
are in <drive-root>/runs/m7-spider-sprime-seed42/, the answers in runs/m7-spider-{b4,b1}-seed42/spider_{smoke,test}/sprime/.
Last line on success: SPIDER_DONE. A check that fails ends with SPIDER_STOP; the same command then stops again.

Example:
  python scripts/colab/run_spider.py
"""

import argparse
import functools
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Set

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.colab.run_screen import (CONTROL, claim_run, drive_unreadable, evaluation_finished,  # noqa: E402
                                      readable_json, set_aside)
from scripts.colab.run_stage import DEFAULT_DRIVE_ROOT, DEFAULT_GENERATOR, code_provenance, ensure_drive  # noqa: E402
from scripts.eval_s53_stats import read_jsonl_lf  # noqa: E402
from scripts.prepare_spider import SPIDER_SPLITS, prepare, verified_rows  # noqa: E402
from src.training.checkpoint_sync import digest  # noqa: E402
from src.training.run_owner import check_owner  # noqa: E402

LOCAL = Path("/content/spider")  # Not the BIRD folder; rebuilt from the zip in every session.
CONFIG: Dict[str, Any] = dict(
    zip="data/spider/spider_data.zip",  # Its sha256 is pinned in prepare_spider.py.
    train_data="data/train.jsonl", train_sha256="6ecf204c2200cc8132600ce9476fef90da57ca8a1885da77505fbb914c5d8c6f",
    retriever="runs/m1-grounding-seed42-r2/train/grounding/final", top_k=25,
    grounding_device="cpu",  # As in the earlier exports of S'; it also leaves the GPU to the generator.
    adapter="runs/m3-sft-jepa-seed42/train/sft_jepa_3b/checkpoint-838",
    adapter_sha256="b2b92cf3901bebf79eaa1437d14d4a28928509d0bf64ae7d9dc8200434f22f24",
    generator=DEFAULT_GENERATOR, model_revision=CONTROL["model_revision"],
    seed=42, prompt_format="v2", base_weights="nf4", max_prompt_length=2048, max_new_tokens=256,
)
SPRIME_RUN = "m7-spider-sprime-seed42"
ARMS = {"b4": "m7-spider-b4-seed42", "b1": "m7-spider-b1-seed42"}
SMOKE, TEST = "spider_smoke", "spider_test"
# Smoke gate, fixed before the first run. EX is no gate. The base model executed 52 % of its BIRD-dev answers and B4 78 %,
# so a common gate of 10 of 20 would stop a healthy base model about once in three runs.
MAX_EMPTY, MIN_EXECUTING = 5, {"b4": 10, "b1": 5}
SPRIME_FIELDS = {"question_id", "db_id", "tables", "columns", "join_edges", "retriever_checkpoint", "commit"}
# run(name, *args): a script of scripts/ or a function of this module, in its own process.
Run = Callable[..., None]


def stop(message: str) -> SystemExit:
    return SystemExit(f"SPIDER_STOP: {message} Change nothing and report this line.")


def checked_digest(path: Path) -> str:
    try:
        return digest(path)
    except FileNotFoundError:
        raise stop(f"{path} is missing.") from None
    except OSError as exc:
        raise drive_unreadable(path, exc) from exc


def place(source: Path, target: Path) -> None:
    """Copies a finished file to Drive in one step, so a cut never leaves half a file under its name."""
    check_owner()
    temporary = target.with_name(f".{target.name}.tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


# --------------------------------------------------------------------------- S'

def texts(value: Any) -> List[str]:
    return [text for item in value for text in texts(item)] if isinstance(value, list) else [str(value)]


def table_names(db_path: Path) -> Set[str]:
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return {name for name, in connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")}
    finally:
        connection.close()


def check_sprime(path: Path, questions: Sequence[Dict[str, Any]], split: str, db_dir: Path, retriever: str, commit: str) -> None:
    """Stops unless the file holds a usable S' for exactly these questions, and no gold SQL."""
    rows = read_jsonl_lf(path)
    if [row.get("question_id") for row in rows] != [f"{split}:{i}" for i in range(len(questions))]:
        raise stop(f"S' of {split} has {len(rows)} rows that are not the {len(questions)} questions in order.")
    tables_of = {db_id: table_names(db_dir / f"{db_id}.sqlite") for db_id in {question["db_id"] for question in questions}}
    for row, question in zip(rows, questions):
        name = row["question_id"]
        if set(row) != SPRIME_FIELDS:
            raise stop(f"S' row {name} has the fields {sorted(row)}.")
        if row["db_id"] != question["db_id"]:
            raise stop(f"S' row {name} names the database {row['db_id']}, not {question['db_id']}.")
        if not row["tables"] or not set(row["tables"]) <= tables_of[row["db_id"]]:
            raise stop(f"S' row {name} has an empty table list or an unknown table.")
        if (row["retriever_checkpoint"], row["commit"]) != (retriever, commit):
            raise stop(f"S' row {name} comes from another retriever or commit.")
    content = " ".join("\n".join(text for row in rows for value in row.values() for text in texts(value)).lower().split())
    if any(" ".join(question["SQL"].lower().split()) in content for question in questions):
        raise stop(f"S' of {split} holds gold SQL.")


def sprime_path(run_dir: Path, split: str) -> Path:
    return run_dir / f"s_prime_{split}.jsonl"


def verify_sprime(run_dir: Path) -> None:
    """The stored S' files are the ones that were written once."""
    record = readable_json(run_dir / "sprime.json")
    if record is None or set(record["files"]) != set(SPIDER_SPLITS):
        raise stop(f"{run_dir / 'sprime.json'} cannot be read.")
    for split, entry in record["files"].items():
        if checked_digest(sprime_path(run_dir, split)) != entry["sha256"]:
            raise stop(f"{sprime_path(run_dir, split)} changed after it was written.")


def export_sprime(root: Path, local: Path, run_dir: Path, provenance: Dict[str, Any], run: Run) -> None:
    if (run_dir / "sprime.json").exists():
        verify_sprime(run_dir)
        print("SPIDER_STEP S' is stored, reused", flush=True)
        return
    retriever = root / CONFIG["retriever"]
    retriever_sha = checked_digest(retriever / "model.safetensors")  # A missing folder would be looked up on the Hub.
    files = {}
    for split in SPIDER_SPLITS:
        print(f"SPIDER_STEP S' of {split}", flush=True)
        data, out = local / "data" / f"{split}.jsonl", local / "out" / f"s_prime_{split}.jsonl"
        run("export_s_prime.py", "--data_path", str(data), "--db_dir", str(local / "db"), "--out_path", str(out),
            "--retriever_checkpoint", str(retriever), "--commit", provenance["commit"], "--top_k", str(CONFIG["top_k"]))
        questions, data_sha = verified_rows(data, split)
        check_sprime(out, questions, split, local / "db", str(retriever), provenance["commit"])
        files[split] = dict(rows=len(questions), sha256=digest(out), data_sha256=data_sha)
    for split in files:
        if sprime_path(run_dir, split).exists():  # Cut before sprime.json: no run has read it.
            set_aside(sprime_path(run_dir, split), "unrecorded")
        place(local / "out" / f"s_prime_{split}.jsonl", sprime_path(run_dir, split))
    record = dict(files=files, **provenance, retriever=str(retriever), retriever_sha256=retriever_sha,
                  device=CONFIG["grounding_device"], top_k=CONFIG["top_k"])
    (local / "out" / "sprime.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    place(local / "out" / "sprime.json", run_dir / "sprime.json")
    verify_sprime(run_dir)


def count_prompts(data_dir: str, db_dir: str, run_dir: str, out: str, tokenizer: Any = None) -> None:
    """Tokens of every prompt, as the evaluation builds it."""
    from src.evaluation.generator_only import load_sprime, make_sprime_schema_fn
    from src.training.runtime import build_prompt
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["generator"], revision=CONFIG["model_revision"])
    report = {}
    for split in SPIDER_SPLITS:
        rows, _ = verified_rows(Path(data_dir) / f"{split}.jsonl", split)
        schema_fn = make_sprime_schema_fn(load_sprime(sprime_path(Path(run_dir), split)), db_dir)
        lengths = sorted(len(tokenizer.encode(build_prompt(
            row["question"], schema_fn(row, f"{split}:{i}"), row["evidence"], prompt_format=CONFIG["prompt_format"]),
            add_special_tokens=True)) for i, row in enumerate(rows))
        report[split] = dict(n=len(lengths), median=lengths[len(lengths) // 2], max=lengths[-1], limit=CONFIG["max_prompt_length"],
                             over_limit=sum(length > CONFIG["max_prompt_length"] for length in lengths))
    Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")


def measure_sprime(root: Path, local: Path, run_dir: Path, provenance: Dict[str, Any], run: Run) -> None:
    """Reported, no gate: the retriever stays as it is whatever these numbers are."""
    for split in SPIDER_SPLITS:
        target = run_dir / f"retrieval_metrics_{split}.json"
        if readable_json(target) is None:
            print(f"SPIDER_STEP retrieval metrics of {split}", flush=True)
            out = local / "out" / target.name
            run("eval_retrieval.py", "--data_path", str(local / "data" / f"{split}.jsonl"),
                "--s_prime_path", str(sprime_path(run_dir, split)), "--db_dir", str(local / "db"), "--out_path", str(out),
                "--retriever_checkpoint", str(root / CONFIG["retriever"]), "--split", split,
                "--commit", provenance["commit"], "--top_k", str(CONFIG["top_k"]))
            place(out, target)
    target = run_dir / "prompt_lengths.json"
    if readable_json(target) is None:
        print("SPIDER_STEP prompt lengths", flush=True)
        run("count_prompts", str(local / "data"), str(local / "db"), str(run_dir), str(local / "out" / target.name))
        place(local / "out" / target.name, target)
    for name in (*(f"retrieval_metrics_{split}.json" for split in SPIDER_SPLITS), target.name):
        print(name, json.dumps(readable_json(run_dir / name)), flush=True)


# --------------------------------------------------------------------------- arms

def results_dir(root: Path, arm: str, split: str) -> Path:
    return root / "runs" / ARMS[arm] / split / "sprime"


def arm_checkpoint(root: Path, arm: str) -> str:
    return str(root / CONFIG["adapter"]) if arm == "b4" else CONFIG["generator"]


def evaluate_arm(root: Path, local: Path, arm: str, split: str, run: Run) -> None:
    """Runs the evaluation unless it is finished; stored answers are not generated again."""
    results, sprime_dir = results_dir(root, arm, split), root / "runs" / SPRIME_RUN
    if evaluation_finished(results):
        print(f"SPIDER_STEP {arm} on {split} is finished, skipped", flush=True)
        return
    for file in ("predictions.jsonl", "metrics.json", "cost.json"):
        if (results / file).exists():
            set_aside(results / file)
    if (results / "meta.json").exists() and readable_json(results / "meta.json") is None:
        set_aside(results / "meta.json")
    verify_sprime(sprime_dir)
    print(f"SPIDER_STEP {arm} on {split}", flush=True)
    check_owner()
    run("eval_generator_only.py", "--run-dir", str(root / "runs" / ARMS[arm]), "--baseline", arm, "--split", split,
        "--checkpoint", arm_checkpoint(root, arm),
        "--schema-mode", "sprime", "--sprime-file", str(sprime_path(sprime_dir, split)),
        "--data-dir", str(local / "data"), "--db-dir", str(local / "db"), "--train-data", str(root / CONFIG["train_data"]),
        "--prompt-format", CONFIG["prompt_format"], "--seed", str(CONFIG["seed"]), "--base-weights", CONFIG["base_weights"],
        "--max-prompt-length", str(CONFIG["max_prompt_length"]), "--max-new-tokens", str(CONFIG["max_new_tokens"]))
    if not evaluation_finished(results):
        raise stop(f"{arm} on {split} ended without whole result files in {results}.")


def check_smoke(root: Path, arm: str) -> None:
    """Judges the stored answers, so a failed smoke fails again instead of being repeated."""
    rows = read_jsonl_lf(results_dir(root, arm, SMOKE) / "predictions.jsonl")
    empty, executing = sum(not row["pred_sql"].strip() for row in rows), sum(row["exec_ok"] for row in rows)
    text = f"smoke of {arm}: {len(rows)} rows, {empty} empty, {executing} executing"
    if len(rows) < SPIDER_SPLITS[SMOKE][0] or empty > MAX_EMPTY or executing < MIN_EXECUTING[arm]:
        raise stop(f"{text}; needs {SPIDER_SPLITS[SMOKE][0]} rows, at most {MAX_EMPTY} empty, at least {MIN_EXECUTING[arm]} "
                   "executing. The test set was not touched.")
    print(f"SPIDER_STEP {text}: passed", flush=True)


def check_arms(root: Path, split: str, provenance: Dict[str, Any], runtime: Dict[str, Any]) -> None:
    """Each arm ran its own model, and nothing else differs."""
    expected = {"split": split, "n": SPIDER_SPLITS[split][0], f"{split}_sha256": SPIDER_SPLITS[split][2], "limit": None,
                "schema_mode": "sprime", "sprime_file": str(sprime_path(root / "runs" / SPRIME_RUN, split)),
                "prompt_format": CONFIG["prompt_format"], "max_prompt_length": CONFIG["max_prompt_length"],
                "max_new_tokens": CONFIG["max_new_tokens"], "decoding": "greedy", "seed": CONFIG["seed"],
                "dtype": CONFIG["base_weights"], "commit": provenance["commit"], "torch": runtime["torch"],
                "runtime": {key: runtime[key] for key in ("python", "colab_release")}}
    metas = {}
    for arm, run_id in ARMS.items():
        meta = readable_json(results_dir(root, arm, split) / "meta.json") or {}
        own = {"checkpoint": arm_checkpoint(root, arm), "lora_rank": CONTROL["lora_rank"] if arm == "b4" else None}
        wrong = sorted(key for key, value in {**expected, **own}.items() if meta.get(key, "missing") != value)
        if wrong:
            raise stop(f"{arm} on {split} ran with another {', '.join(wrong)}.")
        hashes = {(readable_json(path) or {}).get("code_hash") for path in (root / "runs" / run_id).glob("launch-*.json")}
        if hashes != {provenance["code_hash"]}:
            raise stop(f"{arm} was launched with another code hash.")
        metas[arm] = {key: value for key, value in meta.items() if key not in ("baseline", "checkpoint", "lora_rank")}
    first, second = metas.values()
    if first != second:
        changed = sorted(key for key in {*first, *second} if first.get(key) != second.get(key))
        raise stop(f"the arms differ in {', '.join(changed)} on {split}.")


def score_arms(data: str, db_dir: str, out: str, *predictions: str) -> None:
    from scripts.score_spider import score
    arms = dict(zip(ARMS, map(Path, predictions), strict=True))
    try:
        result = score(Path(data), Path(db_dir), arms)
    except OverflowError:  # mcnemar_exact_binomial from 1,024 discordant pairs on.
        single = {name: score(Path(data), Path(db_dir), {name: path}) for name, path in arms.items()}
        result = dict(single["b4"], arms={name: part["arms"][name] for name, part in single.items()}, mcnemar=None,
                      mcnemar_note="not computed: 1,024 or more discordant pairs; each arm was scored alone")
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")


def store_scores(root: Path, local: Path, run_dir: Path, run: Run) -> Path:
    target = run_dir / "scores.json"
    predictions = {arm: results_dir(root, arm, TEST) / "predictions.jsonl" for arm in ARMS}
    if not target.exists():
        print("SPIDER_STEP scores", flush=True)
        run("score_arms", str(local / "data" / f"{TEST}.jsonl"), str(local / "db"), str(local / "out" / target.name),
            *map(str, predictions.values()))
        place(local / "out" / target.name, target)
    scores = readable_json(target) or {"arms": {}}
    if {arm: entry["predictions_sha256"] for arm, entry in scores["arms"].items()} != {
            arm: checked_digest(path) for arm, path in predictions.items()}:
        raise stop(f"{target} does not belong to the stored predictions.")
    print(json.dumps(scores, indent=2), flush=True)
    return target


def run_spider(root: Path, local: Path, provenance: Dict[str, Any], runtime: Dict[str, Any], run: Run) -> Path:
    """Every part in order; returns the path of scores.json."""
    sprime_dir, arm_dirs = root / "runs" / SPRIME_RUN, [root / "runs" / run_id for run_id in ARMS.values()]
    for name, sha in ((CONFIG["train_data"], CONFIG["train_sha256"]),
                      (f"{CONFIG['adapter']}/adapter_model.safetensors", CONFIG["adapter_sha256"])):
        if checked_digest(root / name) != sha:
            raise stop(f"{root / name} differs from the frozen sha256.")
    if not (sprime_dir / "screen.json").exists() and any(any(path.glob("launch-*.json")) for path in arm_dirs):
        raise stop("an arm folder holds a run that this command did not start.")
    record = dict(screen="spider", config=CONFIG, commit=provenance["commit"], code_hash=provenance["code_hash"], runtime=runtime)
    with claim_run(sprime_dir, record, *arm_dirs):
        print("SPIDER_STEP files and databases", flush=True)
        try:
            prepare(root / CONFIG["zip"], local / "data", local / "db")
        except FileNotFoundError:
            raise stop(f"{root / CONFIG['zip']} is missing.") from None
        except ValueError as exc:
            raise stop(f"{exc}.") from exc
        except OSError as exc:
            raise drive_unreadable(root / CONFIG["zip"], exc) from exc
        (local / "out").mkdir(parents=True, exist_ok=True)
        export_sprime(root, local, sprime_dir, provenance, run)
        measure_sprime(root, local, sprime_dir, provenance, run)
        for arm in ARMS:
            evaluate_arm(root, local, arm, SMOKE, run)
            check_smoke(root, arm)
        check_arms(root, SMOKE, provenance, runtime)
        for arm in ARMS:
            evaluate_arm(root, local, arm, TEST, run)
        check_arms(root, TEST, provenance, runtime)
        scores = store_scores(root, local, sprime_dir, run)
    print(f"SPIDER_DONE {scores}", flush=True)
    return scores


def step_env(run_dir: Path) -> Dict[str, str]:
    """Installs the evaluation profile, which holds the pins of the retriever and of the generator."""
    env = dict(os.environ, PIPELINE_MODE="train", INSTALL_DEPS="1", KAGGLE_OUTPUT_DIR=str(run_dir), HF_HOME="/content/hf-cache",
               GROUNDING_DEVICE=CONFIG["grounding_device"], MODEL_REVISION=CONFIG["model_revision"])
    install = "from src.training.kaggle import install_dependencies; install_dependencies('.', 'evaluation')"
    subprocess.run([sys.executable, "-c", install], check=True, cwd=str(REPO), env=env)
    return env


def colab_run(run_dir: Path) -> Run:
    """Each step in its own process, which frees the GPU at its end."""
    environment = functools.cache(lambda: step_env(run_dir))  # Only when a step is left to run.

    def run(name: str, *args: str) -> None:
        code = f"import sys; from scripts.colab.run_spider import {name}; {name}(*sys.argv[1:])"
        target = [str(REPO / "scripts" / name)] if name.endswith(".py") else ["-c", code]
        result = subprocess.run([sys.executable, *target, *args], cwd=str(REPO), env=environment())
        if result.returncode:
            raise SystemExit(f"SPIDER_FAILED: {name} ended with exit code {result.returncode}; read the output above.")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    root = Path(parser.parse_args().drive_root)
    import torch
    if torch.__version__ != CONTROL["torch"] or not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise SystemExit(f"Wrong runtime: torch {torch.__version__}, CUDA {torch.cuda.is_available()}; "
                         f"need torch {CONTROL['torch']} on a Tesla T4 (Colab runtime 2026.07).")
    ensure_drive(str(root))
    provenance = code_provenance()
    if provenance["dirty"]:
        raise SystemExit("Refusing a dirty working tree: a run must be traceable to a commit.")
    runtime = dict(python=platform.python_version(), torch=str(torch.__version__), colab_release=os.environ.get("COLAB_RELEASE_TAG"))
    run_spider(root, LOCAL, provenance, runtime, colab_run(root / "runs" / SPRIME_RUN))


if __name__ == "__main__":
    main()
