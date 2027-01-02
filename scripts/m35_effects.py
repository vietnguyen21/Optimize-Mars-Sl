"""
Main effects and pair effects of the five factors from the 16 finished runs of M35 (cal-A 662, correct answers of 662).

Reads, per run, screen.json of the training folder and meta.json, metrics.json, cost.json and predictions.jsonl of the
evaluation folder under <drive-root>/runs; writes nothing. A missing, extra, unfinished or different run stops it: effects
are computed from exactly the 16 runs or not at all.

The design holds all combinations with an odd number of factors, so
  main effect of A      = mean of the 8 runs with A - mean of the 8 runs without A
  pair effect of A, B   = (mean with both - mean with A only) - (mean with B only - mean with neither), 4 runs each
  SE of a main effect   = SD x sqrt(1/8 + 1/8) = SD / 2
  SE of a pair effect   = SD x sqrt(4 x 1/4)   = SD
with SD = standard deviation of the three controls. Every factor, and every pair but cosine x chat, has as many runs of
each sign in seed 43 as in seed 44, so a shift between the seeds cancels. cosine x chat has one sign per seed: it cannot
be told from the seed and gets no number.

Example:
  python scripts/m35_effects.py --drive-root /content/drive/MyDrive/Text2SQL_Colab
"""

import argparse
import itertools
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Set

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.colab.run_screen import (CELLS, M35_FACTORS, evaluation_dir, evaluation_finished, readable_json,  # noqa: E402
                                      results_dir, screen_config, train_run_id)
from scripts.colab.run_stage import DEFAULT_DRIVE_ROOT  # noqa: E402

QUESTIONS = 662
CONTROLS = {42: 369, 43: 364, 44: 383}  # Correct answers of the control on the same questions, by seed.
WITH_SEED = ("cosine", "chat")
SE_NOTE = (
    "SE of a main effect = SD / 2, SE of a pair effect = SD; SD = standard deviation of the controls with seeds 42, 43 and "
    "44 (only 2 degrees of freedom). Assumes independent runs with the same variance as the controls. Main effects are read "
    "without interactions of four factors, pair effects without interactions of three: this design cannot separate them.")
SEED_NOTE = (
    "Each factor is in 4 runs with and 4 runs without in each of the seeds 43 and 44, so a shift between the seeds cancels in "
    "every main effect and in every pair effect with a number. cosine x chat is the same contrast as the seed: not estimable.")
SELECTION_NOTE = (
    "selected = main effect above 0, by sign only; this is no test, and SE and pair effects are reported, not used (M35).")


def factors_of(name: str) -> Set[str]:
    return set(name.split("-")[1:])


def effects(correct: Dict[str, int]) -> Dict[str, object]:
    """correct = {run name: correct answers} of exactly the 16 runs."""
    if set(correct) != set(CELLS):
        raise SystemExit(f"Refusing: missing {sorted(set(CELLS) - set(correct))}, extra {sorted(set(correct) - set(CELLS))}.")

    def mean(present: Set[str], absent: Set[str]) -> float:
        return statistics.mean(n for name, n in correct.items() if present <= factors_of(name) and not absent & factors_of(name))
    sd = statistics.stdev(CONTROLS.values())
    main = {a: mean({a}, set()) - mean(set(), {a}) for a in M35_FACTORS}
    pairs = {(a, b): (mean({a, b}, set()) - mean({a}, {b})) - (mean({b}, {a}) - mean(set(), {a, b}))
             for a, b in itertools.combinations(M35_FACTORS, 2) if (a, b) != WITH_SEED}
    return dict(
        unit=f"correct answers of {QUESTIONS}", sd_of_controls=sd,
        # Each pair effect has the SD of one run if no two factors interact; a check of sd_of_controls, not used above.
        sd_from_the_pair_effects=math.sqrt(statistics.mean(value ** 2 for value in pairs.values())),
        main_effects={a: dict(effect=value, se=sd / 2) for a, value in main.items()},
        pair_effects={" x ".join(WITH_SEED): "not estimable: confounded with the seed",
                      **{f"{a} x {b}": dict(effect=value, se=sd) for (a, b), value in pairs.items()}},
        selected=[a for a in M35_FACTORS if main[a] > 0],
        se_note=SE_NOTE, seed_note=SEED_NOTE, selection_note=SELECTION_NOTE)


def read_run(name: str, root: Path) -> Dict[str, object]:
    """Correct answers, question ids and code of one finished run."""
    seed = CELLS[name]
    config = screen_config(name, seed)
    results = results_dir(name, config, root)
    if not evaluation_finished(results):
        raise SystemExit(f"Refusing: {name} is not finished in {results}.")
    screen = readable_json(root / "runs" / train_run_id(name, seed) / "screen.json") or {}
    meta, metrics = readable_json(results / "meta.json") or {}, readable_json(results / "metrics.json") or {}
    rows: List[Dict[str, object]] = [
        json.loads(line) for line in (results / "predictions.jsonl").read_text(encoding="utf-8").split("\n") if line]
    ids = {row["question_id"] for row in rows}
    wrong = [key for key in ("split", "seed", "prompt_format", "schema_mode", "max_prompt_length", "max_new_tokens", "torch")
             if meta.get(key) != config[key]]
    if (screen.get("screen"), screen.get("config")) != (name, config):
        wrong.append("screen.json")
    if not screen.get("commit") or meta.get("commit") != screen["commit"]:
        wrong.append("commit")
    if not str(meta.get("checkpoint")).endswith(f"/{train_run_id(name, seed)}/train/sft_jepa_3b/checkpoint-{config['max_steps']}"):
        wrong.append("checkpoint")
    if wrong:
        raise SystemExit(f"Refusing: {name} was made with another {', '.join(wrong)}.")
    if not len(rows) == len(ids) == metrics["n"] == QUESTIONS:
        raise SystemExit(f"Refusing: {name} holds {len(rows)} answers and {len(ids)} question ids, expected {QUESTIONS}.")
    if any(not isinstance(row.get("ex"), bool) for row in rows):
        raise SystemExit(f"Refusing: an answer of {name} has no ex.")
    correct = sum(row["ex"] for row in rows)
    if not math.isclose(metrics.get("ex") or 0, 100 * correct / QUESTIONS):
        raise SystemExit(f"Refusing: metrics.json of {name} does not hold the {correct} correct answers of predictions.jsonl.")
    return dict(correct=correct, ids=ids, code=(screen["commit"], screen.get("code_hash")))


def read_runs(root: Path) -> Dict[str, object]:
    expected = {folder for name, seed in CELLS.items() for folder in (train_run_id(name, seed), evaluation_dir(root, name, seed).name)}
    found = {path.name for stage in ("m3", "m5-eval") for path in (root / "runs").glob(f"{stage}-m35-*")
             if not path.name.startswith("m3-m35-mem-")}
    if found != expected:
        raise SystemExit(f"Refusing: folders missing {sorted(expected - found)}, extra {sorted(found - expected)} in {root / 'runs'}.")
    runs = {name: read_run(name, root) for name in CELLS}
    if len({run["code"] for run in runs.values()}) != 1:
        raise SystemExit("Refusing: the runs come from different commits: "
                         + ", ".join(f"{name} {run['code'][0]}" for name, run in runs.items()))
    if len({frozenset(run["ids"]) for run in runs.values()}) != 1:
        raise SystemExit("Refusing: the runs answer different questions.")
    correct = {name: run["correct"] for name, run in runs.items()}
    return dict(commit=next(iter(runs.values()))["code"][0], runs={f"{name}-seed{CELLS[name]}": n for name, n in correct.items()},
                **effects(correct))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT, help="folder that holds runs/")
    print(json.dumps(read_runs(Path(parser.parse_args().drive_root)), indent=2))


if __name__ == "__main__":
    main()
