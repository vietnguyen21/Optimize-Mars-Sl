"""CLI for S6.4 (QUC §8): fit temperature & choose tau on cal-A, report validator_baselines on cal-B."""

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.training.runtime import load_records
from src.validation.calibration_tau import run_s6_calibration_and_tau


def _score_raw_logits(model_path: str, records: list, device: str = "cpu") -> list:
    import torch
    from src.training.train_decision_model import _decision_margins, decision_text, validate_decision_budget
    from src.validation.laya_scorer import LayaScorer

    scorer = LayaScorer(model_path=model_path, device=device, dry_run=False)
    logits_out = []
    with torch.inference_mode():
        for offset in range(0, len(records), 4):
            batch = records[offset:offset + 4]
            for r in batch:
                validate_decision_budget(scorer.tokenizer, r["question"], r["sql"], scorer.max_length)
            texts = [decision_text(r["question"], r.get("schema", ""), r["sql"]) for r in batch]
            inputs = scorer.tokenizer(
                texts, padding=True, truncation=True, max_length=scorer.max_length, return_tensors="pt"
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            margins = _decision_margins(scorer.model(**inputs).logits)
            logits_out.extend(margins.cpu().tolist())
    return logits_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal_a_data", required=True, help="Path to decision_cal_a.jsonl")
    parser.add_argument("--cal_a_candidates", required=True, help="Path to candidates_cal_a.jsonl (all K candidates for V1)")
    parser.add_argument("--cal_b_data", required=True, help="Path to decision_cal_b.jsonl")
    parser.add_argument("--cal_b_candidates", required=True, help="Path to candidates_cal_b.jsonl (all K candidates for V1)")
    parser.add_argument("--cal_b_greedy_predictions", required=True, help="Path to V0 greedy predictions.jsonl on cal-B")
    parser.add_argument("--output_dir", required=True, help="Directory to write calibration/tau/baseline files")
    parser.add_argument("--db_dir", required=True, help="Directory containing SQLite databases for V1 execution")
    parser.add_argument("--model_path", default=None, help="Trained System-1 final/ directory (if raw_logit not in JSONL)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n_cal_a", type=int, default=662)
    parser.add_argument("--n_cal_b", type=int, default=353)
    args = parser.parse_args()

    if not args.db_dir or not os.path.isdir(args.db_dir):
        raise ValueError(f"--db_dir must point to an existing SQLite database directory, got {args.db_dir!r}")

    cal_a = load_records(args.cal_a_data)
    cal_a_cands = load_records(args.cal_a_candidates)
    cal_b = load_records(args.cal_b_data)
    cal_b_cands = load_records(args.cal_b_candidates)
    cal_b_greedy = load_records(args.cal_b_greedy_predictions)

    if all("raw_logit" in r for r in cal_a):
        cal_a_logits = [r["raw_logit"] for r in cal_a]
    else:
        if not args.model_path:
            raise ValueError("Provide --model_path when raw_logit is not present in cal_a_data")
        cal_a_logits = _score_raw_logits(args.model_path, cal_a, device=args.device)

    if all("raw_logit" in r for r in cal_b):
        cal_b_logits = [r["raw_logit"] for r in cal_b]
    else:
        if not args.model_path:
            raise ValueError("Provide --model_path when raw_logit is not present in cal_b_data")
        cal_b_logits = _score_raw_logits(args.model_path, cal_b, device=args.device)

    summary = run_s6_calibration_and_tau(
        cal_a_records=cal_a,
        cal_a_logits=cal_a_logits,
        cal_a_candidates=cal_a_cands,
        cal_b_records=cal_b,
        cal_b_logits=cal_b_logits,
        cal_b_candidates=cal_b_cands,
        cal_b_greedy_predictions=cal_b_greedy,
        output_dir=args.output_dir,
        db_dir=args.db_dir,
        total_cal_a_questions=args.n_cal_a,
        total_cal_b_questions=args.n_cal_b,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
