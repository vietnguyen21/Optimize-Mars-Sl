"""Run the gold phase and reuse its rows when scoring S4.3 rollouts."""
import argparse
import json
from pathlib import Path
import random
import time

from src.training.grpo_reward import build_s4_gold_cache, open_s4_gold_cache
from src.training.runtime import resolve_db
from src.training.s4_data import load_verified_s2
from src.training.s4_pipeline import ensure_dbs, save_once, save_json_once, sha256


def checkpoint_weights(checkpoint):
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        file = Path(checkpoint) / name
        if file.is_file() and file.stat().st_size:
            return file
    raise FileNotFoundError(f"Missing LoRA weights in {checkpoint}")


def prepare(project, source, db_dir, cache_dir):
    rows, _ = load_verified_s2(source)
    ensure_dbs(project, {row["db_id"] for row in rows}, flat=db_dir)
    build_s4_gold_cache(source, db_dir, cache_dir)
    cache = open_s4_gold_cache(source, cache_dir)
    cache.validate_db_versions(db_dir)
    return rows, cache


def sample_signal(rows, cache, db_dir, checkpoint, output, limit):
    import torch
    from transformers import GenerationConfig
    from src.training.runtime import build_prompt, check_prompt_format, load_causal_model
    from src.training.train_grpo_generator import _schema_for_record, answer_stopping_criteria

    if not torch.cuda.is_available():
        raise RuntimeError("S4.3 sampling requires a GPU runtime")
    checkpoint, output = Path(checkpoint), Path(output)
    check_prompt_format(checkpoint, "v2")
    if not (checkpoint / "COMPLETE").is_file() or not (checkpoint / "adapter_config.json").is_file():
        raise ValueError(f"Incomplete SFT checkpoint: {checkpoint}")
    if not 1 <= limit <= len(rows):
        raise ValueError("Pass@4 limit must be within the approved S2 source")
    checkpoint_sha = sha256(checkpoint_weights(checkpoint))
    metadata = dict(checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha, prompt_format="v2",
        schema_mode="full", seed=42, n_requested=limit, s2_sha256=cache.manifest["source_sha256"],
        gold_cache_sha256=cache.fingerprint)
    summary_path = output.with_suffix(".summary.json")
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in metadata.items()) or sha256(output) != saved["signal_sha256"]:
            raise ValueError(f"Existing signal file does not match this run: {output}")
        return saved
    if output.exists():
        raise FileExistsError(f"Incomplete previous signal publication: {output}")

    order = list(range(len(rows)))
    random.Random(42).shuffle(order)
    adapter = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
    model, tokenizer = load_causal_model(adapter["base_model_name_or_path"], adapter_path=str(checkpoint),
                                         training=False, device="cuda:0")
    model.eval()
    config = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
        repetition_penalty=1.0, use_cache=True, max_new_tokens=256,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    decisions, skipped = [], []
    generation_times = []
    with torch.inference_mode():
        for index in order[:limit]:
            row = rows[index]
            question_id = row["question_id"]
            if question_id in cache.excluded:
                skipped.append(dict(question_id=question_id, reason="gold_error"))
                continue
            db_path = resolve_db(db_dir, row["db_id"])
            prompt = build_prompt(row["question"], _schema_for_record(row, db_path),
                                  row.get("evidence", ""), prompt_format="v2")
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to("cuda:0")
            start = ids.shape[1]
            if start > 2048 - 256:
                skipped.append(dict(question_id=question_id, reason="prompt_overlength"))
                continue
            rewards = []
            original_line = int(question_id.rsplit(":", 1)[1])
            for i in range(4):
                torch.manual_seed(42 + 1000 * original_line + i)
                torch.cuda.synchronize()
                started = time.perf_counter()
                tracker = answer_stopping_criteria(tokenizer, start)
                tokens = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                        generation_config=config, stopping_criteria=tracker)
                torch.cuda.synchronize()
                generation_times.append(time.perf_counter() - started)
                end = tracker[0].end_positions[0] or tokens.shape[1]
                response = tokenizer.decode(tokens[0, start:end], skip_special_tokens=True)
                rewards.append(cache.score(response, question_id, db_path))
            correct = rewards.count(1.0)
            decisions.append(dict(question_id=question_id, n_samples=4, n_correct=correct,
                                  pass_at_4=correct / 4, keep=0 < correct < 4))
            if (len(decisions) + len(skipped)) % 20 == 0:
                print(f"Pass@4 {len(decisions) + len(skipped)}/{limit}", flush=True)
    if not decisions:
        raise ValueError("Pass@4 did not score any approved question")
    if sha256(checkpoint_weights(checkpoint)) != checkpoint_sha:
        raise ValueError("Checkpoint weights changed during Pass@4")
    signal = "".join(json.dumps(row) + "\n" for row in decisions).encode("utf-8")
    save_once(output, signal)
    n_kept = sum(row["keep"] for row in decisions)
    report = dict(metadata, n_scored=len(decisions), n_kept=n_kept, keep_rate=n_kept / len(decisions),
                  skipped=skipped, signal_sha256=sha256(output),
                  mean_s_per_generation_first_20=sum(generation_times[:80]) / len(generation_times[:80]))
    save_json_once(summary_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gold", "signal", "verify"))
    parser.add_argument("--project", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--db-dir", default="/content/bird_db")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--signal")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.mode == "verify":
        cache = open_s4_gold_cache(args.source, args.cache_dir)
        cache.validate_db_versions(args.db_dir)
        print(json.dumps(dict(cache.manifest, gold_cache_sha256=cache.fingerprint)))
        return
    rows, cache = prepare(args.project, args.source, args.db_dir, args.cache_dir)
    if args.mode == "signal":
        if not args.checkpoint or not args.signal or args.limit is None:
            parser.error("signal requires --checkpoint, --signal and --limit")
        report = sample_signal(rows, cache, args.db_dir, args.checkpoint, args.signal, args.limit)
    else:
        report = dict(cache.manifest, gold_cache_sha256=cache.fingerprint)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
