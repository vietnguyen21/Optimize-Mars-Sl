"""Run the gold phase and reuse its rows when scoring S4.3 rollouts."""
import argparse
import json
from pathlib import Path
import random
import time

from src.training.grpo_reward import build_s4_gold_cache, open_s4_gold_cache
from src.training.run_owner import check_owner
from src.training.runtime import resolve_db
from src.training.s4_data import S2_APPROVED_ROWS, load_verified_s2, read_jsonl, with_sft_schema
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


def sampling_order(n_rows):
    order = list(range(n_rows))
    random.Random(42).shuffle(order)
    return order


def check_range(start, end, n_rows=S2_APPROVED_ROWS):
    if not 0 <= start < end <= n_rows:
        raise ValueError(f"Range [{start}, {end}) is not inside the {n_rows} approved S2 rows")


def checked_checkpoint(checkpoint, prompt_format):
    """Path and weight digest of a finished SFT adapter trained on this prompt."""
    from src.training.runtime import check_prompt_format
    checkpoint = Path(checkpoint)
    check_prompt_format(checkpoint, prompt_format)
    if not (checkpoint / "COMPLETE").is_file() or not (checkpoint / "adapter_config.json").is_file():
        raise ValueError(f"Incomplete SFT checkpoint: {checkpoint}")
    return checkpoint, sha256(checkpoint_weights(checkpoint))


def sample_positions(rows, cache, db_dir, checkpoint, positions, prompt_format="v2", max_length=2048,
                     max_new_tokens=256, without_text=frozenset(), device="cuda:0"):
    """Yield one record per position of the seed-42 order: a skip reason, or n_correct and the seconds of 4 samples.

    The seed of a sample depends on its row only, so a range gives the records of the full run."""
    import torch
    from transformers import GenerationConfig
    from src.training.runtime import build_prompt, load_causal_model
    from src.training.train_grpo_generator import _schema_for_record, answer_stopping_criteria

    def clock():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    order = sampling_order(len(rows))
    adapter = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
    model, tokenizer = load_causal_model(adapter["base_model_name_or_path"], adapter_path=str(checkpoint),
                                         training=False, device=device)
    model.eval()
    config = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
        repetition_penalty=1.0, use_cache=True, max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    for position in positions:
        row = rows[order[position]]
        question_id = row["question_id"]
        record = dict(position=position, question_id=question_id)
        if question_id in cache.excluded:
            yield dict(record, reason="gold_error")
            continue
        if question_id in without_text:
            yield dict(record, reason="no_sft_row")
            continue
        db_path = resolve_db(db_dir, row["db_id"])
        prompt = build_prompt(row["question"], _schema_for_record(row, db_path),
                              row.get("evidence", ""), prompt_format=prompt_format)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(device)
        start = ids.shape[1]
        if start > max_length - max_new_tokens:
            yield dict(record, reason="prompt_overlength")
            continue
        rewards, seconds = [], []
        original_line = int(question_id.rsplit(":", 1)[1])
        for i in range(4):
            torch.manual_seed(42 + 1000 * original_line + i)
            started = clock()
            tracker = answer_stopping_criteria(tokenizer, start)
            with torch.inference_mode():
                tokens = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                        generation_config=config, stopping_criteria=tracker)
            seconds.append(clock() - started)
            end = tracker[0].end_positions[0] or tokens.shape[1]
            response = tokenizer.decode(tokens[0, start:end], skip_special_tokens=True)
            rewards.append(cache.score(response, question_id, db_path))
        yield dict(record, n_correct=rewards.count(1.0), seconds=seconds)


def publish(output, metadata, records):
    """Write the signal file, then its summary; records in the order of their positions."""
    scored = [record for record in records if "reason" not in record]
    if not scored:
        raise ValueError("Pass@4 did not score any approved question")
    decisions = [dict(question_id=record["question_id"], n_samples=4, n_correct=record["n_correct"],
                      pass_at_4=record["n_correct"] / 4, keep=0 < record["n_correct"] < 4) for record in scored]
    skipped = [dict(question_id=record["question_id"], reason=record["reason"])
               for record in records if "reason" in record]
    generation_times = [value for record in scored[:20] for value in record["seconds"]]
    save_once(output, "".join(json.dumps(row) + "\n" for row in decisions).encode("utf-8"))
    n_kept = sum(row["keep"] for row in decisions)
    report = dict(metadata, n_scored=len(decisions), n_kept=n_kept, keep_rate=n_kept / len(decisions),
                  skipped=skipped, signal_sha256=sha256(output),
                  mean_s_per_generation_first_20=sum(generation_times) / len(generation_times))
    save_json_once(output.with_suffix(".summary.json"), report)
    return report


def sample_signal(rows, cache, db_dir, checkpoint, output, limit):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("S4.3 sampling requires a GPU runtime")
    output = Path(output)
    checkpoint, checkpoint_sha = checked_checkpoint(checkpoint, "v2")
    check_range(0, limit, len(rows))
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

    records = []
    for record in sample_positions(rows, cache, db_dir, checkpoint, range(limit)):
        records.append(record)
        if "reason" not in record and len(records) % 20 == 0:
            print(f"Pass@4 {len(records)}/{limit}", flush=True)
    if sha256(checkpoint_weights(checkpoint)) != checkpoint_sha:
        raise ValueError("Checkpoint weights changed during Pass@4")
    return publish(output, metadata, records)


PART_FILE = "samples.jsonl"


def sample_part(rows, cache, db_dir, checkpoint, folder, start, end, commit, *, prompt_format="v2",
                sft_data=None, max_length=2048, max_new_tokens=256, device="cuda:0"):
    """Positions [start, end) of the seed-42 order, one line per position after a header with the settings.

    The same call goes on after a cut. samples.jsonl exists only when the range is complete.
    sft_data: training file of the checkpoint; its schema text replaces that of S2 (None: the text of S2)."""
    import torch
    from src.evaluation.generator_only import _load_partial

    check_range(start, end, len(rows))
    checkpoint, checkpoint_sha = checked_checkpoint(checkpoint, prompt_format)
    settings = dict(checkpoint_sha256=checkpoint_sha, prompt_format=prompt_format,
        sft_data_sha256=sha256(sft_data) if sft_data else None, max_length=max_length,
        max_new_tokens=max_new_tokens, seed=42, s2_sha256=cache.manifest["source_sha256"],
        gold_cache_sha256=cache.fingerprint, commit=commit, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None)
    header = dict(start=start, end=end, checkpoint=str(checkpoint), settings=settings)
    done, partial = Path(folder) / PART_FILE, Path(folder) / f"partial-{PART_FILE}"
    saved = list(read_jsonl(done)) if done.exists() else _load_partial(partial)
    if saved and saved[0] != header:
        raise ValueError(f"{folder} was started with another range, checkpoint, setting or runtime")
    if done.exists():
        return done
    without_text = frozenset()
    if sft_data:
        rows, without_text = with_sft_schema(rows, sft_data)
    check_owner()
    partial.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("ab") as sink:
        def write(record):
            check_owner()
            sink.write((json.dumps(record) + "\n").encode("utf-8"))
            sink.flush()
        if not saved:
            write(header)
        position = start + max(0, len(saved) - 1)
        if position < end:
            for record in sample_positions(rows, cache, db_dir, checkpoint, range(position, end), prompt_format,
                                           max_length, max_new_tokens, without_text, device):
                write(record)
                if (record["position"] + 1) % 20 == 0:
                    print(f"Pass@4 position {record['position']} of [{start}, {end})", flush=True)
    if sha256(checkpoint_weights(checkpoint)) != checkpoint_sha:
        raise ValueError("Checkpoint weights changed during Pass@4")
    check_owner()
    partial.replace(done)
    return done


def merge_parts(rows, cache, files, output, **expected_settings):
    """One signal file from the finished parts, in any order; refuses a gap, an overlap or other settings."""
    parts = sorted((list(read_jsonl(file)) for file in files), key=lambda part: part[0]["start"])
    if not parts:
        raise ValueError("No finished Pass@4 part")
    first, order, records = parts[0][0], sampling_order(len(rows)), []
    settings = first["settings"]
    wanted = dict(expected_settings, s2_sha256=cache.manifest["source_sha256"], gold_cache_sha256=cache.fingerprint)
    wrong = sorted(key for key, value in wanted.items() if settings[key] != value)
    if wrong:
        raise ValueError(f"Pass@4 parts were sampled with another {', '.join(wrong)}")
    for header, *lines in parts:
        name = f"[{header['start']}, {header['end']})"
        other = sorted(key for key in {*settings, *header["settings"]} if settings.get(key) != header["settings"].get(key))
        if other:
            raise ValueError(f"Pass@4 part {name} has another {', '.join(other)}")
        if header["start"] != len(records):
            raise ValueError(f"Pass@4 parts have {'a gap' if header['start'] > len(records) else 'an overlap'} "
                             f"at {name}: expected start {len(records)}")
        expected = [(position, rows[order[position]]["question_id"]) for position in range(header["start"], header["end"])]
        if [(line["position"], line["question_id"]) for line in lines] != expected:
            raise ValueError(f"Pass@4 part {name} does not hold every position once, in order")
        records += lines
    if len(records) != len(rows):
        raise ValueError(f"Pass@4 parts have a gap at the end: {len(records)} of {len(rows)} positions")
    metadata = dict(settings, checkpoint=first["checkpoint"], schema_mode="full", n_requested=len(rows),
                    parts=[[part[0]["start"], part[0]["end"]] for part in parts])
    return publish(Path(output), metadata, records)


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
    if args.mode == "signal":  # Before prepare, which writes databases and the gold cache.
        if not args.checkpoint or not args.signal or args.limit is None:
            parser.error("signal requires --checkpoint, --signal and --limit")
        check_range(0, args.limit)
    rows, cache = prepare(args.project, args.source, args.db_dir, args.cache_dir)
    if args.mode == "signal":
        report = sample_signal(rows, cache, args.db_dir, args.checkpoint, args.signal, args.limit)
    else:
        report = dict(cache.manifest, gold_cache_sha256=cache.fingerprint)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
