"""End-to-end cost per question (T84): live grounding + generator + vote, batch 1, on cal-A 300.

  python scripts/run_e2e_profile.py --checkpoint <adapter folder> --retriever-checkpoint <folder> \\
      --data-dir <Drive>/data --sprime-file <s_prime_cal_a.jsonl> --out-dir <Drive>/runs/<run_id>
  CPU mode (no model, no weights; check numbers only, written under <out-dir>/cpu_mode/):
  python scripts/run_e2e_profile.py --cpu-mode --data-dir ... --sprime-file ... --out-dir ... --db-dir data/mini

Measured questions = cal300[::6] (50), warm-up = cal300[1:4] (U23). Every stage runs once per question;
V0, V1 and V0-F are composed from that single pass. Gold SQL is never used and no EX is computed.
Writes <out-dir>/cal_a300/e2e/{rows.jsonl,profile_e2e.json} once, and <out-dir>/launch-e2e-<stamp>.json.
"""
import argparse
import importlib.metadata
import itertools
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.colab.run_stage import LOCAL_DB_DIR, code_provenance, ensure_databases  # noqa: E402
from scripts.export_s_prime import get_or_create_db_cache, load_embedding_model  # noqa: E402
from scripts.generate_candidates import (CPU_MODE_SQL, K, PROMPT_FORMAT, SAMPLING, SEED, TIMEOUT_S,  # noqa: E402
                                         CpuModeGenerator, sample_seed)
from src.common.schemas import CompactSubSchema, GenerationInput  # noqa: E402
from src.evaluation.candidate_generator import (CandidateGenerator, PromptTooLongError,  # noqa: E402
                                                answer_stop_length)
from src.evaluation.generator_only import (_torch_cuda, load_sprime, make_hf_generate_fn,  # noqa: E402
                                           percentile_ceil, read_jsonl_lf, sha256_file, sprime_schema,
                                           verified_cal_a_300)
from src.evaluation.metrics import execute_query_safely  # noqa: E402
from src.grounding.steiner_tree import NodeWeightedSteinerTree  # noqa: E402
from src.validation import majority_vote  # noqa: E402

TOP_K = 25
MAX_PROMPT_LENGTH = 2048
# V0-F trigger count on all of cal-A 300, source run m7-v0f-seed42.
V0F_TRIGGERED, V0F_N = 27, 300
GROUNDING = ("encode_s", "select_s", "steiner_s", "schema_s")
VOTE_PATH = ("sample_s", "vote_exec_s", "vote_s")
STAGES = GROUNDING + ("greedy_s", "greedy_exec_s") + VOTE_PATH
LIBRARIES = ("torch", "transformers", "peft", "bitsandbytes", "sentence_transformers")
COMPOSITION = {
    "method": "each stage is measured once per question in one pass; configurations are sums of those stages",
    "grounding": "encode + select + steiner + schema",
    "V0": "grounding + greedy",
    "V1": "grounding + sample + vote_exec + vote",
    "V0F": "V0 + greedy_exec, plus sample + vote_exec + vote only when the greedy SQL did not execute",
    "tokens_calls": "generator only; an overlength prompt is 0 calls and its tokens count once per configuration",
    "cache": "vote_exec runs after greedy_exec on the same database, so its file cache is warm",
}


class TimedCall:
    """Callable that adds the wall time of every call to .seconds."""

    def __init__(self, fn, now):
        self.fn, self.now, self.seconds = fn, now, 0.0

    def __call__(self, *args, **kwargs):
        start = self.now()
        try:
            return self.fn(*args, **kwargs)
        finally:
            self.seconds += self.now() - start


def output_paths(out_dir):
    folder = Path(out_dir) / "cal_a300" / "e2e"
    return folder / "rows.jsonl", folder / "profile_e2e.json"


def prepare(data_path, sprime_file, out_dir) -> dict:
    """Every check that needs no model: existing outputs, cal-A 300 reference, S' coverage."""
    for path in output_paths(out_dir):
        if path.exists():
            raise FileExistsError(f"{path} exists; profiles are never overwritten, use a new out dir")
    cal300, _ = verified_cal_a_300(data_path)
    warmup, measured = cal300[1:4], cal300[::6]
    rows, sprime = read_jsonl_lf(data_path), load_sprime(sprime_file)
    stem = Path(data_path).stem
    missing = [f"{stem}:{i}" for i in measured if f"{stem}:{i}" not in sprime]
    if missing:
        raise ValueError(f"No S' entry for {missing}")
    # Explicit allowlist: gold SQL never leaves this function.
    questions = {i: {k: rows[i][k] for k in ("question", "db_id", "evidence") if k in rows[i]}
                 for i in warmup + measured}
    return {"stem": stem, "warmup": warmup, "measured": measured, "questions": questions,
            "frozen": {i: sprime[f"{stem}:{i}"] for i in measured}}


def capture_sampling(model, tokenizer):
    """Record the sequences of each sampled model.generate; returns usage() -> [(tokens_in, tokens_out)].

    CandidateGenerator does not return token counts. usage() decodes, so call it outside the timed region."""
    captured, original = [], model.generate

    def generate(*args, **kwargs):
        out = original(*args, **kwargs)
        if hasattr(out, "sequences"):  # the greedy path returns a plain tensor and counts its own tokens
            captured.append((int(kwargs["input_ids"].shape[1]), out.sequences))
        return out

    def usage():
        counts = [(n_in, answer_stop_length(tokenizer, seq[0, n_in:])[0]) for n_in, seq in captured]
        captured.clear()
        return counts

    model.generate = generate
    return usage


def timed_vote(candidates, db_path, now):
    """majority_vote_v1 split into (seconds executing SQL, remaining seconds)."""
    original = majority_vote.execute_readonly_sqlite
    execute = majority_vote.execute_readonly_sqlite = TimedCall(original, now)
    try:
        start = now()
        majority_vote.majority_vote_v1(candidates, db_path, TIMEOUT_S)
        total = now() - start
    finally:
        majority_vote.execute_readonly_sqlite = original
    return execute.seconds, total - execute.seconds


def measure(inputs, db_dir, embedding_model, greedy_fn, generator, sample_usage, seed_fn):
    """Returns (one row per measured question, index build seconds per database).

    greedy_fn(question, schema, evidence) as in generator_only; generator.generate as CandidateGenerator;
    sample_usage() -> [(tokens_in, tokens_out)] of the model calls since the last question."""
    cuda = _torch_cuda()

    def now():
        if cuda is not None:
            cuda.cuda.synchronize()
        return time.perf_counter()

    def reset_peak():
        if cuda is not None:
            cuda.cuda.reset_peak_memory_stats()

    def peak():
        return int(cuda.cuda.max_memory_allocated()) if cuda is not None else None

    encode = None
    if embedding_model is not None:
        encode = TimedCall(embedding_model.encode, now)
        embedding_model = SimpleNamespace(encode=encode)
    db_cache, index_s = {}, {}
    for question in inputs["questions"].values():
        db_id = question["db_id"]
        if db_id not in db_cache:
            start = now()
            get_or_create_db_cache(db_id, db_dir, embedding_model, TOP_K, db_cache)
            index_s[db_id] = now() - start

    def run_one(line):
        row = inputs["questions"][line]
        question, db_id, evidence = row["question"], row["db_id"], row.get("evidence") or ""
        db_path, graph, retriever = db_cache[db_id]
        times, peaks = {}, {}

        reset_peak()
        if encode is not None:
            encode.seconds = 0.0
        t0 = now()
        _, columns, _ = retriever.retrieve(question=question, evidence=evidence, top_k=TOP_K)
        t1 = now()
        sub_schema = NodeWeightedSteinerTree(graph).build_compact_subschema(db_id, columns, db_path)
        t2 = now()
        tables = list(sub_schema.selected_tables)
        schema = sprime_schema(db_path, tables)
        t3 = now()
        times["encode_s"] = encode.seconds if encode is not None else 0.0
        times.update(select_s=t1 - t0 - times["encode_s"], steiner_s=t2 - t1, schema_s=t3 - t2)
        peaks["grounding"] = peak()

        reset_peak()
        t0 = now()
        greedy = greedy_fn(question, schema, evidence)
        t1 = now()
        exec_ok, _ = execute_query_safely(greedy["sql"], db_path, TIMEOUT_S)
        times.update(greedy_s=t1 - t0, greedy_exec_s=now() - t1)
        peaks["greedy"] = peak()

        reset_peak()
        samples, too_long = [], False
        t0 = now()
        inp = GenerationInput(question=question, evidence=evidence,
                              sub_schema=CompactSubSchema(db_id=db_id, selected_tables=[], selected_columns={},
                                                          ddl_statements=schema),
                              temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"], top_k=SAMPLING["top_k"])
        try:
            for idx in range(K):
                seed_fn(sample_seed(line, idx))
                samples.append(str(generator.generate(inp, num_candidates=1)[0].sql or ""))
        except PromptTooLongError:
            too_long = True
        times["sample_s"] = now() - t0
        times["vote_exec_s"], times["vote_s"] = timed_vote(samples, db_path, now)
        peaks["sampling"] = peak()

        usage = sample_usage()
        # Same prompt and limit on both paths, and one model call per sample; else the counts are wrong.
        if too_long != bool(greedy["overlength"]) or len(usage) != (0 if too_long else K):
            raise RuntimeError(f"{inputs['stem']}:{line}: overlength greedy={greedy['overlength']} "
                               f"sampling={too_long}, {len(usage)} sampled calls captured")
        return {"question_id": f"{inputs['stem']}:{line}", "db_id": db_id, **times,
                "tokens_in_greedy": int(greedy["tokens_in"]), "tokens_out_greedy": int(greedy["tokens_out"]),
                "calls_greedy": 0 if too_long else 1,
                "tokens_in_sample": sum(n for n, _ in usage), "tokens_out_sample": sum(n for _, n in usage),
                "calls_sample": len(usage), "overlength": too_long,
                "greedy_exec_ok": bool(exec_ok), "triggered": not exec_ok, "peak_vram_bytes": peaks,
                "tables": tables, "greedy_sql": greedy["sql"], "sample_sql": samples}

    for line in inputs["warmup"]:
        run_one(line)
    return [run_one(line) for line in inputs["measured"]], index_s  # errors propagate: no question is dropped


def summarize(rows) -> dict:
    """Stage statistics, V0 / V1 / V0F composed per question, and the derived expected V0-F cost."""
    def stats(values):
        return {"median_s": statistics.median(values), "p90_s": percentile_ceil(values),
                "mean_s": statistics.fmean(values)}

    def total(row, stages):
        return sum(row[s] for s in stages)

    def greedy_tokens(r):
        return r["tokens_in_greedy"] + r["tokens_out_greedy"]

    def sample_tokens(r):
        return r["tokens_in_sample"] + r["tokens_out_sample"]

    def config(latency, tokens, calls, groups):
        peaks = [r["peak_vram_bytes"][g] for r in rows for g in groups(r)]
        latency = stats([latency(r) for r in rows])
        return {"n": len(rows), **{f"latency_{k}": v for k, v in latency.items()},
                "tokens_per_q": statistics.fmean(tokens(r) for r in rows),
                "calls_per_q": statistics.fmean(calls(r) for r in rows),
                "peak_vram_gb": None if None in peaks else max(peaks) / 2**30}

    v0_stages = GROUNDING + ("greedy_s",)
    configs = {
        "V0": config(lambda r: total(r, v0_stages), greedy_tokens, lambda r: r["calls_greedy"],
                     lambda r: ("grounding", "greedy")),
        "V1": config(lambda r: total(r, GROUNDING + VOTE_PATH),
                     lambda r: r["tokens_in_greedy"] if r["overlength"] else sample_tokens(r),
                     lambda r: r["calls_sample"], lambda r: ("grounding", "sampling")),
        "V0F": config(lambda r: total(r, v0_stages + ("greedy_exec_s",) + (VOTE_PATH if r["triggered"] else ())),
                      lambda r: greedy_tokens(r) + (sample_tokens(r) if r["triggered"] else 0),
                      lambda r: r["calls_greedy"] + (r["calls_sample"] if r["triggered"] else 0),
                      lambda r: ("grounding", "greedy") + (("sampling",) if r["triggered"] else ())),
    }
    configs["V0F"]["n_triggered"] = sum(r["triggered"] for r in rows)
    rate = V0F_TRIGGERED / V0F_N

    def expected(always, fallback):
        return statistics.fmean(map(always, rows)) + rate * statistics.fmean(map(fallback, rows))

    return {
        "stages": {**{s: stats([r[s] for r in rows]) for s in STAGES},
                   "grounding_s": stats([total(r, GROUNDING) for r in rows])},
        "configurations": configs,
        "V0F_expected": {
            "label": "derived", "trigger_rate": rate, "trigger_rate_source": f"{V0F_TRIGGERED}/{V0F_N}, m7-v0f-seed42",
            "method": f"mean(V0 + greedy_exec) + rate * mean(sample + vote_exec + vote), means over all {len(rows)} "
                      "measured questions; tokens and calls in the same form",
            "latency_mean_s": expected(lambda r: total(r, v0_stages + ("greedy_exec_s",)),
                                       lambda r: total(r, VOTE_PATH)),
            "tokens_per_q": expected(greedy_tokens, sample_tokens),
            "calls_per_q": expected(lambda r: r["calls_greedy"], lambda r: r["calls_sample"]),
        },
    }


def compare_tables(rows, frozen) -> dict:
    """Live S' table sets against the frozen S' file, in row order."""
    differ = [{"question_id": r["question_id"], "live": sorted(set(r["tables"])), "frozen": sorted(set(tables))}
              for r, tables in zip(rows, frozen, strict=True) if set(r["tables"]) != set(tables)]
    return {"n_compared": len(rows), "n_differ": len(differ), "differences": differ}


def weight_hashes(folder) -> dict:
    files = sorted(p for p in Path(folder).glob("*") if p.is_file() and p.suffix in (".safetensors", ".bin"))
    if not files:
        raise SystemExit(f"No *.safetensors or *.bin weight file in {folder}")
    return {p.name: sha256_file(p) for p in files}


def library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def write_new(path, text) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:  # 'x': never overwrite an earlier run
        f.write(text)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="generator adapter folder (required without --cpu-mode)")
    parser.add_argument("--retriever-checkpoint", help="embedding model folder (required without --cpu-mode)")
    parser.add_argument("--data-dir", required=True, help="folder holding retrieval_dev.jsonl")
    parser.add_argument("--sprime-file", required=True, help="frozen s_prime_cal_a.jsonl, compared with the live S'")
    parser.add_argument("--out-dir", required=True, help="runs/<run_id> assigned by the Leader (U27)")
    parser.add_argument("--db-dir", default=LOCAL_DB_DIR)
    parser.add_argument("--grounding-device", help="default cuda:0 if available, else cpu")
    parser.add_argument("--cpu-mode", action="store_true", help="fake generators, lexical retrieval; check numbers only")
    args = parser.parse_args(argv)
    if not args.cpu_mode and not (args.checkpoint and args.retriever_checkpoint):
        raise SystemExit("--checkpoint and --retriever-checkpoint are required without --cpu-mode")
    out_dir = Path(args.out_dir) / "cpu_mode" if args.cpu_mode else Path(args.out_dir)
    data_path = Path(args.data_dir) / "retrieval_dev.jsonl"
    inputs = prepare(data_path, args.sprime_file, out_dir)  # fail before loading a model

    grounding_device = device = "cpu"
    if not args.cpu_mode:
        from src.training.runtime import check_prompt_format, load_causal_model, seed_everything
        check_prompt_format(args.checkpoint, PROMPT_FORMAT)  # refuse an adapter trained on another prompt
        device = "cuda:0" if _torch_cuda() is not None else "cpu"
        grounding_device = args.grounding_device or device
    hashes = {"input_sha256": sha256_file(data_path), "sprime_sha256": sha256_file(args.sprime_file),
              "adapter_sha256": None if args.cpu_mode else weight_hashes(args.checkpoint),
              "retriever_sha256": None if args.cpu_mode else weight_hashes(args.retriever_checkpoint)}
    provenance = code_provenance()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    launch = {"stage": "e2e_profile", "argv": sys.argv[1:] if argv is None else list(argv), **provenance,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seed": SEED, "cpu_mode": args.cpu_mode,
              "grounding_device": grounding_device, "generator_device": device, **hashes,
              "versions": library_versions()}
    text = json.dumps(launch, indent=2, ensure_ascii=False)
    write_new(out_dir / f"launch-e2e-{stamp}.json", text + "\n")
    print(text, flush=True)

    memory = {"after_retriever": None, "after_generator": None}
    if args.cpu_mode:
        embedding_model, _ = load_embedding_model(None, allow_lexical=True)
        fixed_sql = itertools.cycle(CPU_MODE_SQL)
        greedy_fn = lambda *_: {"sql": next(fixed_sql), "tokens_in": 0, "tokens_out": 0, "overlength": False}  # noqa: E731
        generator, sample_usage, seed_fn = CpuModeGenerator(), lambda: [(0, 0)] * K, lambda seed: None
    else:
        if Path(args.db_dir).resolve() == Path(LOCAL_DB_DIR).resolve():  # rebuild from the BIRD zips on Drive
            ensure_databases(str(Path(args.data_dir).resolve().parent))
        seed_everything(SEED)
        seed_fn, cuda = seed_everything, _torch_cuda()
        os.environ["GROUNDING_DEVICE"] = grounding_device  # read by load_embedding_model
        embedding_model, _ = load_embedding_model(args.retriever_checkpoint)
        if cuda is not None:
            memory["after_retriever"] = cuda.cuda.memory_allocated() / 2**30
        model, tokenizer = load_causal_model(args.checkpoint, training=False, device=device)
        if cuda is not None:
            memory["after_generator"] = cuda.cuda.memory_allocated() / 2**30
        greedy_fn = make_hf_generate_fn(model, tokenizer, PROMPT_FORMAT, max_prompt_length=MAX_PROMPT_LENGTH)
        generator = CandidateGenerator(model, tokenizer, max_prompt_length=MAX_PROMPT_LENGTH,
                                       prompt_format=PROMPT_FORMAT)
        sample_usage = capture_sampling(model, tokenizer)

    rows, index_s = measure(inputs, args.db_dir, embedding_model, greedy_fn, generator, sample_usage, seed_fn)
    cuda = _torch_cuda()
    profile = {
        "cpu_mode": args.cpu_mode, "gpu": cuda.cuda.get_device_name(0) if cuda is not None else "cpu",
        "n": len(rows), "n_warmup": len(inputs["warmup"]), "batch": 1, "seed": SEED, "k": K, "sampling": SAMPLING,
        "prompt_format": PROMPT_FORMAT, "max_prompt_length": MAX_PROMPT_LENGTH, "top_k_columns": TOP_K,
        "grounding_device": grounding_device, "generator_device": device,
        "loading": "retriever, then generator; both stay loaded, so every peak includes both when on the GPU",
        "memory_allocated_gb": memory, "composition": COMPOSITION, **summarize(rows),
        "index_build_s": {"note": "one-time cost per database, not in the per-question latency; the first "
                                  "database includes the model's first encode", "per_db": index_s,
                          "total": sum(index_s.values())},
        "live_vs_frozen_sprime": compare_tables(rows, [inputs["frozen"][i] for i in inputs["measured"]]),
        **provenance, **hashes,
    }
    rows_path, profile_path = output_paths(out_dir)
    write_new(rows_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_new(profile_path, json.dumps(profile, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(profile, indent=2, ensure_ascii=False))
    if args.cpu_mode or provenance["dirty"]:
        print("NOTE: CPU mode or a dirty tree: check numbers only, not results.")
    return profile


if __name__ == "__main__":
    main()
