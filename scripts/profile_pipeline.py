"""Profile per-question latency, VRAM and token cost of one pipeline (QUC §9/§11 profile.json).

Callers pick the questions: measured `cal300[::6]` (50), warm-up `cal300[1:4]` (U23).
"""
import math
import statistics
from time import perf_counter

try:
    import torch
except ImportError:  # CPU mode without torch
    torch = None


def _cuda_available():
    return torch is not None and torch.cuda.is_available()


def profile_pipeline(run_one, questions, baseline, commit, warmup, batch=1) -> dict:
    """run_one(q) -> {"tokens_in", "tokens_out", "n_calls"}; returns the profile.json fields of QUC §11."""
    if batch != 1:
        raise ValueError("Only batch 1 is defined for profiling (U9)")
    questions = list(questions)
    if not questions:
        raise ValueError("No measured questions")
    cuda = _cuda_available()
    for question in warmup:
        run_one(question)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies, tokens, calls = [], [], []
    for question in questions:
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        usage = run_one(question)  # errors propagate: a failed question is never dropped silently
        if cuda:
            torch.cuda.synchronize()
        latencies.append(perf_counter() - start)
        tokens.append(usage["tokens_in"] + usage["tokens_out"])
        calls.append(usage["n_calls"])

    ordered = sorted(latencies)
    n = len(ordered)
    return {
        "baseline": baseline,
        "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "n": n,
        "batch": batch,
        "latency_median_s": statistics.median(ordered),
        "latency_p90_s": ordered[math.ceil(0.9 * n) - 1],  # ceil(0.9n)-th value, 1-based (U9)
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
        "tokens_per_q": sum(tokens) / n,
        "calls_per_q": sum(calls) / n,
        "commit": commit,
    }
