"""Arctic execution rewards and Dr. GRPO objectives, W1/U17/U18.

Gold SQL is evaluator-only input. Responses must contain a nonempty answer tag.
Formatting and AST scores never contribute to the optimized scalar reward.
"""
from functools import lru_cache
import math
from pathlib import Path
import re


class GoldExecutionError(RuntimeError):
    """Invalid gold execution: exclude and count the question, never score it."""


class GoldErrorRateExceeded(RuntimeError):
    """More than 1% gold failures after at least 100 distinct attempted questions."""


def _run_sql(sql, db_path, timeout):
    # Local import avoids a circular import with the trainer's public API.
    from src.training.train_grpo_generator import execute_sqlite_query
    return execute_sqlite_query(sql, str(db_path), timeout=timeout)


GOLD_CACHE_MAXSIZE = 128


@lru_cache(maxsize=GOLD_CACHE_MAXSIZE)
def _cached_gold(gold_sql, db_path, file_signature, timeout):
    ok, rows, error = _run_sql(gold_sql, db_path, timeout)
    if not ok:
        # Cache the diagnostic too, so a failed question is not executed per candidate.
        return False, str(error)
    return True, tuple(tuple(row) for row in rows)


def clear_gold_cache():
    _cached_gold.cache_clear()


def load_gold_rows(gold_sql, db_path, timeout=30.0):
    """Execute a gold query once per cache key; errors raise GoldExecutionError.

    Cache identity includes DB path, size, mtime_ns, SQL and deadline. Cached rows
    are immutable. This process keeps at most GOLD_CACHE_MAXSIZE LRU entries.
    Evicted queries run again when needed. A new runtime starts an empty cache.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Gold timeout must be positive and finite")
    path = Path(db_path).resolve()
    try:
        stat = path.stat()
    except OSError as exc:
        raise GoldExecutionError(f"Gold database unavailable: {path}") from exc
    ok, result = _cached_gold(gold_sql, str(path), (stat.st_size, stat.st_mtime_ns), float(timeout))
    if not ok:
        raise GoldExecutionError(f"Gold execution failed: {result}")
    return result


def compute_arctic_reward(response_text, gold_rows, db_path, timeout=5.0) -> float:
    """Return 1.0 / 0.1 / 0.0, comparing raw row sets through the shared metric."""
    from src.evaluation.metrics import compare_sql_results
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Candidate timeout must be positive and finite")
    if gold_rows is None:
        raise GoldExecutionError("Gold rows are unavailable")
    match = re.search(r"<answer>(.*?)</answer>", response_text or "", re.DOTALL)
    if match is None or not match.group(1).strip():
        return 0.0
    ok, rows, _ = _run_sql(match.group(1).strip(), db_path, timeout)
    if not ok:
        return 0.0
    return 1.0 if compare_sql_results(rows, gold_rows) else 0.1


def dr_grpo_advantages(rewards) -> list:
    values = list(rewards)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Rewards must be finite")
    if not values:
        return []
    if all(value == values[0] for value in values):
        return [0.0] * len(values)
    mean = math.fsum(values) / len(values)
    return [value - mean for value in values]


def dr_grpo_token_objective(new_logprobs, old_logprobs, reference_logprobs, advantage,
                            norm_constant, clip_eps=0.2, beta_kl=0.001):
    """Clipped token sum / fixed Lmax, including EOS, for policy and reference KL.

    Inputs are one unpadded completion. The caller averages over sampled responses
    and accumulation windows. No division by actual completion length or reward std.
    """
    import torch
    if not math.isfinite(norm_constant) or norm_constant <= 0:
        raise ValueError("norm_constant must be positive and finite")
    if (new_logprobs.ndim != 1 or new_logprobs.numel() == 0
            or new_logprobs.shape != old_logprobs.shape
            or new_logprobs.shape != reference_logprobs.shape):
        raise ValueError("Pass matching nonempty 1D completion-token vectors")
    if not 0 < clip_eps < 1 or not math.isfinite(beta_kl) or beta_kl < 0:
        raise ValueError("Invalid clipping or KL coefficient")
    ratio = (new_logprobs - old_logprobs.detach()).exp()
    surrogate = torch.minimum(ratio * advantage,
                              ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage)
    delta = reference_logprobs.detach() - new_logprobs
    kl = delta.exp() - delta - 1
    return (-surrogate + beta_kl * kl).sum() / norm_constant


class GoldExecutionMonitor:
    """Track distinct question identities and enforce the U17 error threshold."""

    def __init__(self):
        self._attempted = set()
        self._failed = set()

    @property
    def attempted(self):
        return len(self._attempted)

    @property
    def failed(self):
        return len(self._failed)

    @property
    def fraction(self):
        return self.failed / self.attempted if self.attempted else 0.0

    def observe(self, question_id, *, failed):
        key = str(question_id)
        self._attempted.add(key)
        if failed:
            self._failed.add(key)

    def check(self):
        if self.attempted >= 100 and self.fraction > 0.01:
            raise GoldErrorRateExceeded(
                f"Gold failures {self.failed}/{self.attempted} = {self.fraction:.2%} exceed 1%"
            )

    def state(self):
        return {"attempted": sorted(self._attempted), "failed": sorted(self._failed)}

    @classmethod
    def from_state(cls, state):
        monitor = cls()
        if state:
            monitor._attempted = set(state["attempted"])
            monitor._failed = set(state["failed"])
            if not monitor._failed <= monitor._attempted:
                raise ValueError("Invalid restored gold-error counts")
        return monitor


def _gold_db_signature(db_path):
    stat = Path(db_path).stat()
    return stat.st_size, stat.st_mtime_ns


def _pack_sql_value(value):
    import base64
    if isinstance(value, bytes):
        return {"blob": base64.b64encode(value).decode("ascii")}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": value.hex()}
    return value


def _unpack_sql_value(value):
    import base64
    if isinstance(value, dict):
        if set(value) == {"blob"}:
            return base64.b64decode(value["blob"], validate=True)
        if set(value) == {"float"}:
            return float.fromhex(value["float"])
        raise ValueError("Unknown cached SQLite value")
    return value


def build_s4_gold_cache(source, db_dir, destination):
    """Precompute the gold phase of S4.3; publish only a complete U17-approved cache."""
    import json
    import tempfile
    from src.training.runtime import resolve_db
    from src.training.s4_data import load_verified_s2
    from src.training.s4_pipeline import sha256

    destination = Path(destination)
    if destination.exists():
        existing = open_s4_gold_cache(source, destination)
        existing.validate_db_versions(db_dir)
        return existing.manifest

    rows, data_sha256 = load_verified_s2(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    monitor = GoldExecutionMonitor()
    with tempfile.TemporaryDirectory(prefix=".gold-cache-", dir=destination.parent) as tmp:
        staged = Path(tmp)
        rows_path = staged / "gold_rows.jsonl"
        excluded_path = staged / "excluded_ids.txt"
        errors_path = staged / "gold_errors.jsonl"
        failure = None
        with rows_path.open("w", encoding="utf-8") as gold, excluded_path.open("w", encoding="utf-8") as exclusions, \
                errors_path.open("w", encoding="utf-8") as errors:
            db_paths = {db: resolve_db(db_dir, db) for db in {row["db_id"] for row in rows}}
            for row in rows:
                question_id, db_id = row["question_id"], row["db_id"]
                db_path = db_paths[db_id]
                db_size, db_mtime_ns = _gold_db_signature(db_path)
                try:
                    sql = row.get("SQL") or row.get("sql") or row.get("answer")
                    result = load_gold_rows(sql, db_path, timeout=30.0)
                except GoldExecutionError as exc:
                    monitor.observe(question_id, failed=True)
                    event = dict(event="skip_gold_error", question_id=question_id, db_id=db_id,
                                 data_path=str(source), error=str(exc), gold_timeout_s=30)
                    print(json.dumps(event, ensure_ascii=False), flush=True)
                    errors.write(json.dumps(event, ensure_ascii=False) + "\n")
                    exclusions.write(question_id + "\n")
                else:
                    if _gold_db_signature(db_path) != (db_size, db_mtime_ns):
                        raise ValueError(f"Database changed during gold execution: {db_path}")
                    monitor.observe(question_id, failed=False)
                    entry = dict(question_id=question_id, db_id=db_id, db_size=db_size,
                                 db_mtime_ns=db_mtime_ns,
                                 rows=[[_pack_sql_value(v) for v in result_row] for result_row in result])
                    gold.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
                try:
                    monitor.check()
                except GoldErrorRateExceeded as exc:
                    failure = exc
                    break
                if monitor.attempted % 100 == 0:
                    print(f"Gold S4.3 {monitor.attempted}/{len(rows)} | failures={monitor.failed}", flush=True)
        if sha256(source) != data_sha256:
            raise ValueError("S2 source changed while computing gold")
        manifest = dict(schema=1, status="rejected" if failure else "complete",
                        source_path=str(source), source_sha256=data_sha256, gold_timeout_s=30,
                        attempted=monitor.attempted, excluded=monitor.failed,
                        gold_error_fraction=monitor.fraction,
                        gold_rows_sha256=sha256(rows_path),
                        excluded_ids_sha256=sha256(excluded_path),
                        gold_errors_sha256=sha256(errors_path))
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if failure:
            import uuid
            rejected = destination.with_name(destination.name + "-rejected-" + uuid.uuid4().hex[:8])
            # The rejected run retains diagnostics and exclusion IDs only.
            rows_path.unlink()
            staged.rename(rejected)
            raise GoldErrorRateExceeded(f"{failure}; báo Leader, diagnostics: {rejected}") from failure
        prepared = open_s4_gold_cache(source, staged)
        prepared.validate_db_versions(db_dir)
        staged.rename(destination)
        return manifest


class _S4GoldCache:
    """Keep cached answer rows inside the reward implementation."""

    def __init__(self, manifest, fingerprint, approved, entries, excluded):
        self.manifest = manifest
        self.fingerprint = fingerprint
        self._approved = approved
        self._entries = entries
        self.excluded = frozenset(excluded)

    def validate_db_versions(self, db_dir):
        from src.training.runtime import resolve_db
        signatures = {entry["db_id"]: (entry["db_size"], entry["db_mtime_ns"])
                      for entry in self._entries.values()}
        for db_id, signature in signatures.items():
            if _gold_db_signature(resolve_db(db_dir, db_id)) != signature:
                raise ValueError(f"S4 gold cache DB size/mtime mismatch: {db_id}")

    def select_training_rows(self, rows):
        selected = []
        seen = set()
        for row in rows:
            question_id = row.get("question_id")
            if question_id in seen or self._approved.get(question_id) != row:
                raise ValueError(f"GRPO input must contain unchanged, unique rows from approved S2: {question_id!r}")
            seen.add(question_id)
            if question_id not in self.excluded:
                selected.append(row)
        if not selected:
            raise ValueError("No usable GRPO rows after gold exclusions")
        return selected

    def score(self, response, question_id, db_path):
        entry = self._entries.get(question_id)
        if entry is None:
            raise GoldExecutionError(f"No usable S2 gold for {question_id}")
        if _gold_db_signature(db_path) != (entry["db_size"], entry["db_mtime_ns"]):
            raise GoldExecutionError(f"Cached gold DB size/mtime mismatch: {question_id}")
        return compute_arctic_reward(response, entry["rows"], db_path, timeout=5.0)


def open_s4_gold_cache(source, cache_dir):
    """Read two hash-bound, disjoint partitions of the approved S2 question IDs."""
    import json
    from src.training.s4_data import load_verified_s2, read_jsonl
    from src.training.s4_pipeline import sha256

    records, digest = load_verified_s2(source)
    approved = {row["question_id"]: row for row in records}
    folder = Path(cache_dir)
    manifest_path = folder / "manifest.json"
    manifest_sha = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schema"), manifest.get("status"), manifest.get("source_sha256"),
            manifest.get("gold_timeout_s"), manifest.get("attempted")) != (1, "complete", digest, 30, len(approved)):
        raise ValueError(f"Incomplete or mismatched S4 gold cache: {folder}")
    rows_path, excluded_path, errors_path = (folder / name for name in
        ("gold_rows.jsonl", "excluded_ids.txt", "gold_errors.jsonl"))
    for path in (rows_path, excluded_path, errors_path):
        if sha256(path) != manifest.get(path.stem + "_sha256"):
            raise ValueError(f"S4 gold cache digest mismatch: {path}")
    excluded = excluded_path.read_text(encoding="utf-8").splitlines()
    if (len(set(excluded)) != len(excluded) or len(excluded) != manifest.get("excluded")
            or (len(approved) >= 100 and len(excluded) / len(approved) > 0.01)):
        raise ValueError("Invalid or over-threshold gold exclusions")
    if [row["question_id"] for row in read_jsonl(errors_path)] != excluded:
        raise ValueError("Gold error log and exclusions differ")
    entries = {}
    db_signatures = {}
    for entry in read_jsonl(rows_path):
        question_id = entry.get("question_id")
        if question_id not in approved or question_id in entries or entry["db_id"] != approved[question_id]["db_id"]:
            raise ValueError(f"Invalid or non-S2 question_id in gold cache: {question_id!r}")
        signature = (entry["db_size"], entry["db_mtime_ns"])
        if db_signatures.setdefault(entry["db_id"], signature) != signature:
            raise ValueError(f"Inconsistent database signature in cache: {entry['db_id']}")
        entry["rows"] = tuple(tuple(_unpack_sql_value(v) for v in row) for row in entry["rows"])
        entries[question_id] = entry
    if entries.keys() & set(excluded) or entries.keys() | set(excluded) != approved.keys():
        raise ValueError("Gold cache and exclusions must partition the approved S2 IDs")
    if (sha256(manifest_path) != manifest_sha or any(
            sha256(path) != manifest[path.stem + "_sha256"] for path in (rows_path, excluded_path, errors_path))):
        raise ValueError("Gold cache files changed during read")
    return _S4GoldCache(manifest, manifest_sha, approved, entries, excluded)
