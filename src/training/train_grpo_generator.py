"""Arctic execution reward and Dr. GRPO for Text-to-SQL (W1/U17/U18).
Only execution reward is optimized; format and AST scores are diagnostics.
Groups use centered rewards, without standard-deviation normalization.
Explicit dry-run fixtures remain smoke tests, never model results.
"""

import os
import re
import sys
import json
import math
from inspect import signature
import sqlite3
import argparse
import logging
from pathlib import Path
import random
from typing import Optional, List, Dict, Any, Tuple, Union

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.training.callbacks import DriveCheckpointCallback, get_resume_checkpoint
from src.training.grpo_reward import (GoldExecutionError, GoldExecutionMonitor,
    load_gold_rows, compute_arctic_reward, dr_grpo_advantages, dr_grpo_token_objective, open_s4_gold_cache)
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Check for PyTorch availability
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None


# ---------------------------------------------------------------------------
# 1. Reward Head 1: Formatting Reward (R_format)
# ---------------------------------------------------------------------------

def compute_format_reward(generation_text: str) -> float:
    """
    Evaluates formatting adherence.
    Requires:
      - Valid <think>...</think> pair; it may be empty (the v2 SFT target).
      - Valid <answer>...</answer> pair with non-whitespace content.
      - <think> appears before <answer>.

    Returns:
        1.0 if all conditions are met, otherwise 0.0.
    """
    if not generation_text:
        return 0.0

    think_match = re.search(r"<think>(.*?)</think>", generation_text, re.DOTALL)
    answer_match = re.search(r"<answer>(.*?)</answer>", generation_text, re.DOTALL)

    if not think_match or not answer_match:
        return 0.0

    answer_content = answer_match.group(1).strip()

    if not answer_content:
        return 0.0

    # Ensure <think> precedes <answer>
    if think_match.start() >= answer_match.start():
        return 0.0

    return 1.0


# ---------------------------------------------------------------------------
# 2. Reward Head 2: Execution Reward (R_exec)
# ---------------------------------------------------------------------------

def clean_sql_query(sql_text: str) -> str:
    """Strips markdown code fences, trailing semicolons, and excess whitespace."""
    s = sql_text.strip()
    s = re.sub(r"^```(?:sql)?", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"```$", "", s).strip()
    return s.rstrip(";")


def execute_sqlite_query(query, db_path, timeout=3.0):
    """Read-only execution with a SQLite VM deadline (not only a lock timeout)."""
    from src.evaluation.metrics import execute_query_safely
    ok, rows = execute_query_safely(clean_sql_query(query), db_path, timeout=timeout)
    return (True, rows, None) if ok else (False, None, str(rows))


def compute_exec_reward(candidate_sql: str, gold_sql: str, db_path: str,
                        timeout: float = 5.0) -> float:
    """Compatibility API for SQL-only callers; invalid gold raises and is excluded."""
    gold_rows = load_gold_rows(gold_sql, db_path, timeout=30.0)
    return compute_arctic_reward(f"<answer>{candidate_sql}</answer>", gold_rows,
                                 db_path, timeout=timeout)


# ---------------------------------------------------------------------------
# 4. Reward Head 4: Atomic AST Clause Matching Reward (R_atomic)
# ---------------------------------------------------------------------------

def extract_sql_clauses(sql: str) -> Dict[str, set]:
    """
    Deconstructs SQL into atomic clauses: SELECT, FROM, WHERE, GROUP BY, ORDER BY.
    """
    # SQLGlot supplies actual clause boundaries, including nested queries.
    # The lexical fallback remains only for dependency-free smoke tests.
    try:
        import sqlglot
        tree = sqlglot.parse_one(clean_sql_query(sql), read="sqlite")
        if tree is None:
            return {key: set() for key in ["SELECT", "FROM", "WHERE", "GROUP BY", "ORDER BY"]}
        result = {}
        nodes = {"SELECT": tree.args.get("expressions", []),
                 "FROM": [tree.args.get("from_") or tree.args.get("from")] + tree.args.get("joins", []),
                 "WHERE": [tree.args.get("where")], "GROUP BY": [tree.args.get("group")],
                 "ORDER BY": [tree.args.get("order")]}
        for key, values in nodes.items():
            result[key] = set()
            for node in values:
                if node is not None:
                    result[key].update(re.findall(r"\b[A-Z0-9_\.]+\b", node.sql(dialect="sqlite", normalize=True).upper()))
        return result
    except ImportError:
        pass
    except Exception:
        return {key: set() for key in ["SELECT", "FROM", "WHERE", "GROUP BY", "ORDER BY"]}
    cleaned = clean_sql_query(sql).upper()
    clauses = {
        "SELECT": set(),
        "FROM": set(),
        "WHERE": set(),
        "GROUP BY": set(),
        "ORDER BY": set()
    }

    # Regex patterns for clause boundaries
    pattern = r"(SELECT|FROM|WHERE|GROUP BY|ORDER BY|LIMIT|HAVING)\b"
    splits = re.split(pattern, cleaned)

    current_clause = None
    for part in splits:
        p = part.strip()
        if not p:
            continue
        if p in clauses:
            current_clause = p
        elif current_clause and current_clause in clauses:
            # Tokenize clause elements
            tokens = set(re.findall(r"\b[A-Z0-9_\.]+\b", p))
            clauses[current_clause].update(tokens)

    return clauses


def compute_atomic_reward(candidate_sql: str, gold_sql: str) -> float:
    """
    Evaluates atomic AST clause matching between candidate SQL and gold SQL.
    Computes overlap across SELECT, FROM, WHERE, GROUP BY, and ORDER BY clauses.

    Returns:
        Float in [0.0, 1.0].
    """
    if not candidate_sql or not gold_sql:
        return 0.0

    try:
        import sqlglot
        if sqlglot.parse_one(clean_sql_query(candidate_sql), read="sqlite") is None:
            return 0.0
    except ImportError:
        pass  # Explicit smoke mode can operate without the AST dependency.
    except Exception:
        return 0.0
    c_clauses = extract_sql_clauses(candidate_sql)
    g_clauses = extract_sql_clauses(gold_sql)

    clause_scores = []
    for clause_name in ["SELECT", "FROM", "WHERE", "GROUP BY", "ORDER BY"]:
        c_set = c_clauses.get(clause_name, set())
        g_set = g_clauses.get(clause_name, set())

        if not c_set and not g_set:
            # Neither query uses this clause -> agreement
            clause_scores.append(1.0)
        elif not c_set or not g_set:
            # One query uses it, the other does not -> penalty
            clause_scores.append(0.0)
        else:
            intersection = len(c_set & g_set)
            union = len(c_set | g_set)
            jaccard = intersection / max(union, 1)
            clause_scores.append(jaccard)

    avg_score = sum(clause_scores) / len(clause_scores)
    return round(min(max(avg_score, 0.0), 1.0), 4)


# ---------------------------------------------------------------------------
# 5. Composite Reward & Group Advantage Normalization
# ---------------------------------------------------------------------------

def compute_dense_rewards(generation_text: str, gold_sql: str, gold_think: str,
                           db_path: str, *, cache=None, question_id=None) -> Dict[str, float]:
    """Arctic scalar plus diagnostic heads; gold_think is unused API compatibility."""
    answer = re.search(r"<answer>(.*?)</answer>", generation_text or "", re.DOTALL)
    candidate_sql = answer.group(1).strip() if answer else ""
    if cache is None:
        gold_rows = load_gold_rows(gold_sql, db_path, timeout=30.0)
        execution = compute_arctic_reward(generation_text, gold_rows, db_path, timeout=5.0)
    else:
        execution = cache.score(generation_text, question_id, db_path)
    return {"r_format": compute_format_reward(generation_text),
            "r_exec": execution,
            "r_atomic": compute_atomic_reward(candidate_sql, gold_sql) if candidate_sql else 0.0,
            "total_reward": execution}


def normalize_group_advantages(rewards: List[float], eps: float = 1e-8,
                               epsilon: Optional[float] = None, **kwargs: Any) -> List[float]:
    """Legacy name for Dr. GRPO centering; epsilon is validated, not used to scale."""
    effective_eps = epsilon if epsilon is not None else eps
    if effective_eps <= 0:
        raise ValueError("epsilon must be positive")
    return dr_grpo_advantages(rewards)


def compute_grpo_loss(
    logprobs: List[float],
    ref_logprobs: List[float],
    advantages: List[float],
    clip_eps: float = 0.2,
    beta_kl: float = 0.001,
    old_logprobs: Optional[List[float]] = None
) -> float:
    """
    Scalar dry-run diagnostic: average over supplied sample-level values.

    These inputs are not token vectors; this is not the training objective.
    Real training uses grpo_token_objective with a fixed MAX_NEW_TOKENS divisor.
    """
    g = len(logprobs)
    if g == 0:
        return 0.0

    if not (len(ref_logprobs) == len(advantages) == g) or (old_logprobs is not None and len(old_logprobs) != g):
        raise ValueError("Policy, old-policy, reference, and advantage counts must match")
    losses = []
    old = old_logprobs if old_logprobs is not None else list(logprobs)
    for lp, ref_lp, old_lp, adv in zip(logprobs, ref_logprobs, old, advantages):
        # PPO ratio uses the sampled OLD policy, never the frozen reference.
        ratio = math.exp(lp - old_lp)
        surr1 = ratio * adv
        surr2 = max(min(ratio, 1.0 + clip_eps), 1.0 - clip_eps) * adv
        policy_loss = -min(surr1, surr2)

        # KL divergence approx: ref_lp - lp or exp(ref_lp - lp) - (ref_lp - lp) - 1
        kl_div = math.exp(ref_lp - lp) - (ref_lp - lp) - 1.0
        step_loss = policy_loss + beta_kl * max(kl_div, 0.0)
        losses.append(step_loss)

    return math.fsum(losses) / g


# ---------------------------------------------------------------------------
# 6. DenseGRPOTrainer Class & Dry Run Mode
# ---------------------------------------------------------------------------

class DenseGRPOTrainer:
    """
    Dense GRPO Trainer coordinating multi-candidate rollouts,
    Arctic reward computation, centered advantages, and policy update.
    """
    def __init__(
        self,
        model_name_or_path: str = "FINER-SQL-3B",
        group_size: int = 4,
        clip_eps: float = 0.2,
        beta_kl: float = 0.001,
        learning_rate: float = 1e-6
    ):
        self.model_name_or_path = model_name_or_path
        self.group_size = group_size
        self.clip_eps = clip_eps
        self.beta_kl = beta_kl
        self.learning_rate = learning_rate

    def evaluate_group(
        self,
        candidates: List[str],
        gold_sql: str,
        gold_think: str,
        db_path: str
    ) -> Dict[str, Any]:
        """
        Evaluates a group of G candidates with Arctic reward and diagnostic heads,
        normalizes group advantages, and computes policy loss.
        """
        evaluations = []
        raw_rewards = []

        for cand in candidates:
            res = compute_dense_rewards(cand, gold_sql, gold_think, db_path)
            evaluations.append(res)
            raw_rewards.append(res["total_reward"])

        advantages = normalize_group_advantages(raw_rewards)

        # Check if advantage collapse occurred
        variance = sum((r - (sum(raw_rewards) / len(raw_rewards))) ** 2 for r in raw_rewards)
        has_variance = variance > 1e-6

        return {
            "evaluations": evaluations,
            "raw_rewards": raw_rewards,
            "advantages": advantages,
            "advantage_collapse_prevented": has_variance
        }


def run_dry_run(
    mini_bird_path: str = "data/mini/mini_bird.jsonl",
    db_dir: str = "data/mini",
    group_size: int = 4
) -> Dict[str, Any]:
    """
    Executes dry run verification on mini dataset:
    1. Loads sample queries from data/mini/mini_bird.jsonl.
    2. Builds 4 candidate rollouts per query:
       - Cand 0: Gold SQL with perfect <think> and <answer> (HighScore).
       - Cand 1: Valid SQL with wrong WHERE condition (PartialScore).
       - Cand 2: SQL with syntax error (LowScore).
       - Cand 3: Corrupt formatting missing </answer> (ZeroFormat).
    3. Evaluates Arctic reward and diagnostic heads against actual SQLite databases.
    4. Normalizes group advantages and verifies Advantage Collapse is solved.
    5. Computes GRPO surrogate loss.
    """
    logger.info(f"[DryRun] Starting Dense GRPO verification using '{mini_bird_path}'...")
    if not os.path.exists(mini_bird_path):
        raise FileNotFoundError(f"Mini dataset not found: {mini_bird_path}")

    queries = []
    with open(mini_bird_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))

    logger.info(f"[DryRun] Loaded {len(queries)} queries for GRPO testing.")
    trainer = DenseGRPOTrainer(group_size=group_size)

    verified_queries = 0
    all_advantages = []

    for q_idx, item in enumerate(queries[:3]):
        db_id = item["db_id"]
        db_path = os.path.join(db_dir, f"{db_id}.sqlite")
        gold_sql = item["SQL"]
        gold_think = "Analyze schema and join matching foreign keys."

        # Construct group of 4 candidate rollouts with diverse qualities
        cands = [
            # Candidate 0: Perfect gold format and execution
            f"<think>1. Target query: {gold_think}. 2. Execute joins carefully.</think>\n<answer>\n{gold_sql}\n</answer>",
            # Candidate 1: Syntactically valid query on same DB but different result
            f"<think>1. Filter data differently.</think>\n<answer>\nSELECT * FROM ( {gold_sql} ) LIMIT 0;\n</answer>",
            # Candidate 2: Syntax error
            f"<think>1. Missing syntax.</think>\n<answer>\nSELECT FROM NON_EXISTENT_TABLE;\n</answer>",
            # Candidate 3: Corrupted formatting
            f"Here is SQL: {gold_sql}"
        ]

        group_res = trainer.evaluate_group(cands, gold_sql, gold_think, db_path)
        advantages = group_res["advantages"]
        all_advantages.append(advantages)

        # Confirm that advantages are not all zero (Advantage Collapse prevented)
        assert group_res["advantage_collapse_prevented"], f"Advantage collapse occurred in query {q_idx}!"
        assert max(advantages) > 0.0 and min(advantages) < 0.0, "Advantage normalization failed to produce positive and negative signals!"

        # Simulated logprobs
        logprobs = [-0.1, -0.8, -1.5, -2.0]
        ref_logprobs = [-0.2, -0.7, -1.4, -1.9]
        loss = compute_grpo_loss(logprobs, ref_logprobs, advantages)

        verified_queries += 1
        logger.info(
            f"[DryRun] Query {q_idx+1} ({db_id}): Rewards={group_res['raw_rewards']}, "
            f"Advantages={advantages}, GRPO Loss={loss:.4f}"
        )

    logger.info(f"[DryRun] ✅ Verified {verified_queries} queries. Advantage collapse successfully prevented across all groups.")
    return {
        "status": "PASSED",
        "verified_queries": verified_queries,
        "group_size": group_size,
        "advantage_collapse_prevented": True,
        "reward_heads": ["r_format", "r_exec", "r_atomic"]
    }


def _completion_logprobs(model, token_ids, prompt_length, temperature, attention_mask):
    targets = token_ids[:, prompt_length:]
    # Qwen/Llama can skip the LM head for the long prompt prefix, saving batch VRAM.
    logit_count = targets.shape[1] + 1
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    options = {"logits_to_keep": logit_count} if "logits_to_keep" in signature(base_model.forward).parameters else {}
    outputs = model(input_ids=token_ids, attention_mask=attention_mask, use_cache=False, **options)
    logits = outputs.logits[:, -logit_count:-1, :].float() / temperature
    return logits.gather(-1, targets[..., None]).squeeze(-1) - logits.logsumexp(-1)


def completion_token_logprobs(model, token_ids, prompt_length, temperature=1.0):
    """Return response-token log probabilities for unpadded input, with gradients."""
    return _completion_logprobs(model, token_ids, prompt_length, temperature,
                                torch.ones_like(token_ids)).squeeze(0)


def batched_completion_token_logprobs(model, token_ids, prompt_length, end_positions, temperature=1.0):
    """Score right-padded rollouts, then return only real tokens from every row."""
    if (len(end_positions) != token_ids.shape[0]
            or any(not prompt_length < end <= token_ids.shape[1] for end in end_positions)):
        raise ValueError("Each generated row needs a valid, nonempty completion boundary")
    ends = torch.tensor(end_positions, device=token_ids.device)
    positions = torch.arange(token_ids.shape[1], device=token_ids.device)
    mask = (positions[None, :] < ends[:, None]).to(token_ids.dtype)
    scores = _completion_logprobs(model, token_ids, prompt_length, temperature, mask)
    return [row[:end - prompt_length] for row, end in zip(scores, end_positions)]


def grpo_token_objective(new_logprobs, old_logprobs, reference_logprobs, advantage,
                         clip_eps=0.2, beta_kl=0.001, norm_constant=256):
    """Legacy call order, delegating token-sum normalization to the W1 objective."""
    return dr_grpo_token_objective(new_logprobs, old_logprobs, reference_logprobs,
        advantage, norm_constant=norm_constant, clip_eps=clip_eps, beta_kl=beta_kl)


def answer_stopping_criteria(tokenizer, prompt_length):
    """Remember each row's first closing tag or sampled EOS, with end-exclusive offsets."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    eos = tokenizer.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())

    class ClosingAnswer(StoppingCriteria):
        def __init__(self):
            self.end_positions = []

        def __call__(self, input_ids, scores, **kwargs):
            if not self.end_positions:
                self.end_positions = [None] * input_ids.shape[0]
            completions = input_ids[:, prompt_length:].tolist()
            for row, tokens in enumerate(completions):
                if self.end_positions[row] is not None or not tokens:
                    continue
                if tokens[-1] in eos_ids or "</answer>" in tokenizer.decode(tokens, skip_special_tokens=False):
                    self.end_positions[row] = input_ids.shape[1]
            return torch.tensor([end is not None for end in self.end_positions],
                                device=input_ids.device, dtype=torch.bool)

    return StoppingCriteriaList([ClosingAnswer()])


def sample_rollouts_and_logprobs(model, tokenizer, prompt_ids, count, max_new_tokens, temperature):
    """Sample a batch in one call and score the same, explicitly bounded tokens."""
    prompt_length = prompt_ids.shape[1]
    stopping = answer_stopping_criteria(tokenizer, prompt_length)
    generated = model.generate(input_ids=prompt_ids,
        attention_mask=torch.ones_like(prompt_ids), do_sample=True,
        num_return_sequences=count, num_beams=1, return_dict_in_generate=False,
        temperature=temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
        max_new_tokens=max_new_tokens, use_cache=True,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        stop_strings=None, stopping_criteria=stopping)
    if generated.shape[0] != count:
        raise RuntimeError(f"Expected {count} generated rows, received {generated.shape[0]}")
    recorded = stopping[0].end_positions
    if len(recorded) != count:
        raise RuntimeError("Generation did not report the per-row stopping boundaries")
    end_positions = [generated.shape[1] if end is None else end for end in recorded]
    old = batched_completion_token_logprobs(model, generated, prompt_length, end_positions, temperature)
    _activate_adapter(model, "reference")
    try:
        ref = batched_completion_token_logprobs(model, generated, prompt_length, end_positions, temperature)
    finally:
        _activate_adapter(model, "default")
    tokens = generated.cpu()
    return [(tokens[i:i + 1, :end].clone(), old[i].cpu().clone(), ref[i].cpu().clone())
            for i, end in enumerate(end_positions)]


def _expect_checkpoint_hash(path, expected):
    """Reopen a known path; a mounted Drive can expose a newly closed file late."""
    from src.training.checkpoint_sync import digest
    from time import sleep

    error = None
    for delay in (0, 1, 2, 4, 8, 16, 32, 64, 64, 64):
        if delay:
            sleep(delay)
        try:
            actual = digest(path)
        except OSError as exc:
            error = exc
        else:
            if actual == expected:
                return
            error = ValueError(f"SHA256 {actual} differs from {expected}")
    raise OSError(f"Cannot verify checkpoint bytes at {path}: {error}") from error


def seal_grpo_checkpoint(checkpoint, step, data_fingerprint, contract, drive_root=None):
    """Publish a locally finalized native checkpoint. The receipt is the commit record."""
    import hashlib
    import shutil
    import uuid
    from src.training.checkpoint_sync import MANIFEST, digest, files_metadata, verify

    local = Path(checkpoint)
    if local.name != f"checkpoint-{step}":
        raise ValueError(f"Unexpected local checkpoint for step {step}: {local}")
    manifest = verify(local)
    if drive_root is not None and manifest is None:
        raise ValueError(f"Native manifest missing from local checkpoint: {local}")
    metadata = manifest["files"] if manifest is not None else files_metadata(local)
    hashes = {name: entry["sha256"] for name, entry in metadata.items()}
    if manifest is not None:
        hashes[MANIFEST] = digest(local / MANIFEST)

    target = local
    if drive_root is not None:
        target = Path(drive_root) / local.name
        # One writer per unique attempt. Never merge a partial or older checkpoint.
        target.mkdir(parents=True, exist_ok=False)
        for relative in [*sorted(hashes.keys() - {"COMPLETE"}), "COMPLETE"]:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with (local / relative).open("rb") as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            _expect_checkpoint_hash(destination, hashes[relative])

    root = Path(__file__).resolve().parents[2]
    sources = ("src/training/grpo_reward.py", "src/training/train_grpo_generator.py",
               "src/training/s4_data.py", "src/training/s4_pipeline.py", "src/training/runtime.py")
    receipt = dict(schema=1, step=int(step), checkpoint_name=target.name,
                   data_sha256=data_fingerprint, contract=contract, base_commit=os.environ.get("S4_BASE_COMMIT", ""),
                   source_hashes={name: digest(root / name) for name in sources}, files=hashes)
    folder = target.parent / "_durable"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (target.name + ".json")
    payload = json.dumps(receipt, sort_keys=True, indent=2).encode("utf-8")
    receipt_hash = hashlib.sha256(payload).hexdigest()
    temp = folder / (path.name + "." + uuid.uuid4().hex + ".partial")
    temp.write_bytes(payload)
    _expect_checkpoint_hash(temp, receipt_hash)
    temp.replace(path)
    _expect_checkpoint_hash(path, receipt_hash)
    return str(path)


def _schema_for_record(record, db_path):
    if record.get("schema") or record.get("ddl_statements"):
        return record.get("schema", record.get("ddl_statements", ""))
    connection = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    try:
        return ";\n".join(row[0] for row in connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY name"))
    finally:
        connection.close()


def _activate_adapter(model, name):
    model.set_adapter(name)
    for pname, parameter in model.named_parameters():
        if ".reference." in pname:
            parameter.requires_grad_(False)


from src.training.checkpoint_sync import persistent_training


@persistent_training('grpo_3b')
def run_grpo_training(data_path="data/mini/mini_bird.jsonl", db_dir="data/mini",
    output_dir=None, drive_dir=None, num_rollouts=4, epochs=2,
    learning_rate=5e-6, dry_run=False, **kwargs):
    """Sequential, memory-bounded policy optimization from a genuine SFT adapter.

    One shared frozen NF4 base holds trainable policy and immutable reference
    LoRA adapters. Responses are sampled from the model without gold SQL; labels
    are used exclusively in the private execution evaluator and diagnostic heads. Zero-variance groups are skipped,
    not perturbed to manufacture advantages. Checkpoints include both adapters.
    """
    group_size = int(kwargs.get("group_size", num_rollouts))
    rollout_batch = int(kwargs.get("rollout_batch", os.environ.get("ROLLOUT_BATCH", group_size)))
    if dry_run:
        return dict(run_dry_run(mini_bird_path=data_path, db_dir=db_dir,
                                group_size=group_size), mode="smoke", trained=False)
    if not TORCH_AVAILABLE:
        raise RuntimeError("Real GRPO requires PyTorch/Transformers/PEFT/bitsandbytes; dry_run=True is smoke only")
    from src.training.runtime import (load_records, build_prompt, load_causal_model,
        seed_everything, resolve_db, ExperimentLogger, dataset_fingerprint,
        save_checkpoint, load_checkpoint, selected_prompt_format, check_prompt_format)
    from src.training.train_sft_generator import _optimizer_update, _resolve_resume, _generation_extra
    import sqlglot  # Required for genuine atomic AST rewards, optional only in smoke mode.
    sft_checkpoint = kwargs.get("sft_checkpoint", kwargs.get("adapter_path"))
    initial_resume = kwargs.get("resume_from_checkpoint")
    if initial_resume and (Path(initial_resume) / "reference" / "adapter_config.json").is_file():
        sft_checkpoint = str(Path(initial_resume) / "reference")
    if not sft_checkpoint or not (Path(sft_checkpoint) / "adapter_config.json").is_file():
        raise ValueError("GRPO requires sft_checkpoint pointing to an exported SFT PEFT adapter")
    prompt_format = selected_prompt_format()
    if not initial_resume:  # A resumed run is checked through its contract instead.
        check_prompt_format(sft_checkpoint, prompt_format)
    output_dir = output_dir or "/kaggle/working/grpo_3b"
    drive_checkpoint_dir = os.environ.get("S4_DRIVE_CHECKPOINT_DIR")
    device = kwargs.get("device", "cuda:0")
    max_steps = int(kwargs.get("max_steps", 100))
    save_steps = int(kwargs.get("save_steps", 25))
    accum = int(kwargs.get("gradient_accumulation_steps", 1))
    max_length = int(kwargs.get("max_length", 1024))
    max_new_tokens = int(kwargs.get("max_new_tokens", 256))
    seed = int(kwargs.get("seed", 42))
    clip_eps = float(kwargs.get("clip_eps", 0.2))
    beta_kl = float(kwargs.get("beta_kl", 0.001))
    temperature = float(kwargs.get("temperature", 1.0))
    if min(max_steps, save_steps, accum, max_new_tokens, epochs) <= 0 or group_size < 2:
        raise ValueError("GRPO needs positive counts and at least two sampled responses per group")
    if not 1 <= rollout_batch <= group_size:
        raise ValueError("rollout_batch must be in [1, group_size]")
    if max_length <= max_new_tokens or not math.isfinite(temperature) or temperature <= 0 or beta_kl < 0 or not 0 < clip_eps < 1:
        raise ValueError("Invalid GRPO length, temperature, KL, or clipping configuration")
    seed_everything(seed)
    rows = load_records(data_path)
    gold_cache_path = kwargs.get("gold_cache_dir") or os.environ.get("S4_GOLD_CACHE_DIR")
    approved_source = kwargs.get("s2_source") or os.environ.get("S4_S2_SOURCE")
    if bool(gold_cache_path) != bool(approved_source):
        raise ValueError("Set both S4_S2_SOURCE and S4_GOLD_CACHE_DIR for cached GRPO")
    if Path(data_path).name == "grpo_train_filtered.jsonl" and not approved_source:
        raise ValueError("The approved S2 GRPO input requires the S4.3 gold cache")
    gold_cache = open_s4_gold_cache(approved_source, gold_cache_path) if approved_source else None
    if gold_cache is not None:
        gold_cache.validate_db_versions(db_dir)
        rows = gold_cache.select_training_rows(rows)
    sft_data = os.environ.get("S4_SFT_DATA")  # Not a kwarg, for the same reason as PROMPT_FORMAT.
    if sft_data:
        from src.training.s4_data import with_sft_schema
        rows, missing = with_sft_schema(rows, sft_data)
        if missing:
            raise ValueError(f"{len(missing)} GRPO rows have no row in {sft_data}")
    for db_id in {row['db_id'] for row in rows}:
        resolve_db(db_dir, db_id)
    resume = _resolve_resume(kwargs.get("resume_from_checkpoint", kwargs.get("resume")), output_dir)
    model, tokenizer = load_causal_model(kwargs.get("model_name_or_path", "meta-llama/Llama-3.2-3B-Instruct"),
        adapter_path=resume or sft_checkpoint, training=True, device=device,
        rank=int(kwargs.get("lora_rank", 16)))
    reference_source = Path(resume) / "reference" if resume and (Path(resume) / "reference").exists() else Path(sft_checkpoint)
    model.load_adapter(str(reference_source), adapter_name="reference", is_trainable=False, torch_device=str(device))
    _activate_adapter(model, "default")
    # Keep sampled and optimized policies identical even if a backbone has dropout.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=str(device).startswith("cuda"))
    fingerprint = dataset_fingerprint(data_path)
    reference_weights = next((reference_source / name for name in
        ("adapter_model.safetensors", "adapter_model.bin") if (reference_source / name).exists()), None)
    if reference_weights is None:
        raise FileNotFoundError("Missing reference SFT adapter weights")
    contract = dict(reward_version="arctic-dr-grpo-v1", candidate_timeout=5.0, gold_timeout=30.0,
        group_size=group_size, rollout_batch=rollout_batch, accumulation=accum, max_length=max_length,
        max_new_tokens=max_new_tokens, seed=seed, beta_kl=beta_kl, clip_eps=clip_eps,
        temperature=temperature, learning_rate=learning_rate, prompt_format=prompt_format,
        reference_sha256=dataset_fingerprint(reference_weights), rollout_stop="</answer>")
    if gold_cache is not None:
        contract["gold_cache_sha256"] = gold_cache.fingerprint
        contract["approved_s2_sha256"] = gold_cache.manifest["source_sha256"]
    if sft_data:
        contract["sft_data_sha256"] = dataset_fingerprint(sft_data)
    logger = ExperimentLogger(output_dir, dict(stage="grpo", mode="train", **contract, checkpoint_interval=save_steps))
    step, first_epoch, first_index = 0, 0, 0
    gold_monitor = GoldExecutionMonitor()
    groups_seen = 0
    restored_counts = {}
    if resume:
        state = load_checkpoint(resume, model, optimizer, scaler=scaler,
            expected_extra=dict(kind='grpo', dataset_fingerprint=fingerprint, contract=contract))
        extra = state["extra"]
        if extra.get("kind") != "grpo" or extra.get("dataset_fingerprint") != fingerprint or extra.get("contract") != contract:
            raise ValueError("Resume checkpoint belongs to another GRPO dataset/configuration")
        step, first_epoch, first_index = state["step"], extra["epoch"], extra["batch_index"]
        gold_monitor = GoldExecutionMonitor.from_state(extra.get("gold_monitor"))
        restored_counts = extra.get("group_counts", {})
        groups_seen = restored_counts.get("groups_seen", 0)
        logger.log(event="resume", step=step, checkpoint=str(resume), epoch=first_epoch, record_index=first_index)
    optimizer.zero_grad(set_to_none=True)
    checkpoint = resume
    last_saved_step = step if resume else None
    skipped_zero = restored_counts.get("skipped_zero", 0)
    skipped_long = restored_counts.get("skipped_long", 0)
    pending = 0
    step_started = None

    def step_time():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        return time.perf_counter()

    checkpoint_dir = output_dir
    previous_local = None
    if drive_checkpoint_dir:
        import tempfile
        # output_dir belongs to this attempt on the Colab VM (KAGGLE_OUTPUT_DIR).
        checkpoint_dir = tempfile.mkdtemp(prefix=".s4-native-", dir=output_dir)

    def persist_policy_checkpoint():
        nonlocal checkpoint, last_saved_step, previous_local
        logger.log(event="checkpoint_saving", step=step, checkpoint_dir=str(drive_checkpoint_dir or checkpoint_dir),
                   local_dir=str(checkpoint_dir))
        checkpoint = save_checkpoint(checkpoint_dir, model, optimizer, step, scaler=scaler,
            tokenizer=tokenizer, extra=_generation_extra("grpo", fingerprint,
                epoch + int(next_index == len(order)), 0 if next_index == len(order) else next_index,
                contract=contract, gold_monitor=gold_monitor.state(),
                group_counts=dict(groups_seen=groups_seen, skipped_zero=skipped_zero,
                                  skipped_long=skipped_long)))
        receipt = None
        if drive_checkpoint_dir:
            import shutil
            local = Path(checkpoint)
            logger.log(event="checkpoint_local_ready", step=step, local_checkpoint=str(local))
            receipt = seal_grpo_checkpoint(local, step, fingerprint, contract, drive_checkpoint_dir)
            checkpoint = str(Path(drive_checkpoint_dir) / local.name)
            # Only prune our private VM spool, after its next checkpoint is verified on Drive.
            if previous_local is not None:
                shutil.rmtree(previous_local, ignore_errors=True)
            previous_local = local
        logger.log(event="checkpoint_saved", step=step, checkpoint_path=str(checkpoint),
                   drive_verified=receipt is not None, receipt_path=receipt)
        last_saved_step = step

    def update_policy_step():
        nonlocal step, pending, step_started
        accumulated_groups = pending
        updated = _optimizer_update(parameters, optimizer, scaler, pending)
        if updated:
            step += 1
        elapsed = step_time() - step_started
        pending = 0
        step_started = None
        logger.log(event="optimizer_update", step=step,
            optimizer_updated=updated,
            s_per_step=elapsed if updated else None,
            accumulated_groups=accumulated_groups,
            partial_accumulation=accumulated_groups < accum,
            peak_vram_bytes=torch.cuda.max_memory_allocated(device)
                if str(device).startswith("cuda") else 0)
        if updated and step % save_steps == 0:
            persist_policy_checkpoint()
        return updated

    epoch, next_index = first_epoch, first_index
    for epoch in range(first_epoch, int(epochs)):
        order = list(range(len(rows)))
        random.Random(seed + epoch).shuffle(order)
        for record_index in range(first_index if epoch == first_epoch else 0, len(order)):
            if step >= max_steps:
                break
            if step_started is None:
                step_started = step_time()
            item = rows[order[record_index]]
            db_path = resolve_db(db_dir, item["db_id"])
            schema = _schema_for_record(item, db_path)
            prompt = build_prompt(item["question"], schema, item.get("evidence", ""),
                                  prompt_format=prompt_format)
            prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(device)
            next_index = record_index + 1
            if prompt_ids.shape[1] > max_length - max_new_tokens:
                skipped_long += 1
                logger.log(event="skip_overlength", epoch=epoch, record_index=record_index)
                continue
            question_key = item.get("question_id", order[record_index])
            gold_sql = item.get("SQL", item.get("answer", item.get("sql", "")))
            if gold_cache is None:
                try:
                    load_gold_rows(gold_sql, db_path, timeout=30.0)
                except GoldExecutionError as exc:
                    gold_monitor.observe(question_key, failed=True)
                    logger.log(event="skip_gold_error", epoch=epoch, record_index=record_index,
                        question_id=question_key, db_id=item["db_id"], data_path=str(data_path),
                        gold_errors=gold_monitor.failed, gold_attempted=gold_monitor.attempted,
                        gold_error_fraction=gold_monitor.fraction, error=str(exc))
                    gold_monitor.check()
                    continue
                gold_monitor.observe(question_key, failed=False)
                gold_monitor.check()

            _activate_adapter(model, "default")
            model.eval()
            samples = []
            with torch.no_grad():
                for start in range(0, group_size, rollout_batch):
                    samples.extend(sample_rollouts_and_logprobs(model, tokenizer, prompt_ids,
                        min(rollout_batch, group_size - start), max_new_tokens, temperature))
            cached_reward = {"cache": gold_cache, "question_id": question_key} if gold_cache is not None else {}
            rewards = [
                compute_dense_rewards(tokenizer.decode(ids[0, prompt_ids.shape[1]:],
                    skip_special_tokens=True), gold_sql,
                    item.get("think_steps", item.get("reasoning", "")), db_path, **cached_reward)
                for ids, _, _ in samples
            ]
            groups_seen += 1
            lengths = [int(ids.shape[1] - prompt_ids.shape[1]) for ids, _, _ in samples]
            advantages = normalize_group_advantages([r["total_reward"] for r in rewards])
            if not any(advantages):
                skipped_zero += 1
                logger.log(event="skip_zero_variance", step=step, epoch=epoch,
                           rewards=[r["total_reward"] for r in rewards])
            else:
                model.train()
                group_loss = 0.0
                for (ids, old, ref), advantage in zip(samples, advantages):
                    with torch.autocast(device_type="cuda" if str(device).startswith("cuda") else "cpu",
                            dtype=torch.float16 if str(device).startswith("cuda") else torch.bfloat16,
                            enabled=str(device).startswith("cuda")):
                        new = completion_token_logprobs(model, ids.to(device), prompt_ids.shape[1], temperature)
                        loss = grpo_token_objective(new, old.to(device), ref.to(device), advantage,
                            clip_eps=clip_eps, beta_kl=beta_kl, norm_constant=max_new_tokens) / group_size
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite GRPO objective")
                    scaler.scale(loss).backward()
                    group_loss += float(loss.detach())
                    del new, loss
                pending += 1
                logger.log(step=step, epoch=epoch, group_loss=group_loss,
                    rewards=[r["total_reward"] for r in rewards], advantages=advantages,
                    **{head: sum(r[head] for r in rewards) / group_size for head in
                       ("r_format", "r_exec", "r_atomic")})
            mean_reward = sum(r["total_reward"] for r in rewards) / group_size
            logger.log(event="grpo_group", step=step, epoch=epoch,
                mean_reward=mean_reward,
                reward_std=math.sqrt(sum((r["total_reward"] - mean_reward) ** 2 for r in rewards) / group_size),
                mean_completion_len=sum(lengths) / group_size,
                frac_zero_std_groups=skipped_zero / groups_seen,
                kl=sum(float(((ref - old).exp() - (ref - old) - 1).sum())
                       for _, old, ref in samples) / (group_size * max_new_tokens),
                gold_errors=gold_monitor.failed, gold_attempted=gold_monitor.attempted)
            del samples, prompt_ids
            if pending and (pending == accum or next_index == len(order)):
                updated = update_policy_step()
        # Flush a partial window even when the last records were overlength/skipped.
        if pending:
            update_policy_step()
        if step >= max_steps:
            break
        next_index = len(order)
    if step != last_saved_step and (step > 0 or not drive_checkpoint_dir):
        persist_policy_checkpoint()
    result = dict(status="COMPLETED" if step > 0 else "NO_POLICY_UPDATES", mode="train",
        trained=step > 0, optimizer_steps=step, checkpoint_path=checkpoint,
        skipped_zero_variance=skipped_zero, skipped_overlength=skipped_long)
    logger.log(event="finished", **result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Genuine sampled Dense GRPO")
    parser.add_argument("--model_name_or_path", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--sft_checkpoint")
    parser.add_argument("--data_path", default="data/mini/mini_bird.jsonl")
    parser.add_argument("--db_dir", default="data/mini")
    parser.add_argument("--output_dir", default="/kaggle/working/grpo_3b")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--beta_kl", type=float, default=0.001)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--save_steps", type=int, default=25)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main():
    print(json.dumps(run_grpo_training(**vars(parse_args())), indent=2))


if __name__ == "__main__":
    main()
