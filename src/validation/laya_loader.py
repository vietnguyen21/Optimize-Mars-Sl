"""U29 loader for convaiinnovations/laya (direct load + strict ModernBERT encoder fallback)."""

import logging
import os
import re
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_LAYA_MODEL_ID = "convaiinnovations/laya"
DEFAULT_LAYA_REVISION = "44240c3b14f06c5559c20adeb61eb6aa89fa2007"
EXPECTED_MISSING_HEAD_KEYS = frozenset({
    "head.dense.weight",
    "head.norm.weight",
    "classifier.weight",
    "classifier.bias",
})

_EXACT_LAYA_MODEL_TYPE_RE = re.compile(
    r"^The checkpoint you are trying to load has model type `laya` "
    r"but Transformers does not recognize this architecture\."
)


def _is_unrecognized_laya_model_type_error(exc: BaseException) -> bool:
    """Return True only for the exact Transformers unrecognized model_type='laya' error."""
    if isinstance(exc, KeyError):
        return exc.args == ("laya",)
    if isinstance(exc, ValueError):
        return bool(_EXACT_LAYA_MODEL_TYPE_RE.match(str(exc).strip()))
    return False


def _validate_u29_incompatible_keys(missing_keys: list, unexpected_keys: list) -> None:
    """Enforce exact 4 new head keys missing and zero unexpected keys."""
    if (
        len(missing_keys) != len(EXPECTED_MISSING_HEAD_KEYS)
        or set(missing_keys) != EXPECTED_MISSING_HEAD_KEYS
    ):
        raise RuntimeError(
            "U29 fallback missing_keys mismatch: expected exactly "
            f"{sorted(EXPECTED_MISSING_HEAD_KEYS)}, got {sorted(missing_keys)}"
        )
    if unexpected_keys:
        raise RuntimeError(
            f"U29 fallback unexpected_keys must be empty, got {sorted(unexpected_keys)}"
        )


def load_laya_sequence_classifier(
    model_id: str = DEFAULT_LAYA_MODEL_ID,
    revision: Optional[str] = DEFAULT_LAYA_REVISION,
    device: str = "cpu",
    local_files_only: bool = False,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Load Laya as a 2-class sequence classifier (QUC U29).
    1) Try direct AutoModelForSequenceClassification.from_pretrained.
    2) Only if it fails due to unrecognized model_type='laya', execute U29 fallback:
       load encoder/config.json, tokenizer/, and encoder.* weights from model.safetensors
       into a 2-class classifier, and verify missing_keys == 4 head keys and unexpected_keys == [].
    """
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    is_local_dir = os.path.isdir(model_id)
    load_kwargs: Dict[str, Any] = {"local_files_only": local_files_only}
    if not is_local_dir:
        load_kwargs["num_labels"] = 2
        if revision:
            load_kwargs["revision"] = revision

    # 1) Direct model load: catch ONLY exact unrecognized model_type='laya'
    direct_model = None
    try:
        direct_model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            attn_implementation="eager",
            reference_compile=False,
            **load_kwargs,
        )
    except (ValueError, KeyError) as exc:
        if not _is_unrecognized_laya_model_type_error(exc):
            raise
        logger.warning(
            "Direct AutoModelForSequenceClassification load failed (%s: %s); using U29 fallback.",
            type(exc).__name__,
            exc,
        )

    if direct_model is not None:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **load_kwargs)
        model = direct_model.to(device)
        model.eval()
        report = {
            "model_id": model_id,
            "revision": None if is_local_dir else revision,
            "load_mode": "direct",
            "device": device,
            "missing_keys": [],
            "unexpected_keys": [],
            "dropped_non_encoder_keys": [],
        }
        return model, tokenizer, report

    # 2) U29 fallback: ModernBERT encoder + new 2-class classification head
    if is_local_dir:
        local_dir = model_id
    else:
        local_dir = snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=["encoder/config.json", "tokenizer/*", "model.safetensors"],
            local_files_only=local_files_only,
        )

    enc_dir = os.path.join(local_dir, "encoder")
    tok_dir = os.path.join(local_dir, "tokenizer")
    weights_path = os.path.join(local_dir, "model.safetensors")

    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(enc_dir, local_files_only=True)
    cfg.num_labels = 2
    cfg.id2label = {0: "incorrect", 1: "correct"}
    cfg.label2id = {"incorrect": 0, "correct": 1}
    cfg.attn_implementation = "eager"
    cfg.reference_compile = False

    tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_config(cfg)

    base_prefix = model.base_model_prefix + "."
    raw_sd = load_file(weights_path, device="cpu")
    mapped_sd: Dict[str, Any] = {}
    dropped_non_encoder = []
    for key, tensor in raw_sd.items():
        if key.startswith("encoder."):
            mapped_sd[base_prefix + key[len("encoder."):]] = tensor
        else:
            dropped_non_encoder.append(key)

    incompatible = model.load_state_dict(mapped_sd, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    _validate_u29_incompatible_keys(missing_keys, unexpected_keys)

    model = model.to(device)
    model.eval()
    report = {
        "model_id": model_id,
        "revision": None if is_local_dir else revision,
        "load_mode": "u29_encoder_fallback",
        "device": device,
        "loaded_encoder_tensors": len(mapped_sd),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "dropped_non_encoder_keys": sorted(dropped_non_encoder),
    }
    return model, tokenizer, report
