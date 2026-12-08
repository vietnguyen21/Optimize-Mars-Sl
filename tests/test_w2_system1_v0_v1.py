"""W2 (S6.2) CPU unit tests: offline-safe Laya U29 loader, LayaScorer, V0 K=1 greedy, V1/V2."""

import importlib.util
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.evaluation.evaluate_end_to_end import EvaluationHarness
from src.validation.laya_loader import (
    DEFAULT_LAYA_MODEL_ID,
    DEFAULT_LAYA_REVISION,
    EXPECTED_MISSING_HEAD_KEYS,
    load_laya_sequence_classifier,
)
from src.validation.laya_scorer import LayaScorer
from src.validation.majority_vote import (
    _sqlite_readonly_uri,
    execute_readonly_sqlite,
    majority_vote_v1,
    sampling_seed,
    select_v0,
    select_v2,
)

_HAS_ML_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("torch", "transformers", "safetensors", "huggingface_hub")
)


def _is_hf_offline() -> bool:
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(var, "").strip().lower() in {"1", "true", "yes"}:
            return True
    return False


def _laya_snapshot_cached() -> bool:
    if not _HAS_ML_DEPS:
        return False
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            DEFAULT_LAYA_MODEL_ID,
            revision=DEFAULT_LAYA_REVISION,
            allow_patterns=["encoder/config.json", "tokenizer/*", "model.safetensors"],
            local_files_only=True,
        )
        return True
    except Exception:
        return False


def _can_run_real_laya_test() -> bool:
    if not _HAS_ML_DEPS:
        return False
    if _laya_snapshot_cached():
        return True
    if _is_hf_offline():
        return False
    return os.environ.get("RUN_LIVE_LAYA_TESTS", "0").strip().lower() in {"1", "true", "yes"}


def _make_test_db(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price INTEGER)")
    conn.executemany(
        "INSERT INTO items VALUES (?, ?, ?)",
        [(1, "apple", 10), (2, "banana", 20), (3, "cherry", 30)],
    )
    conn.commit()
    conn.close()


class TestV0V1V2Rules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "test.sqlite")
        _make_test_db(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_u5_sampling_seed(self):
        self.assertEqual(sampling_seed(0, 0), 42)
        self.assertEqual(sampling_seed(17, 3), 42 + 17000 + 3)
        with self.assertRaises(ValueError):
            sampling_seed(-1, 0)

    def test_v0_picks_smallest_sample_idx(self):
        cands = [{"sample_idx": 2, "sql": "SELECT 2"}, {"sample_idx": 0, "sql": "SELECT 0"}]
        res = select_v0(cands)
        self.assertEqual(res["selected_sql"], "SELECT 0")
        self.assertEqual(res["selected_sample_idx"], 0)
        self.assertFalse(res["abstained"])

    def test_sqlite_uri_escaping_and_blocks_attach(self):
        # Verify '?' and other URI-reserved characters are escaped in _sqlite_readonly_uri output
        escaped_uri = _sqlite_readonly_uri(os.path.join(self.tmp.name, "dir with spaces #1?v=2%20.sqlite"))
        self.assertTrue(escaped_uri.startswith("file:"))
        self.assertTrue(escaped_uri.endswith("?mode=ro"))
        path_part = escaped_uri[:-len("?mode=ro")]
        self.assertIn("%3F", path_part)
        self.assertIn("%23", path_part)
        self.assertIn("%2520", path_part)
        self.assertIn("%20", path_part)
        self.assertNotIn("?", path_part)

        # Windows-safe filename on disk (no '?') containing spaces, '#', and '%'
        tricky_db = os.path.join(self.tmp.name, "dir with spaces #1 v=2%20.sqlite")
        _make_test_db(tricky_db)
        ok, rows, err = execute_readonly_sqlite("SELECT COUNT(*) FROM items", tricky_db)
        self.assertTrue(ok, err)
        self.assertEqual(rows, [(3,)])

        # ATTACH DATABASE must be blocked by SQLite authorizer
        ok_att, rows_att, err_att = execute_readonly_sqlite(
            "ATTACH DATABASE ':memory:' AS extra", tricky_db
        )
        self.assertFalse(ok_att)
        self.assertIsNone(rows_att)
        self.assertIsNotNone(err_att)

        # majority_vote_v1 discards ATTACH candidate and picks valid candidate
        cands = [
            {"sample_idx": 0, "sql": "ATTACH DATABASE ':memory:' AS extra"},
            {"sample_idx": 1, "sql": "SELECT name FROM items WHERE id = 1"},
        ]
        res = majority_vote_v1(cands, tricky_db, timeout_s=30.0)
        self.assertEqual(res["selected_sample_idx"], 1)
        self.assertEqual(res["total_valid"], 1)

    def test_v1_groups_by_frozenset_rows(self):
        cands = [
            {"sample_idx": 0, "sql": "SELECT id FROM items WHERE price = 30"},
            {"sample_idx": 1, "sql": "SELECT id FROM items WHERE price <= 20 ORDER BY id DESC"},
            {"sample_idx": 2, "sql": "SELECT id FROM items WHERE price <= 20 ORDER BY id ASC"},
            {"sample_idx": 3, "sql": "SELECT broken_col FROM nonexistent"},
        ]
        res = majority_vote_v1(cands, self.db_path, timeout_s=30.0)
        self.assertEqual(res["selected_sample_idx"], 1)
        self.assertEqual(res["winning_votes"], 2)
        self.assertEqual(res["total_valid"], 3)

    def test_v1_empty_result_set_is_valid(self):
        cands = [
            {"sample_idx": 0, "sql": "SELECT id FROM items WHERE price > 999"},
            {"sample_idx": 1, "sql": "SELECT id FROM items WHERE name = 'missing'"},
            {"sample_idx": 2, "sql": "SELECT id FROM items WHERE id = 1"},
        ]
        res = majority_vote_v1(cands, self.db_path, timeout_s=30.0)
        self.assertEqual(res["selected_sample_idx"], 0)
        self.assertEqual(res["winning_votes"], 2)

    def test_v1_tie_breaks_by_smallest_sample_idx(self):
        cands = [
            {"sample_idx": 3, "sql": "SELECT id FROM items WHERE id = 2"},
            {"sample_idx": 1, "sql": "SELECT id FROM items WHERE id = 2"},
            {"sample_idx": 2, "sql": "SELECT id FROM items WHERE id = 1"},
            {"sample_idx": 0, "sql": "SELECT id FROM items WHERE id = 1"},
        ]
        res = majority_vote_v1(cands, self.db_path, timeout_s=30.0)
        self.assertEqual(res["selected_sample_idx"], 0)
        self.assertEqual(res["winning_votes"], 2)

    def test_v1_all_errored_returns_empty(self):
        cands = [
            {"sample_idx": 0, "sql": "SELECT * FROM no_such_table"},
            {"sample_idx": 1, "sql": "INVALID SQL SYNTAX"},
            {"sample_idx": 2, "sql": ""},
        ]
        res = majority_vote_v1(cands, self.db_path, timeout_s=30.0)
        self.assertEqual(res["selected_sql"], "")
        self.assertIsNone(res["selected_sample_idx"])
        self.assertEqual(res["total_valid"], 0)

    def test_v1_timeout_discards_slow_candidate(self):
        slow_sql = (
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 10000000) "
            "SELECT count(*) FROM cnt"
        )
        cands = [
            {"sample_idx": 0, "sql": slow_sql},
            {"sample_idx": 1, "sql": "SELECT id FROM items WHERE id = 1"},
        ]
        res = majority_vote_v1(cands, self.db_path, timeout_s=0.05)
        self.assertEqual(res["selected_sample_idx"], 1)
        self.assertEqual(res["candidate_logs"][0]["error"], "timeout")

    def test_v2_tie_break_and_boundary_score_equals_tau(self):
        cands = [{"sample_idx": 2, "sql": "SELECT 2"}, {"sample_idx": 1, "sql": "SELECT 1"}]
        res_tie = select_v2(cands, [0.85, 0.85], tau=0.75)
        self.assertFalse(res_tie["abstained"])
        self.assertEqual(res_tie["selected_sample_idx"], 1)
        self.assertEqual(res_tie["selected_sql"], "SELECT 1")

        # Boundary: best_score == tau MUST be accepted (not abstained)
        res_eq = select_v2(cands, [0.50, 0.75], tau=0.75)
        self.assertFalse(res_eq["abstained"])
        self.assertEqual(res_eq["selected_sample_idx"], 1)
        self.assertEqual(res_eq["selected_sql"], "SELECT 1")
        self.assertAlmostEqual(res_eq["confidence"], 0.75)

        # Strictly below tau: best_score < tau MUST abstain
        res_lt = select_v2(cands, [0.50, 0.75 - 1e-6], tau=0.75)
        self.assertTrue(res_lt["abstained"])
        self.assertIsNone(res_lt["selected_sample_idx"])
        self.assertEqual(res_lt["selected_sql"], "")


@unittest.skipUnless(_HAS_ML_DEPS, "torch/transformers/safetensors required")
class TestLayaOfflineTinyModernBERT(unittest.TestCase):
    """100% offline unit tests using a tiny ModernBERT checkpoint on disk (works under HF_HUB_OFFLINE=1)."""

    def _build_tiny_laya_dir(self, root: Path, drop_encoder_key: bool = False, extra_unexpected_key: bool = False) -> Path:
        import torch
        from safetensors.torch import save_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

        vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "select": 4, "1": 5, "from": 6, "t": 7}
        tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok_backend.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tok_backend,
            unk_token="[UNK]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
        )
        tok.save_pretrained(root / "tokenizer")

        cfg = ModernBertConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=64,
            local_attention=16,
            global_attn_every_n_layers=1,
            pad_token_id=0,
            cls_token_id=2,
            sep_token_id=3,
            bos_token_id=2,
            eos_token_id=3,
        )
        cfg.save_pretrained(root / "encoder")
        (root / "config.json").write_text(
            json.dumps({"model_type": "laya", "architectures": ["LayaTypedDecisions"]}),
            encoding="utf-8",
        )

        enc_model = ModernBertModel(cfg)
        sd = {f"encoder.{k}": v.detach().cpu().contiguous() for k, v in enc_model.state_dict().items()}
        sd["act_head.0.weight"] = torch.zeros((4, 32))
        sd["scorer.0.weight"] = torch.zeros((2, 32))
        if drop_encoder_key:
            first_enc_key = next(k for k in sd if k.startswith("encoder."))
            del sd[first_enc_key]
        if extra_unexpected_key:
            sd["encoder.nonexistent_layer.weight"] = torch.zeros((4, 4))
        save_file(sd, str(root / "model.safetensors"))
        return root

    def test_offline_u29_fallback_and_strict_key_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = self._build_tiny_laya_dir(Path(tmp) / "tiny_laya")
            model, tokenizer, report = load_laya_sequence_classifier(
                model_id=str(ckpt),
                revision=None,
                device="cpu",
                local_files_only=True,
            )
            self.assertEqual(report["load_mode"], "u29_encoder_fallback")
            self.assertEqual(set(report["missing_keys"]), EXPECTED_MISSING_HEAD_KEYS)
            self.assertEqual(report["unexpected_keys"], [])
            self.assertEqual(report["dropped_non_encoder_keys"], ["act_head.0.weight", "scorer.0.weight"])

            final_dir = Path(tmp) / "final"
            final_dir.mkdir()
            model.save_pretrained(final_dir)
            tokenizer.save_pretrained(final_dir)
            (final_dir / "calibration_meta.json").write_text(
                json.dumps({"trained": True, "mode": "train", "temperature": 1.1, "max_length": 64}),
                encoding="utf-8",
            )
            scorer = LayaScorer(model_path=str(final_dir), device="cpu", dry_run=False)
            probs = scorer.score_candidates_parallel("q", "CREATE TABLE t (id INT);", ["select 1 from t"])
            self.assertEqual(len(probs), 1)
            self.assertGreaterEqual(probs[0], 0.0)
            self.assertLessEqual(probs[0], 1.0)

    def test_u29_raises_on_wrong_missing_or_unexpected_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_missing = self._build_tiny_laya_dir(Path(tmp) / "bad_missing", drop_encoder_key=True)
            with self.assertRaisesRegex(RuntimeError, "missing_keys mismatch"):
                load_laya_sequence_classifier(str(bad_missing), revision=None, device="cpu", local_files_only=True)

            bad_unexp = self._build_tiny_laya_dir(Path(tmp) / "bad_unexp", extra_unexpected_key=True)
            with self.assertRaisesRegex(RuntimeError, "unexpected_keys must be empty"):
                load_laya_sequence_classifier(str(bad_unexp), revision=None, device="cpu", local_files_only=True)

    def test_non_model_type_errors_are_not_swallowed(self):
        from transformers import AutoModelForSequenceClassification

        with mock.patch.object(
            AutoModelForSequenceClassification,
            "from_pretrained",
            side_effect=OSError("Offline mode: network disabled"),
        ):
            with self.assertRaises(OSError):
                load_laya_sequence_classifier("convaiinnovations/laya", device="cpu", local_files_only=True)

        with mock.patch.object(
            AutoModelForSequenceClassification,
            "from_pretrained",
            side_effect=ValueError("Unrecognized parameter 'foo' in convaiinnovations/laya"),
        ):
            with self.assertRaisesRegex(ValueError, "Unrecognized parameter"):
                load_laya_sequence_classifier("convaiinnovations/laya", device="cpu", local_files_only=True)


@unittest.skipUnless(
    _can_run_real_laya_test(),
    "Real convaiinnovations/laya checkpoint skipped (not in HF cache and RUN_LIVE_LAYA_TESTS!=1)",
)
class TestLayaCPUAndScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.tokenizer, cls.report = load_laya_sequence_classifier(
            model_id=DEFAULT_LAYA_MODEL_ID,
            revision=DEFAULT_LAYA_REVISION,
            device="cpu",
            local_files_only=_is_hf_offline(),
        )

    def test_laya_u29_fallback_report(self):
        self.assertEqual(self.report["revision"], DEFAULT_LAYA_REVISION)
        self.assertEqual(self.report["load_mode"], "u29_encoder_fallback")
        self.assertEqual(self.report["loaded_encoder_tensors"], 170)
        self.assertEqual(self.report["unexpected_keys"], [])
        self.assertEqual(set(self.report["missing_keys"]), EXPECTED_MISSING_HEAD_KEYS)

    def test_laya_scorer_strict_loading_and_cpu_scoring(self):
        with self.assertRaises(ValueError):
            LayaScorer(model_path=None, dry_run=False)

        with tempfile.TemporaryDirectory() as tmp:
            final_dir = Path(tmp) / "final"
            final_dir.mkdir()
            self.model.save_pretrained(final_dir)
            self.tokenizer.save_pretrained(final_dir)

            with self.assertRaises(FileNotFoundError):
                LayaScorer(model_path=str(final_dir), device="cpu", dry_run=False)

            (final_dir / "calibration_meta.json").write_text(
                json.dumps({"trained": False, "mode": "smoke", "temperature": 1.0}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                LayaScorer(model_path=str(final_dir), device="cpu", dry_run=False)

            (final_dir / "calibration_meta.json").write_text(
                json.dumps({"trained": True, "mode": "train", "temperature": 1.25, "max_length": 256}),
                encoding="utf-8",
            )
            scorer = LayaScorer(model_path=str(final_dir), device="cpu", dry_run=False)
            probs = scorer.score_candidates_parallel(
                question="How many items?",
                schema_ddl="CREATE TABLE items (id INTEGER, name TEXT);",
                candidates=["SELECT COUNT(*) FROM items", "SELECT name FROM items"],
            )
            self.assertEqual(len(probs), 2)
            for p in probs:
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)


class TestHarnessV0V1Smoke(unittest.TestCase):
    def test_v0_enforces_k1_greedy_even_if_k4_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = EvaluationHarness(
                db_dir="data/mini",
                num_candidates=4,
                temperature=0.7,
                dry_run=True,
                validator_mode="v0",
                output_log_dir=os.path.join(tmp, "logs"),
                output_report_dir=os.path.join(tmp, "reports"),
            )
            self.assertEqual(harness.num_candidates, 1)
            self.assertEqual(harness.temperature, 0.0)
            metrics = harness.evaluate_dataset("data/mini/mini_bird.jsonl", limit_samples=2)
            self.assertEqual(metrics["validator_mode"], "v0")
            self.assertEqual(metrics["num_candidates"], 1)
            self.assertEqual(metrics["temperature"], 0.0)
            with open(os.path.join(tmp, "logs", "evaluation_results.jsonl"), encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            self.assertTrue(all(len(r["candidates"]) == 1 for r in rows))

    def test_harness_v1_on_mini(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = EvaluationHarness(
                db_dir="data/mini",
                num_candidates=4,
                dry_run=True,
                validator_mode="v1",
                output_log_dir=os.path.join(tmp, "logs"),
                output_report_dir=os.path.join(tmp, "reports"),
            )
            metrics = harness.evaluate_dataset("data/mini/mini_bird.jsonl", limit_samples=3)
            self.assertEqual(metrics["validator_mode"], "v1")
            self.assertEqual(metrics["total_queries"], 3)


if __name__ == "__main__":
    unittest.main()
