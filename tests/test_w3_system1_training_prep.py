"""W3 (S6.3) CPU fixture tests: Laya U29 2-class training, margin sign parity, split assert, resume, and LayaScorer."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

from src.training.train_decision_model import (
    _decision_margins,
    build_candidate_dataset,
    calibrate_probabilities,
    configure_dual_lr_optimizer,
    decision_text,
    run_decision_model_training,
)
from src.validation.laya_loader import EXPECTED_MISSING_HEAD_KEYS, load_laya_sequence_classifier
from src.validation.laya_scorer import LayaScorer

_HAS_ML = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("torch", "transformers", "safetensors", "tokenizers")
)


@unittest.skipUnless(_HAS_ML, "torch/transformers/safetensors/tokenizers required")
class TestW3System1LayaCPUFixture(unittest.TestCase):
    def setUp(self):
        import torch
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        import torch
        torch.set_num_threads(self.old_threads)
        self.tmp.cleanup()

    def _build_tiny_laya_checkpoint(self, ckpt_dir: Path) -> Path:
        import torch
        from safetensors.torch import save_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

        tokens = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]",
            "question", "answer", "schema", "select", "count", "from", "clients", "district_id", "where", "1", "0",
        ]
        vocab = {tok: i for i, tok in enumerate(tokens)}
        backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="[PAD]",
            unk_token="[UNK]",
            cls_token="[CLS]",
            sep_token="[SEP]",
        )
        tok.save_pretrained(ckpt_dir / "tokenizer")

        cfg = ModernBertConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=128,
            local_attention=16,
            global_attn_every_n_layers=1,
            pad_token_id=0,
            cls_token_id=2,
            sep_token_id=3,
            bos_token_id=2,
            eos_token_id=3,
        )
        cfg.save_pretrained(ckpt_dir / "encoder")
        (ckpt_dir / "config.json").write_text(
            json.dumps({"model_type": "laya", "architectures": ["LayaTypedDecisions"]}),
            encoding="utf-8",
        )

        enc = ModernBertModel(cfg)
        sd = {f"encoder.{k}": v.detach().cpu().contiguous() for k, v in enc.state_dict().items()}
        sd["act_head.0.weight"] = torch.zeros((4, 32))
        sd["scorer.0.weight"] = torch.zeros((2, 32))
        save_file(sd, str(ckpt_dir / "model.safetensors"))
        return ckpt_dir

    def test_dual_lr_grouping_on_laya_2class_model(self):
        ckpt = self._build_tiny_laya_checkpoint(self.root / "laya_src")
        model, _, report = load_laya_sequence_classifier(str(ckpt), revision=None, device="cpu", local_files_only=True)
        self.assertEqual(report["load_mode"], "u29_encoder_fallback")
        opt = configure_dual_lr_optimizer(model, lr_backbone=1e-5, lr_head=1e-4)
        by_name = {g["name"]: g for g in opt.param_groups}
        self.assertEqual(by_name["backbone"]["lr"], 1e-5)
        self.assertEqual(by_name["head"]["lr"], 1e-4)
        self.assertGreater(len(by_name["backbone"]["params"]), 0)
        self.assertEqual(len(by_name["head"]["params"]), 4)

    def test_trainer_margin_sign_matches_scorer(self):
        """LOW-03: verify trainer _decision_margins sign and calibrated probability match LayaScorer."""
        import torch

        ckpt = self._build_tiny_laya_checkpoint(self.root / "laya_src")
        model, tokenizer, _ = load_laya_sequence_classifier(str(ckpt), revision=None, device="cpu", local_files_only=True)

        # Force asymmetric classifier biases: class 1 > class 0 -> positive margin (> 0.5),
        # and class 0 > class 1 -> negative margin (< 0.5).
        export_pos = self.root / "final_pos"
        export_pos.mkdir()
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.copy_(torch.tensor([-0.5, 1.5]))  # margin = 1.5 - (-0.5) = +2.0
        model.save_pretrained(export_pos)
        tokenizer.save_pretrained(export_pos)
        temp = 0.8
        (export_pos / "calibration_meta.json").write_text(
            json.dumps({"trained": True, "mode": "train", "temperature": temp, "max_length": 128}),
            encoding="utf-8",
        )

        text = decision_text("Count clients", "CREATE TABLE clients (id INT);", "SELECT COUNT(*) FROM clients")
        inputs = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
        with torch.inference_mode():
            trainer_margin = float(_decision_margins(model(**inputs).logits)[0])
        self.assertGreater(trainer_margin, 0.0)
        self.assertAlmostEqual(trainer_margin, 2.0, places=5)

        scorer_pos = LayaScorer(model_path=str(export_pos), device="cpu", dry_run=False)
        scorer_prob_pos = scorer_pos.score_candidates_parallel(
            "Count clients", "CREATE TABLE clients (id INT);", ["SELECT COUNT(*) FROM clients"]
        )[0]
        trainer_prob_pos = calibrate_probabilities([trainer_margin], temperature=temp)[0]
        self.assertGreater(scorer_prob_pos, 0.5)
        self.assertAlmostEqual(trainer_prob_pos, scorer_prob_pos, places=6)

        # Opposite sign: class 0 > class 1 -> negative margin (< 0.5)
        export_neg = self.root / "final_neg"
        export_neg.mkdir()
        with torch.no_grad():
            model.classifier.bias.copy_(torch.tensor([1.5, -0.5]))  # margin = -0.5 - 1.5 = -2.0
        model.save_pretrained(export_neg)
        tokenizer.save_pretrained(export_neg)
        (export_neg / "calibration_meta.json").write_text(
            json.dumps({"trained": True, "mode": "train", "temperature": temp, "max_length": 128}),
            encoding="utf-8",
        )
        with torch.inference_mode():
            neg_margin = float(_decision_margins(model(**inputs).logits)[0])
        self.assertLess(neg_margin, 0.0)
        self.assertAlmostEqual(neg_margin, -2.0, places=5)

        scorer_neg = LayaScorer(model_path=str(export_neg), device="cpu", dry_run=False)
        scorer_prob_neg = scorer_neg.score_candidates_parallel(
            "Count clients", "CREATE TABLE clients (id INT);", ["SELECT COUNT(*) FROM clients"]
        )[0]
        trainer_prob_neg = calibrate_probabilities([neg_margin], temperature=temp)[0]
        self.assertLess(scorer_prob_neg, 0.5)
        self.assertAlmostEqual(trainer_prob_neg, scorer_prob_neg, places=6)

    def test_rejects_non_train_split_rows(self):
        """LOW-04: assert training rows must belong to split 'train' ('train:<line>')."""
        ckpt = self._build_tiny_laya_checkpoint(self.root / "laya_src")
        bad_train = self.root / "bad_train.jsonl"
        cal_path = self.root / "decision_cal_a.jsonl"
        test_path = self.root / "decision_cal_b.jsonl"

        cal_rows = [
            {
                "question_id": "retrieval_dev:0",
                "db_id": "db",
                "split": "cal_a",
                "question": "q cal",
                "schema": "CREATE TABLE t (id INT);",
                "sql": f"SELECT {lbl}",
                "label": lbl,
            }
            for lbl in (0, 1)
        ]
        test_rows = [
            {
                "question_id": "cal_b:0",
                "db_id": "db",
                "split": "cal_b",
                "question": "q test",
                "schema": "CREATE TABLE t (id INT);",
                "sql": f"SELECT {lbl}",
                "label": lbl,
            }
            for lbl in (0, 1)
        ]
        bad_rows = [
            {
                "question_id": "retrieval_dev:99",
                "db_id": "db",
                "split": "cal_a",
                "question": "q wrong split",
                "schema": "CREATE TABLE t (id INT);",
                "sql": f"SELECT {lbl}",
                "label": lbl,
            }
            for lbl in (0, 1)
        ]
        # Deliberately pass cal_a rows as training data -> must fail assert
        bad_train.write_text("".join(json.dumps(r) + "\n" for r in bad_rows), encoding="utf-8")
        cal_path.write_text("".join(json.dumps(r) + "\n" for r in cal_rows), encoding="utf-8")
        test_path.write_text("".join(json.dumps(r) + "\n" for r in test_rows), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "must belong to split 'train'"):
            run_decision_model_training(
                data_path=str(bad_train),
                calibration_path=str(cal_path),
                test_path=str(test_path),
                output_dir=str(self.root / "out_bad"),
                model_name_or_path=str(ckpt),
                device="cpu",
                dry_run=False,
                max_steps=1,
            )

    def test_cpu_fixture_train_resume_and_scorer_reload(self):
        import torch
        from transformers import AutoModelForSequenceClassification

        ckpt = self._build_tiny_laya_checkpoint(self.root / "laya_src")

        seed_records = [
            {
                "db_id": "financial_mini",
                "question": f"Count clients group {i}",
                "SQL": "SELECT COUNT(*) FROM clients",
                "candidates": [
                    "SELECT COUNT(*) FROM clients",
                    "SELECT COUNT(*) + 1 FROM clients",
                ],
            }
            for i in range(6)
        ]
        labeled = build_candidate_dataset(seed_records, db_dir="data/mini", include_gold=False)
        for idx, row in enumerate(labeled):
            q_idx = idx // 2
            s_idx = idx % 2
            if idx < 8:
                row["question_id"] = f"train:{q_idx}"
                row["split"] = "train"
            elif idx < 10:
                row["question_id"] = f"retrieval_dev:{q_idx - 4}"
                row["split"] = "cal_a"
            else:
                row["question_id"] = f"cal_b:{q_idx - 5}"
                row["split"] = "cal_b"
            row["generator_checkpoint"] = "runs/m3-sft-only-seed42/train/sft_jepa_3b/checkpoint-838"
            row["sample_idx"] = s_idx
            row["seed"] = 42 + 1000 * q_idx + s_idx

        train_path = self.root / "decision_train.jsonl"
        cal_path = self.root / "decision_cal_a.jsonl"
        test_path = self.root / "decision_cal_b.jsonl"
        train_path.write_text("".join(json.dumps(r) + "\n" for r in labeled[:8]), encoding="utf-8")
        cal_path.write_text("".join(json.dumps(r) + "\n" for r in labeled[8:10]), encoding="utf-8")
        test_path.write_text("".join(json.dumps(r) + "\n" for r in labeled[10:12]), encoding="utf-8")

        common = dict(
            data_path=str(train_path),
            calibration_path=str(cal_path),
            test_path=str(test_path),
            model_name_or_path=str(ckpt),
            device="cpu",
            dry_run=False,
            max_length=128,
            gradient_accumulation_steps=2,
            save_steps=1,
            seed=42,
            lr_backbone=1e-5,
            lr_head=1e-4,
            alpha_cal=0.5,
        )

        first = run_decision_model_training(output_dir=str(self.root / "first"), max_steps=1, **common)
        resumed = run_decision_model_training(
            output_dir=str(self.root / "resumed"),
            max_steps=2,
            resume_from_checkpoint=str(self.root / "first" / "checkpoint-1"),
            **common,
        )
        full = run_decision_model_training(output_dir=str(self.root / "full"), max_steps=2, **common)

        self.assertTrue(first["trained"] and resumed["trained"] and full["trained"])
        self.assertEqual(resumed["laya_load_mode"], "u29_encoder_fallback")
        self.assertEqual(set(resumed["laya_missing_keys"]), EXPECTED_MISSING_HEAD_KEYS)
        self.assertEqual(resumed["laya_unexpected_keys"], [])
        self.assertIn("calibration_ece_unscaled", resumed)
        self.assertIn("calibration_ece", resumed)
        self.assertIn("test_ece_unscaled", resumed)
        self.assertIn("test_ece", resumed)

        m_res = AutoModelForSequenceClassification.from_pretrained(resumed["model_path"])
        m_full = AutoModelForSequenceClassification.from_pretrained(full["model_path"])
        self.assertEqual(m_res.config.num_labels, 2)
        for k, v in m_res.state_dict().items():
            self.assertTrue(torch.equal(v, m_full.state_dict()[k]), f"Mismatch on {k}")

        scorer = LayaScorer(model_path=resumed["model_path"], device="cpu", dry_run=False)
        probs = scorer.score_candidates_parallel(
            question="Count clients group 5",
            schema_ddl="CREATE TABLE clients (client_id INTEGER, district_id INTEGER);",
            candidates=["SELECT COUNT(*) FROM clients", "SELECT COUNT(*) + 1 FROM clients"],
        )
        self.assertEqual(len(probs), 2)
        for p in probs:
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)


    def test_decision_margins_shapes_and_1logit_branch(self):
        """QA-T57-09 & QA-T57-10: >2 logits raises ValueError; 1-logit and 2-logit branches return exact margins."""
        import torch
        from transformers import ModernBertConfig, ModernBertForSequenceClassification

        # QA-T57-09: >2 logits (e.g. [[1., 2., 3.]]) must raise ValueError instead of flattening
        with self.assertRaisesRegex(ValueError, "1 or 2 logits"):
            _decision_margins(torch.tensor([[1.0, 2.0, 3.0]]))
        with self.assertRaisesRegex(ValueError, "1 or 2 logits"):
            _decision_margins(torch.tensor([1.0, 2.0, 3.0]))

        # 2-logit branch: logits[:, 1] - logits[:, 0]
        m2 = _decision_margins(torch.tensor([[0.25, 1.75]]))
        self.assertEqual(tuple(m2.shape), (1,))
        self.assertAlmostEqual(float(m2[0]), 1.5, places=6)

        # QA-T57-10: 1-logit branch (tensor + 1-output model end-to-end)
        m1 = _decision_margins(torch.tensor([[2.25]]))
        self.assertEqual(tuple(m1.shape), (1,))
        self.assertAlmostEqual(float(m1[0]), 2.25, places=6)

        ckpt = self._build_tiny_laya_checkpoint(self.root / "laya_1logit_src")
        one_logit_dir = self.root / "modernbert_1logit"
        one_logit_dir.mkdir()
        _, tok, _ = load_laya_sequence_classifier(str(ckpt), revision=None, device="cpu", local_files_only=True)
        tok.save_pretrained(one_logit_dir)
        cfg1 = ModernBertConfig(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            max_position_embeddings=64,
            local_attention=16,
            global_attn_every_n_layers=1,
            pad_token_id=0,
            cls_token_id=2,
            sep_token_id=3,
            bos_token_id=2,
            eos_token_id=3,
            num_labels=1,
            attn_implementation="eager",
            reference_compile=False,
        )
        ModernBertForSequenceClassification(cfg1).save_pretrained(one_logit_dir)

        rows = [
            {
                "question_id": f"train:{i // 2}",
                "db_id": "db",
                "split": "train",
                "question": f"Q1L {i // 2}",
                "schema": "CREATE TABLE t (id INT);",
                "sql": f"SELECT {i % 2}",
                "label": i % 2,
            }
            for i in range(8)
        ]
        tr_p = self.root / "tr_1l.jsonl"
        ca_p = self.root / "ca_1l.jsonl"
        te_p = self.root / "te_1l.jsonl"
        tr_p.write_text("".join(json.dumps(r) + "\n" for r in rows[:4]), encoding="utf-8")
        ca_p.write_text("".join(json.dumps(dict(r, split="cal_a", question_id="retrieval_dev:0")) + "\n" for r in rows[4:6]), encoding="utf-8")
        te_p.write_text("".join(json.dumps(dict(r, split="cal_b", question_id="cal_b:0")) + "\n" for r in rows[6:8]), encoding="utf-8")

        res1 = run_decision_model_training(
            data_path=str(tr_p),
            calibration_path=str(ca_p),
            test_path=str(te_p),
            output_dir=str(self.root / "out_1l"),
            model_name_or_path=str(one_logit_dir),
            device="cpu",
            dry_run=False,
            max_length=64,
            gradient_accumulation_steps=2,
            save_steps=1,
            max_steps=1,
        )
        self.assertTrue(res1["trained"])
        scorer1 = LayaScorer(model_path=res1["model_path"], device="cpu", dry_run=False)
        probs1 = scorer1.score_candidates_parallel("Q1L 3", "CREATE TABLE t (id INT);", ["SELECT 0", "SELECT 1"])
        self.assertEqual(len(probs1), 2)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs1))

if __name__ == "__main__":
    unittest.main()
