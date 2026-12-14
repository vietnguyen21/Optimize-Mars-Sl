import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from scripts.ablation_steiner_topk import CSV_FIELDNAMES
from scripts.make_s1_paper_assets import generate_s1_paper_assets


COMMIT = "e599095f674678c05b56477f04a5fe27703f15f9"


def _write_sample_inputs(tmp_dir: Path, split: str = "cal_a"):
    metrics_path = tmp_dir / "retrieval_metrics.json"
    metrics = {
        "split": split,
        "n": 662,
        "table_recall": 0.96,
        "table_precision": 0.42,
        "column_recall": 0.94,
        "column_precision": 0.25,
        "tpr_at_25": 0.9399,
        "join_connected_rate": 0.6314,
        "mean_s_prime_cols": 26.84,
        "temperature": 0.05,
        "seed": 42,
        "commit": COMMIT,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    ablation_path = tmp_dir / "ablation_steiner_topk.csv"
    rows = [
        {
            "method": "steiner_tree",
            "k": 25,
            "n": 662,
            "table_recall": 0.96,
            "table_precision": 0.42,
            "column_recall": 0.94,
            "column_precision": 0.25,
            "tpr_at_25": 0.9399,
            "join_connected_rate": 0.6314,
            "mean_s_prime_cols": 26.84,
        },
        {
            "method": "top_k",
            "k": 25,
            "n": 662,
            "table_recall": 0.92,
            "table_precision": 0.45,
            "column_recall": 0.91,
            "column_precision": 0.27,
            "tpr_at_25": 0.9399,
            "join_connected_rate": 0.5100,
            "mean_s_prime_cols": 24.50,
        },
    ]
    with ablation_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    overlength_path = tmp_dir / "overlength.json"
    overlength = {
        "n": 8401,
        "n_kept": 7912,
        "n_dropped_overlength": 489,
        "max_length": 2048,
        "prompt_format": "v2",
        "overlength_rate": 0.058207,
        "tokenizer_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "tokenizer_revision": "0" * 40,
    }
    overlength_path.write_text(json.dumps(overlength, indent=2) + "\n", encoding="utf-8")
    return metrics_path, ablation_path, overlength_path


class TestMakeS1PaperAssets(unittest.TestCase):
    def test_generate_tables_draft_metadata_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            metrics_path, ablation_path, overlength_path = _write_sample_inputs(tmp_dir)
            out_dir = tmp_dir / "paper_assets"

            meta = generate_s1_paper_assets(
                retrieval_metrics_path=metrics_path,
                ablation_csv_path=ablation_path,
                out_dir=out_dir,
                overlength_json_path=overlength_path,
                commit=COMMIT,
                skip_figures=True,
            )

            self.assertTrue(meta["no_test_split_metrics"])
            self.assertIn("no_gnn", meta["limitations_documented"])
            self.assertEqual(meta["commit"], COMMIT)
            self.assertEqual(len(meta["inputs"]["retrieval_metrics"]["sha256"]), 64)
            self.assertEqual(len(meta["inputs"]["ablation_csv"]["sha256"]), 64)

            # Check LF-only line endings on all generated text files
            for fname in (
                "table_s1_retrieval_cal_a.md",
                "table_s1_retrieval_cal_a.tex",
                "table_s1_ablation_steiner_topk.md",
                "table_s1_ablation_steiner_topk.tex",
                "section_s1_grounding_draft.md",
                "paper_assets.meta.json",
            ):
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing {fname}")
                self.assertNotIn(b"\r", fpath.read_bytes(), f"CR found in {fname}")

            draft = (out_dir / "section_s1_grounding_draft.md").read_text(encoding="utf-8")
            self.assertIn("No Graph Neural Network (GNN)", draft)
            self.assertIn("Không dùng GNN", draft)
            self.assertIn("489/8401", draft)

            # Refuses to overwrite existing output directory files
            with self.assertRaises(FileExistsError):
                generate_s1_paper_assets(
                    retrieval_metrics_path=metrics_path,
                    ablation_csv_path=ablation_path,
                    out_dir=out_dir,
                    overlength_json_path=overlength_path,
                    commit=COMMIT,
                    skip_figures=True,
                )

    def test_refuses_test_split_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            metrics_path, ablation_path, _ = _write_sample_inputs(tmp_dir, split="test")
            out_dir = tmp_dir / "paper_assets_blocked"

            with self.assertRaises(ValueError):
                generate_s1_paper_assets(
                    retrieval_metrics_path=metrics_path,
                    ablation_csv_path=ablation_path,
                    out_dir=out_dir,
                    commit=COMMIT,
                    skip_figures=True,
                )

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") is not None,
        "matplotlib is required",
    )
    def test_renders_png_and_pdf_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            metrics_path, ablation_path, _ = _write_sample_inputs(tmp_dir)
            out_dir = tmp_dir / "paper_assets_fig"

            meta = generate_s1_paper_assets(
                retrieval_metrics_path=metrics_path,
                ablation_csv_path=ablation_path,
                out_dir=out_dir,
                commit=COMMIT,
                skip_figures=False,
            )

            png = out_dir / "fig_s1_ablation_steiner_topk.png"
            pdf = out_dir / "fig_s1_ablation_steiner_topk.pdf"
            self.assertTrue(png.is_file())
            self.assertTrue(pdf.is_file())
            self.assertGreater(png.stat().st_size, 1000)
            self.assertGreater(pdf.stat().st_size, 1000)
            self.assertIn("figure_ablation_png", meta["outputs"])
            self.assertIn("figure_ablation_pdf", meta["outputs"])


if __name__ == "__main__":
    unittest.main()
