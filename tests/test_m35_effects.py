"""T112: main and pair effects of the 16 runs of M35."""
import contextlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import m35_effects as m35
from scripts.colab import run_screen as rs
from tests.test_screens import PINS

# Made-up scores. Sums of 8 runs, by hand (all 16: 6,156):
#   cosine  with 1,600 + 1,568 = 3,168, without 2,988: (3,168 - 2,988) / 8 = 22.5
#   chat    with 1,600 + 1,508 = 3,108, without 3,048: 7.5
#   schema  with 3,154, without 3,002: 19
#   len3072 with 3,142, without 3,014: 16
#   trace   with 3,072, without 3,084: -1.5
SCORES = {
    "m35-schema": 370, "m35-trace": 340, "m35-len3072": 380, "m35-schema-len3072-trace": 390,
    "m35-cosine-chat-schema": 400, "m35-cosine-chat-trace": 384, "m35-cosine-chat-len3072": 396,
    "m35-cosine-chat-schema-len3072-trace": 420,
    "m35-cosine": 376, "m35-cosine-schema-trace": 398, "m35-cosine-schema-len3072": 406, "m35-cosine-len3072-trace": 388,
    "m35-chat": 366, "m35-chat-schema-trace": 380, "m35-chat-schema-len3072": 390, "m35-chat-len3072-trace": 372}


class TestEffects(unittest.TestCase):
    def test_hand_computed_example(self):
        report = m35.effects(SCORES)
        self.assertEqual({a: item["effect"] for a, item in report["main_effects"].items()},
                         dict(cosine=22.5, chat=7.5, schema=19, len3072=16, trace=-1.5))
        self.assertEqual(report["selected"], ["cosine", "chat", "schema", "len3072"])
        pairs = report["pair_effects"]
        # Sums of 4 runs: both 1,588, schema only 1,566, trace only 1,484, neither 1,518: (22 - -34) / 4 = 14.
        self.assertEqual(pairs["schema x trace"]["effect"], 14)
        # Both 1,624, cosine only 1,544, schema only 1,530, neither 1,458: (80 - 72) / 4 = 2.
        self.assertEqual(pairs["cosine x schema"]["effect"], 2)
        # Controls 369, 364, 383: mean 372, squares 9 + 64 + 121 = 194, SD = sqrt(194 / 2) = 9.849.
        self.assertAlmostEqual(report["sd_of_controls"], math.sqrt(97))
        self.assertEqual({item["se"] for item in report["main_effects"].values()}, {math.sqrt(97) / 2})
        self.assertEqual({item["se"] for item in pairs.values() if isinstance(item, dict)}, {math.sqrt(97)})

    def test_cosine_and_chat_have_no_pair_effect(self):
        pairs = m35.effects(SCORES)["pair_effects"]
        self.assertEqual(len(pairs), 10)
        self.assertEqual([name for name, item in pairs.items() if not isinstance(item, dict)], ["cosine x chat"])
        self.assertRegex(pairs["cosine x chat"], "^not estimable")

    def test_planted_effects_come_back_and_a_seed_shift_cancels(self):
        main = dict(cosine=20, chat=-10, schema=6, len3072=0, trace=2)

        def scores(shift):
            out = {}
            for name, seed in rs.CELLS.items():
                factors = name.split("-")[1:]
                out[name] = 370 + sum(main[f] for f in factors) + 8 * ({"chat", "trace"} <= set(factors)) + shift * (seed == 44)
            return out
        plain, shifted = m35.effects(scores(0)), m35.effects(scores(37))
        self.assertEqual(plain, shifted)
        # A pair effect of 8 adds 8 x 1/2 to the two main effects: it holds in half of the runs of each.
        self.assertEqual({a: item["effect"] for a, item in plain["main_effects"].items()}, dict(main, chat=-6, trace=6))
        self.assertEqual({a: item["effect"] for a, item in plain["pair_effects"].items() if isinstance(item, dict) and item["effect"]},
                         {"chat x trace": 8})
        self.assertEqual(plain["selected"], ["cosine", "schema", "trace"])  # 0 is not above 0.

    def test_the_selection_uses_the_sign_only(self):
        flat = dict.fromkeys(rs.CELLS, 400)
        self.assertEqual(m35.effects(flat)["selected"], [])
        one_more = dict(flat, **{"m35-trace": 401})  # 1/8 above 0 for trace and below for the others, far inside one SE.
        self.assertEqual(m35.effects(one_more)["selected"], ["trace"])

    def test_missing_or_extra_scores_are_refused(self):
        with self.assertRaisesRegex(SystemExit, r"missing \['m35-trace'\], extra \[\]"):
            m35.effects({name: n for name, n in SCORES.items() if name != "m35-trace"})
        with self.assertRaisesRegex(SystemExit, r"extra \['m35-cosine-chat'\]"):
            m35.effects(dict(SCORES, **{"m35-cosine-chat": 1}))


class TestRuns(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        pins = patch.object(rs, "JOINT_DATA", PINS)
        pins.start()
        self.addCleanup(pins.stop)
        for name, correct in SCORES.items():
            seed = rs.CELLS[name]
            config, run_id = rs.screen_config(name, seed), rs.train_run_id(name, seed)
            results = rs.results_dir(name, config, self.root)
            results.mkdir(parents=True)
            (self.root / "runs" / run_id).mkdir()
            self.write(self.root / "runs" / run_id / "screen.json", rs.launch_record(name, config, dict(commit="c", code_hash="h")))
            self.write(results / "meta.json", dict(
                {key: config[key] for key in ("split", "seed", "prompt_format", "schema_mode", "max_prompt_length", "max_new_tokens", "torch")},
                commit="c", checkpoint=f"/content/drive/MyDrive/X/runs/{run_id}/train/sft_jepa_3b/checkpoint-{config['max_steps']}"))
            self.write(results / "metrics.json", dict(n=662, ex=100.0 * correct / 662))
            self.write(results / "cost.json", {})
            self.answers(results, [dict(question_id=f"q:{i}", ex=i < correct) for i in range(662)])
        (self.root / "runs" / "m3-m35-mem-seed42").mkdir()  # The memory check is no run of the design.

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def answers(self, results, rows):
        (results / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def results(self, name):
        return rs.results_dir(name, rs.screen_config(name, rs.CELLS[name]), self.root)

    def test_report_of_the_sixteen_runs(self):
        out = io.StringIO()
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        with patch.object(sys, "argv", ["m35_effects.py", "--drive-root", str(self.root)]), contextlib.redirect_stdout(out):
            m35.main()
        report = json.loads(out.getvalue())
        self.assertEqual(report["runs"], {f"{name}-seed{rs.CELLS[name]}": n for name, n in SCORES.items()})
        self.assertEqual({k: v for k, v in report.items() if k not in ("runs", "commit")}, m35.effects(SCORES))
        self.assertEqual(before, {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()})
        self.assertNotIn("confirm", out.getvalue().lower())
        for part in ("SD / 2", "independent runs", "not estimable", "by sign only", "4 runs with and 4 runs without"):
            self.assertIn(part, out.getvalue())

    def test_any_wrong_run_stops_the_script(self):
        name, other = "m35-chat-schema-trace", "m35-cosine"
        results, training = self.results(name), self.root / "runs" / rs.train_run_id(name, 44)
        meta, screen = [json.loads((folder / file).read_text()) for folder, file in ((results, "meta.json"), (training, "screen.json"))]
        rows = [json.loads(line) for line in (results / "predictions.jsonl").read_text().splitlines()]
        runs = self.root / "runs"
        cases = (
            ("folders missing .*m3-m35-chat-schema-trace-seed44", lambda: shutil.rmtree(training)),
            ("folders missing .*m5-eval-m35-chat-schema-trace-seed44", lambda: shutil.rmtree(results.parents[1])),
            (r"extra \['m3-m35-chat-schema-trace-seed43'\]", lambda: (runs / "m3-m35-chat-schema-trace-seed43").mkdir()),
            (r"extra \['m5-eval-m35-cosine-chat-seed44'\]", lambda: (runs / "m5-eval-m35-cosine-chat-seed44").mkdir()),
            ("is not finished", lambda: (results / "metrics.json").unlink()),
            ("is not finished", lambda: self.answers(results, rows[:-1])),
            ("is not finished", lambda: (results / "cost.json").write_text("{")),
            ("662 answers and 661 question ids", lambda: self.answers(results, [*rows[:-1], rows[0]])),
            ("661 answers", lambda: (self.answers(results, rows[1:]), self.write(results / "metrics.json", dict(n=661, ex=1)))),
            ("has no ex", lambda: self.answers(results, [dict(rows[0], ex=None), *rows[1:]])),
            ("does not hold the 381 correct", lambda: self.answers(results, [*rows[:-1], dict(rows[-1], ex=True)])),
            ("different questions", lambda: self.answers(results, [dict(rows[0], question_id="q:900"), *rows[1:]])),
            ("made with another seed", lambda: self.write(results / "meta.json", dict(meta, seed=43))),
            ("made with another max_new_tokens", lambda: self.write(results / "meta.json", dict(meta, max_new_tokens=256))),
            ("another commit", lambda: self.write(results / "meta.json", dict(meta, commit="d"))),
            ("another checkpoint", lambda: self.write(results / "meta.json", dict(meta, checkpoint=meta["checkpoint"][:-1]))),
            ("another screen.json", lambda: self.write(training / "screen.json", dict(screen, config=dict(screen["config"], lambda_jepa=0)))),
            ("another screen.json", lambda: self.write(training / "screen.json", dict(screen, screen=other))),
            ("another screen.json", lambda: (training / "screen.json").unlink()),
            ("different commits", lambda: (self.write(training / "screen.json", dict(screen, commit="d")),
                                           self.write(results / "meta.json", dict(meta, commit="d")))),
            ("different commits", lambda: self.write(training / "screen.json", dict(screen, code_hash="other"))),
        )
        saved = self.root / "saved"
        shutil.copytree(runs, saved)
        for message, change in cases:
            with self.subTest(message):
                change()
                with self.assertRaisesRegex(SystemExit, message):
                    m35.read_runs(self.root)
                shutil.rmtree(runs)
                shutil.copytree(saved, runs)
        m35.read_runs(self.root)

    def test_unpinned_files_stop_the_script(self):
        with patch.object(rs, "JOINT_DATA", {key: dict.fromkeys(values) for key, values in PINS.items()}), \
                self.assertRaisesRegex(SystemExit, "not pinned yet"):
            m35.read_runs(self.root)


if __name__ == "__main__":
    unittest.main()
