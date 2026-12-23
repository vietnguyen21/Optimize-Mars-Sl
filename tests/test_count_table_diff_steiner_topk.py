import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from scripts.count_table_diff_steiner_topk import count_table_diff_steiner_topk


COMMIT = "d2c46eeb9bca452ba586e480a6d6b512474bca19"


class TestCountTableDiffSteinerTopK(unittest.TestCase):
    def test_detects_bridge_table_difference_infers_split_and_refuses_export_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_dir = tmp_dir / "dbs"
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = db_dir / "shop_bridge.sqlite"

            conn = sqlite3.connect(db_path)
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("CREATE TABLE users (user_id INTEGER PRIMARY KEY, username TEXT);")
            conn.execute(
                "CREATE TABLE products (product_id INTEGER PRIMARY KEY, product_title TEXT);"
            )
            conn.execute(
                "CREATE TABLE orders ("
                "order_id INTEGER PRIMARY KEY, "
                "user_id INTEGER, "
                "product_id INTEGER, "
                "FOREIGN KEY (user_id) REFERENCES users(user_id), "
                "FOREIGN KEY (product_id) REFERENCES products(product_id)"
                ");"
            )
            conn.commit()
            conn.close()

            data_path = tmp_dir / "retrieval_dev.jsonl"
            rows = [
                {
                    "db_id": "shop_bridge",
                    "question": "Find username and product_title",
                    "evidence": "",
                },
                {
                    "db_id": "shop_bridge",
                    "question": "Find username",
                    "evidence": "",
                },
            ]
            data_path.write_text(
                "".join(json.dumps(r) + "\n" for r in rows),
                encoding="utf-8",
            )

            out_json = tmp_dir / "work" / "diff_summary.json"
            out_topk = tmp_dir / "work" / "s_prime_top_k.jsonl"
            res = count_table_diff_steiner_topk(
                data_path=data_path,
                db_dir=db_dir,
                out_json_path=out_json,
                retriever_checkpoint=None,
                commit=COMMIT,
                top_k=2,
                allow_lexical=True,
                out_topk_sprime_path=out_topk,
            )

            self.assertEqual(res["split"], "cal_a")
            self.assertEqual(res["n"], 2)
            self.assertEqual(res["n_table_set_diff"], 1)
            self.assertEqual(res["pct_table_set_diff"], 50.0)
            self.assertTrue(res["exceeds_10_percent"])
            self.assertEqual(res["diff_examples"][0]["added_by_steiner"], ["orders"])
            self.assertTrue(out_topk.is_file())
            self.assertNotIn(b"\r", out_json.read_bytes())
            self.assertNotIn(b"\r", out_topk.read_bytes())

            # Split inferred from explicit row field when present
            cal_b_path = tmp_dir / "cal_b.jsonl"
            cal_b_path.write_text(
                json.dumps(
                    {
                        "db_id": "shop_bridge",
                        "question": "Find username",
                        "evidence": "",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            res_b = count_table_diff_steiner_topk(
                data_path=cal_b_path,
                db_dir=db_dir,
                out_json_path=tmp_dir / "work" / "diff_cal_b.json",
                retriever_checkpoint=None,
                commit=COMMIT,
                top_k=2,
                allow_lexical=True,
            )
            self.assertEqual(res_b["split"], "cal_b")

            # Refuses to overwrite existing summary JSON
            with self.assertRaises(FileExistsError):
                count_table_diff_steiner_topk(
                    data_path=data_path,
                    db_dir=db_dir,
                    out_json_path=out_json,
                    retriever_checkpoint=None,
                    commit=COMMIT,
                    top_k=2,
                    allow_lexical=True,
                )

            # Refuses relative '..' paths resolving into export/ for BOTH out_topk and out_json
            work_dir = tmp_dir / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            rel_export_topk = work_dir / ".." / "export" / "s_prime_top_k.jsonl"
            with self.assertRaises(ValueError):
                count_table_diff_steiner_topk(
                    data_path=data_path,
                    db_dir=db_dir,
                    out_json_path=work_dir / "diff_2.json",
                    retriever_checkpoint=None,
                    commit=COMMIT,
                    top_k=2,
                    allow_lexical=True,
                    out_topk_sprime_path=rel_export_topk,
                )

            rel_export_json = work_dir / ".." / "export" / "diff.json"
            with self.assertRaises(ValueError):
                count_table_diff_steiner_topk(
                    data_path=data_path,
                    db_dir=db_dir,
                    out_json_path=rel_export_json,
                    retriever_checkpoint=None,
                    commit=COMMIT,
                    top_k=2,
                    allow_lexical=True,
                )

            # Also refuses relative path from current working directory into export/
            old_cwd = os.getcwd()
            try:
                os.chdir(work_dir)
                with self.assertRaises(ValueError):
                    count_table_diff_steiner_topk(
                        data_path=data_path,
                        db_dir=db_dir,
                        out_json_path=Path("../export/diff_cwd.json"),
                        retriever_checkpoint=None,
                        commit=COMMIT,
                        top_k=2,
                        allow_lexical=True,
                    )
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
