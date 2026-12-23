"""
Generate S1.5/S1.6 publication-ready tables (Markdown & LaTeX), figures (PNG, PDF, TeX),
and grounding section draft (including all documented limitations) strictly from
measured cal-A and train artifacts. Never reads or reports BIRD-dev (test) metrics,
and refuses to overwrite existing output files.
"""

import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.training.runtime import dataset_fingerprint


DRIVE_PREFIX = "/content/drive/MyDrive/Text2SQL_Colab/"

# Verified literature reference:
# Piao, Lee, & Park (2026), Findings of EACL 2026, pp. 3593-3608
# DOI: 10.18653/v1/2026.findings-eacl.186 | arXiv:2510.09014v2
LITE_SQL_REF_TPR25_PCT = 95.23
LITE_SQL_REF_SLR_PCT = 82.31
LITE_SQL_REF_FPR_PCT = 80.28
LITE_SQL_REF_SPLIT = "subsampled-BIRD (n=147)"


def _rel_path(path_str: str) -> str:
    s = str(path_str)
    if s.startswith(DRIVE_PREFIX):
        return s[len(DRIVE_PREFIX) :]
    return s


def _tex_escape(text: str) -> str:
    return str(text).replace("_", "\\_")


def _detect_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return ""


def _write_lf_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


def _read_ablation_csv(path: Path) -> list:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    parsed = []
    for r in rows:
        parsed.append(
            {
                "method": r["method"],
                "k": int(r["k"]),
                "n": int(r["n"]),
                "table_recall": float(r["table_recall"]),
                "table_precision": float(r["table_precision"]),
                "column_recall": float(r["column_recall"]),
                "column_precision": float(r["column_precision"]),
                "tpr_at_25": float(r["tpr_at_25"]),
                "join_connected_rate": float(r["join_connected_rate"]),
                "mean_s_prime_cols": float(r["mean_s_prime_cols"]),
            }
        )
    return parsed


def _pct(val: float) -> str:
    return f"{val * 100.0:.2f}%"


def _pct_tex(val: float) -> str:
    return f"{val * 100.0:.2f}\\%"


def _delta_pct(a: float, b: float) -> str:
    diff = (a - b) * 100.0
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.2f} pp"


def _delta_num(a: float, b: float) -> str:
    diff = a - b
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.2f}"


def _build_retrieval_tables(
    metrics: dict,
    run_id: str,
    provenance_label: str,
    litesql_page_note: str = "Table 3, Sec. 5.3",
) -> tuple:
    split = str(metrics.get("split", ""))
    if split.lower() == "test":
        raise ValueError("Refusing to include test (BIRD-dev) metrics in paper assets")

    n = int(metrics["n"])
    seed = int(metrics["seed"])
    temp = float(metrics["temperature"])
    metrics_commit = str(metrics["commit"])
    split_tex = "cal-A" if split == "cal_a" else _tex_escape(split)

    md = "\n".join(
        [
            "# Table 1: Schema Grounding Retrieval Performance on cal-A",
            "",
            f"- Source run: `{run_id}` | split: `cal-A` (`{split}`, n={n}) | seed={seed} | temperature={temp} | metrics commit=`{metrics_commit}` | assets generator: `{provenance_label}`",
            "- Note: Our column retriever adopts the LitE-SQL HN-SupCon formulation (Piao et al., 2026; cited as baseline, not a new contribution); the Node-Weighted Steiner Tree (NWST) is our structural addition.",
            "- Metric note: `S' tables connected` measures whether the tables selected in $S'$ form a single connected component via $S'$ foreign-key edges (not gold-SQL join connectivity).",
            "",
            "| System / Variant | Split (n) | Table Recall | Table Prec. | Col Recall | Col Prec. | TPR@25 | S' tables connected | Mean $|S'|$ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| LitE-SQL 0.6B (Piao et al., 2026)* | {LITE_SQL_REF_SPLIT} | — | — | — | — | {LITE_SQL_REF_TPR25_PCT:.2f}% | — | — |",
            (
                f"| **Ours (R1 HN-SupCon + NWST)** | cal-A ({n}) | "
                f"{_pct(metrics['table_recall'])} | {_pct(metrics['table_precision'])} | "
                f"{_pct(metrics['column_recall'])} | {_pct(metrics['column_precision'])} | "
                f"{_pct(metrics['tpr_at_25'])} | {_pct(metrics['join_connected_rate'])} | "
                f"{metrics['mean_s_prime_cols']:.2f} |"
            ),
            "",
            (
                "*Reference only (different split): Piao, Lee, & Park (2026), \"LitE-SQL: A Lightweight and Efficient Text-to-SQL "
                "Framework with Vector-based Schema Linking and Execution-Guided Self-Correction\", Findings of EACL 2026, pp. 3593–3608 "
                f"(DOI: `10.18653/v1/2026.findings-eacl.186`; `arXiv:2510.09014v2`), {litesql_page_note} "
                f"(subsampled-BIRD, 10% per DB, n=147, k=25: TPR={LITE_SQL_REF_TPR25_PCT:.2f}%, SLR={LITE_SQL_REF_SLR_PCT:.2f}%, "
                f"FPR={LITE_SQL_REF_FPR_PCT:.2f}%). Mean $|S'|$ is not reported in Table 3 (marked \"—\")."
            ),
            "",
        ]
    )

    tex = "\n".join(
        [
            "% Auto-generated by scripts/make_s1_paper_assets.py",
            f"% run_id={run_id}, split={split}, n={n}, seed={seed}, temp={temp}, metrics_commit={metrics_commit}",
            f"% assets_generator={provenance_label}",
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            (
                f"\\caption{{Schema grounding retrieval metrics on \\texttt{{{split_tex}}} ($n={n}$, seed={seed}, $\\tau={temp}$). "
                f"$^\\dagger$LitE-SQL 0.6B TPR@25 ($95.23\\%$, SLR $82.31\\%$, subsampled-BIRD, $n=147$, $k=25$) is taken from "
                f"{_tex_escape(litesql_page_note)} strictly as a reference on a different split; mean $|S'|$ is not reported. "
                "$S'$ tables conn. measures whether selected tables in $S'$ form one connected component via $S'$ foreign-key edges (not gold-SQL joins).}"
            ),
            "\\label{tab:s1-retrieval-cal-a}",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\resizebox{\\linewidth}{!}{%",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "Method & Table R & Table P & Col R & Col P & TPR@25 & $S'$ tables conn. & Mean $|S'|$ \\\\",
            "\\midrule",
            f"LitE-SQL 0.6B~\\citep{{piao2026litesql}}$^\\dagger$ & -- & -- & -- & -- & {LITE_SQL_REF_TPR25_PCT:.2f}\\% & -- & -- \\\\",
            (
                f"Ours (LitE-SQL + NWST) & {_pct_tex(metrics['table_recall'])} & {_pct_tex(metrics['table_precision'])} & "
                f"{_pct_tex(metrics['column_recall'])} & {_pct_tex(metrics['column_precision'])} & "
                f"{_pct_tex(metrics['tpr_at_25'])} & {_pct_tex(metrics['join_connected_rate'])} & "
                f"{metrics['mean_s_prime_cols']:.2f} \\\\"
            ),
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
            "",
        ]
    )
    return md, tex


def _build_ablation_tables(
    ablation_rows: list,
    run_id: str,
    csv_source_commit: str,
    provenance_label: str,
) -> tuple:
    by_key = {(r["method"], r["k"]): r for r in ablation_rows}
    if ("steiner_tree", 25) not in by_key or ("top_k", 25) not in by_key:
        raise ValueError("ablation CSV must contain both steiner_tree and top_k at k=25")

    st = by_key[("steiner_tree", 25)]
    tk = by_key[("top_k", 25)]
    if st["n"] != tk["n"]:
        raise ValueError(f"Mismatched n in ablation: steiner_tree={st['n']} vs top_k={tk['n']}")
    n = st["n"]

    md = "\n".join(
        [
            "# Table 2: Ablation Study — Node-Weighted Steiner Tree vs. Top-K Alone (cal-A)",
            "",
            f"- Source run: `{run_id}` | split: `cal-A` (n={n}) | same retriever (`k=25`)",
            f"- Provenance: source CSV commit=`{csv_source_commit}`; assets generator: `{provenance_label}`",
            "- Metric note: `S' tables connected` measures whether selected tables in $S'$ form a single connected component via $S'$ foreign-key edges (not gold-SQL join connectivity).",
            "",
            "| Method | k | n | Table Recall | Table Prec. | Col Recall | Col Prec. | TPR@25 | S' tables connected | Mean $|S'|$ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| Top-K Only (k=25) | {tk['k']} | {tk['n']} | "
                f"{_pct(tk['table_recall'])} | {_pct(tk['table_precision'])} | "
                f"{_pct(tk['column_recall'])} | {_pct(tk['column_precision'])} | "
                f"{_pct(tk['tpr_at_25'])} | {_pct(tk['join_connected_rate'])} | "
                f"{tk['mean_s_prime_cols']:.2f} |"
            ),
            (
                f"| **Steiner Tree (NWST, Ours)** | {st['k']} | {st['n']} | "
                f"{_pct(st['table_recall'])} | {_pct(st['table_precision'])} | "
                f"{_pct(st['column_recall'])} | {_pct(st['column_precision'])} | "
                f"{_pct(st['tpr_at_25'])} | {_pct(st['join_connected_rate'])} | "
                f"{st['mean_s_prime_cols']:.2f} |"
            ),
            (
                f"| $\\Delta$ (Steiner $-$ Top-K) | — | — | "
                f"{_delta_pct(st['table_recall'], tk['table_recall'])} | {_delta_pct(st['table_precision'], tk['table_precision'])} | "
                f"{_delta_pct(st['column_recall'], tk['column_recall'])} | {_delta_pct(st['column_precision'], tk['column_precision'])} | "
                f"{_delta_pct(st['tpr_at_25'], tk['tpr_at_25'])} | {_delta_pct(st['join_connected_rate'], tk['join_connected_rate'])} | "
                f"{_delta_num(st['mean_s_prime_cols'], tk['mean_s_prime_cols'])} |"
            ),
            "",
        ]
    )

    csv_short = csv_source_commit[:7] if len(csv_source_commit) == 40 else csv_source_commit
    tex = "\n".join(
        [
            "% Auto-generated by scripts/make_s1_paper_assets.py",
            f"% run_id={run_id}, split=cal-A, n={n}, k=25, source_csv_commit={csv_source_commit}",
            f"% assets_generator={provenance_label}",
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            (
                f"\\caption{{Ablation comparing Node-Weighted Steiner Tree (NWST) against Top-$k$ retrieval alone on \\texttt{{cal-A}} "
                f"($n={n}$, $k=25$, identical retriever; source CSV from \\texttt{{{_tex_escape(csv_short)}}}; "
                f"assets generator: \\texttt{{{_tex_escape(provenance_label)}}}). "
                "$S'$ tables conn. measures connectivity among tables selected in $S'$ (not gold-SQL joins).}"
            ),
            "\\label{tab:s1-ablation-steiner-topk}",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\resizebox{\\linewidth}{!}{%",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "Method & Table R & Table P & Col R & Col P & TPR@25 & $S'$ tables conn. & Mean $|S'|$ \\\\",
            "\\midrule",
            (
                f"Top-$k$ Only ($k=25$) & {_pct_tex(tk['table_recall'])} & {_pct_tex(tk['table_precision'])} & "
                f"{_pct_tex(tk['column_recall'])} & {_pct_tex(tk['column_precision'])} & "
                f"{_pct_tex(tk['tpr_at_25'])} & {_pct_tex(tk['join_connected_rate'])} & "
                f"{tk['mean_s_prime_cols']:.2f} \\\\"
            ),
            (
                f"Steiner Tree (Ours, $k=25$) & {_pct_tex(st['table_recall'])} & {_pct_tex(st['table_precision'])} & "
                f"{_pct_tex(st['column_recall'])} & {_pct_tex(st['column_precision'])} & "
                f"{_pct_tex(st['tpr_at_25'])} & {_pct_tex(st['join_connected_rate'])} & "
                f"{st['mean_s_prime_cols']:.2f} \\\\"
            ),
            "\\midrule",
            (
                f"$\\Delta$ (Steiner $-$ Top-$k$) & {_delta_pct(st['table_recall'], tk['table_recall'])} & "
                f"{_delta_pct(st['table_precision'], tk['table_precision'])} & "
                f"{_delta_pct(st['column_recall'], tk['column_recall'])} & "
                f"{_delta_pct(st['column_precision'], tk['column_precision'])} & "
                f"{_delta_pct(st['tpr_at_25'], tk['tpr_at_25'])} & "
                f"{_delta_pct(st['join_connected_rate'], tk['join_connected_rate'])} & "
                f"{_delta_num(st['mean_s_prime_cols'], tk['mean_s_prime_cols'])} \\\\"
            ),
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
            "",
        ]
    )
    return md, tex, st, tk


def _render_ablation_figure(st: dict, tk: dict, out_png: Path, out_pdf: Path) -> None:
    if out_png.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_png}")
    if out_pdf.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_pdf}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_specs = [
        ("Table\nRecall", "table_recall"),
        ("Table\nPrec.", "table_precision"),
        ("Col\nRecall", "column_recall"),
        ("Col\nPrec.", "column_precision"),
        ("TPR@25", "tpr_at_25"),
        ("S' tables\nconnected", "join_connected_rate"),
    ]
    labels = [m[0] for m in metric_specs]
    tk_vals = [tk[m[1]] * 100.0 for m in metric_specs]
    st_vals = [st[m[1]] * 100.0 for m in metric_specs]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.6, 4.6), gridspec_kw={"width_ratios": [2.45, 1.0]}
    )

    x = list(range(len(labels)))
    width = 0.36
    bars_tk = ax1.bar(
        [i - width / 2 for i in x],
        tk_vals,
        width=width,
        label="Top-K Only (k=25)",
        color="#64748b",
        edgecolor="#334155",
        linewidth=0.7,
    )
    bars_st = ax1.bar(
        [i + width / 2 for i in x],
        st_vals,
        width=width,
        label="Steiner Tree (Ours, k=25)",
        color="#2563eb",
        edgecolor="#1e3a8a",
        linewidth=0.7,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Score (%)", fontsize=10)
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title(
        f"(a) Retrieval & S' Connectivity on cal-A (n={st['n']})",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)

    for bars in (bars_tk, bars_st):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # Panel (b): Mean |S'| size comparison
    size_labels = ["Top-K\n(k=25)", "Steiner\n(k=25)"]
    size_vals = [tk["mean_s_prime_cols"], st["mean_s_prime_cols"]]
    bars_sz = ax2.bar(
        size_labels,
        size_vals,
        width=0.48,
        color=["#64748b", "#2563eb"],
        edgecolor=["#334155", "#1e3a8a"],
        linewidth=0.7,
    )
    max_sz = max(size_vals) if size_vals else 30.0
    ax2.set_ylim(0, max_sz * 1.25)
    ax2.set_ylabel("Mean Columns |S'|", fontsize=10)
    ax2.set_title("(b) Compactness |S'|", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)

    for bar in bars_sz:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Place legend cleanly above both panels so it never overlaps bar value labels
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=True,
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def _build_figure_tex(
    st: dict,
    run_id: str,
    csv_source_commit: str,
    provenance_label: str,
) -> str:
    return "\n".join(
        [
            "% Auto-generated by scripts/make_s1_paper_assets.py",
            f"% run_id={run_id}, split=cal-A, n={st['n']}, source_csv_commit={csv_source_commit}",
            f"% assets_generator={provenance_label}",
            "\\begin{figure}[t]",
            "\\centering",
            "\\includegraphics[width=\\linewidth]{fig_s1_ablation_steiner_topk.pdf}",
            (
                f"\\caption{{Comparison of Node-Weighted Steiner Tree (NWST) versus Top-$k$ retrieval alone on \\texttt{{cal-A}} "
                f"($n={st['n']}$, $k=25$, identical retriever): (a) table/column recall, precision, TPR@25, and $S'$ tables connected "
                "(connectivity among tables selected in $S'$, not gold-SQL joins); (b) mean compact schema size $|S'|$.}"
            ),
            "\\label{fig:s1-ablation-steiner-topk}",
            "\\end{figure}",
            "",
        ]
    )


def _build_section_draft(
    metrics: dict,
    st: dict,
    tk: dict,
    run_id: str,
    csv_source_commit: str,
    provenance_label: str,
    overlength: dict = None,
    litesql_page_note: str = "Table 3, Sec. 5.3",
) -> str:
    n = int(metrics["n"])
    seed = int(metrics["seed"])
    temp = float(metrics["temperature"])
    metrics_commit = str(metrics["commit"])

    overlength_en = ""
    overlength_vi = ""
    if overlength:
        ol_n = overlength["n"]
        ol_drop = overlength["n_dropped_overlength"]
        ol_rate = overlength["overlength_rate"] * 100.0
        ol_max = overlength["max_length"]
        ol_tok = overlength.get("tokenizer_id", "Qwen/Qwen2.5-Coder-3B-Instruct")
        ol_rev = overlength.get("tokenizer_revision", "pinned-revision")
        overlength_en = (
            f"\n**Prompt-Length Diagnostic on Training Split.** Replacing full schemas with $S'$ "
            f"leaves {ol_drop}/{ol_n} ({ol_rate:.2f}%) training examples exceeding `max_length={ol_max}` "
            f"under prompt format `v2` (`{ol_tok}`, revision `{ol_rev}`). This count has not yet undergone "
            "independent QA verification.\n"
        )
        overlength_vi = (
            f"\n- **Đo độ dài prompt trên `train`**: Khi thay full schema bằng $S'$, còn "
            f"**{ol_drop}/{ol_n} ({ol_rate:.2f}%)** mẫu vượt `max_length={ol_max}` với `prompt_format=v2` "
            f"(tokenizer `{ol_tok}`, revision `{ol_rev}`; lưu ý con số này chưa được kiểm độc lập).\n"
        )
        lim5_en = (
            f"5. **Unverified Overlength Count.** The reported training overlength count (`{ol_drop}/{ol_n}` examples "
            f"exceeding `max_length={ol_max}` under $S'$) has not yet been independently re-verified by QA."
        )
        lim5_vi = (
            f"- **Con số overlength chưa được kiểm**: Số lượng câu `train` vượt `max_length={ol_max}` khi dùng $S'$ "
            f"(`{ol_drop}/{ol_n}`) là kết quả tự đo, chưa qua kiểm tra độc lập."
        )
    else:
        lim5_en = (
            "5. **Unverified Overlength Count.** Training overlength counts under $S'$ (when reported from "
            "`--overlength_json`) have not yet been independently re-verified by QA."
        )
        lim5_vi = (
            "- **Con số overlength chưa được kiểm**: Số lượng câu `train` vượt `max_length` khi dùng $S'$ "
            "(đọc từ `--overlength_json` khi có) chưa qua kiểm tra độc lập."
        )

    return "\n".join(
        [
            "# S1.6 Paper Draft — Agent 1 (Schema Grounding) & Limitations",
            "",
            f"- Traceability: `run_id={run_id}`, `split=cal-A` (`n={n}`, `seed={seed}`, `temperature={temp}`)",
            f"- Provenance: retrieval metrics commit=`{metrics_commit}`; ablation CSV commit=`{csv_source_commit}`; assets generator: `{provenance_label}`",
            "- Scope guarantee: Only `cal-A` (and `train` prompt-length diagnostics) are reported; BIRD-dev (`test`) metrics are excluded.",
            "",
            "## 1. English Draft (for Paper)",
            "",
            "### Schema Grounding (Agent 1)",
            (
                "To keep prompt length compact for 3B-scale SQL generators while preserving multi-hop JOIN paths, "
                "Agent 1 decomposes schema grounding into dense column retrieval followed by structural graph completion. "
                "For column retrieval, we adopt the **LitE-SQL** formulation \\citep{piao2026litesql} (Qwen3-Embedding-0.6B fine-tuned with "
                f"Hard-Negative Supervised Contrastive loss, HN-SupCon; temperature $\\tau={temp}$ vs. $0.07$ in LitE-SQL) "
                "as our retrieval baseline rather than a novel retrieval objective. Given the Top-$k$ ($k=25$) candidate columns, "
                "our structural addition is a **Node-Weighted Steiner Tree (NWST)** approximation over the database's "
                "PK--FK schema graph, which restores intermediate bridge tables and required foreign-key columns."
            ),
            "",
            "### Retrieval and Ablation Findings on `cal-A`",
            (
                f"On the frozen calibration split `cal-A` ($n={n}$, `run_id={run_id}`, seed={seed}), our grounding pipeline achieves "
                f"{_pct(metrics['table_recall'])} table recall ({_pct(metrics['table_precision'])} precision), "
                f"{_pct(metrics['column_recall'])} column recall ({_pct(metrics['column_precision'])} precision), "
                f"and {_pct(metrics['tpr_at_25'])} retriever TPR@25 with an average compact schema size of "
                f"$|S'|={metrics['mean_s_prime_cols']:.2f}$ columns (Table~\\ref{{tab:s1-retrieval-cal-a}}; for reference only, "
                f"LitE-SQL 0.6B reports {LITE_SQL_REF_TPR25_PCT:.2f}% TPR and {LITE_SQL_REF_SLR_PCT:.2f}% SLR on subsampled-BIRD, $n=147$, "
                f"in {litesql_page_note} of \\citealt{{piao2026litesql}}). "
                f"In a controlled ablation with the identical retriever on `cal-A` ($n={st['n']}$, $k=25$; Table~\\ref{{tab:s1-ablation-steiner-topk}}, "
                f"Figure~\\ref{{fig:s1-ablation-steiner-topk}}), adding NWST over Top-$k$ alone changes $S'$ table connectivity from "
                f"{_pct(tk['join_connected_rate'])} to {_pct(st['join_connected_rate'])} "
                f"({_delta_pct(st['join_connected_rate'], tk['join_connected_rate'])}), table recall from "
                f"{_pct(tk['table_recall'])} to {_pct(st['table_recall'])} "
                f"({_delta_pct(st['table_recall'], tk['table_recall'])}), and column recall from "
                f"{_pct(tk['column_recall'])} to {_pct(st['column_recall'])} "
                f"({_delta_pct(st['column_recall'], tk['column_recall'])}), at a schema-size overhead of "
                f"{_delta_num(st['mean_s_prime_cols'], tk['mean_s_prime_cols'])} columns "
                f"({tk['mean_s_prime_cols']:.2f} $\\rightarrow$ {st['mean_s_prime_cols']:.2f})."
            ),
            overlength_en.strip(),
            "",
            "### Limitations (Agent 1 Grounding)",
            (
                "1. **No Graph Neural Network (GNN).** Agent 1 does not employ a GNN (e.g., a Relation-Aware Heterogeneous GNN) "
                "to propagate structural context before retrieval. Column cards are scored independently by the dense encoder, "
                "and connectivity is enforced strictly post-hoc via static NWST solving on the SQLite PK--FK graph; databases "
                "lacking explicit foreign-key declarations remain disconnected.\n"
                "2. **S' Table Connectivity Scope.** Our reported `S' tables connected` rate measures whether the tables selected in $S'$ "
                "form a single connected component via $S'$'s foreign-key edges; it does **not** verify whether the gold SQL's "
                "specific join path is connected or preserved.\n"
                "3. **Single Experimental Configuration & No Confidence Intervals.** Grounding results are measured for a single "
                "random seed (seed=42), a single cutoff ($k=25$), and a single contrastive temperature ($\\tau=0.05$), without "
                "multi-seed variance estimates or confidence intervals.\n"
                "4. **In-Sample Training Split Metrics.** Any $S'$ statistics computed on the `train` split are in-sample because "
                "the dense retriever was fine-tuned on `train`, and therefore cannot be interpreted as generalization performance.\n"
                + lim5_en
            ),
            "",
            "## 2. Verified BibTeX Entry (CrossRef + arXiv)",
            "```bibtex",
            "@inproceedings{piao2026litesql,",
            "  title     = {LitE-SQL: A Lightweight and Efficient Text-to-SQL Framework with Vector-based Schema Linking and Execution-Guided Self-Correction},",
            "  author    = {Piao, Shengmin and Lee, Jieun and Park, Sanghyun},",
            "  booktitle = {Findings of the Association for Computational Linguistics: EACL 2026},",
            "  pages     = {3593--3608},",
            "  year      = {2026},",
            "  doi       = {10.18653/v1/2026.findings-eacl.186},",
            "  eprint    = {2510.09014},",
            "  archivePrefix = {arXiv},",
            "}",
            "```",
            "",
            "## 3. Tóm tắt hạn chế tiếng Việt (bàn giao cho S7)",
            "",
            "- **Không dùng GNN**: Agent 1 chỉ kết hợp bộ nhúng cột độc lập (LitE-SQL HN-SupCon) với giải xấp xỉ cây Steiner tĩnh hậu xử lý trên đồ thị PK–FK, chưa dùng Graph Neural Network để truyền thông điệp cấu trúc trước khi xếp hạng cột.",
            "- **Phạm vi chỉ số S' tables connected**: Chỉ số này đo *các bảng trong $S'$ có nối được với nhau thành một thành phần liên thông qua cạnh khóa ngoại hay không*, **không** đo độ liên thông riêng của đường nối trong câu SQL đáp án (gold).",
            "- **Cấu hình đơn lẻ & thiếu khoảng tin cậy**: Kết quả mới đo trên 1 seed (`seed=42`), 1 giá trị $k$ (`k=25`) và 1 nhiệt độ (`temperature=0.05`), chưa có khoảng tin cậy (confidence intervals) hay đánh giá độ lệch nhiều lần chạy.",
            "- **Số liệu $S'$ trên `train` là in-sample**: Retriever được huấn luyện trên `train`, nên mọi chỉ số $S'$ trên `train` mang tính nội mẫu (in-sample), không đại diện cho khả năng tổng quát hóa.",
            lim5_vi,
            overlength_vi.strip(),
            "",
        ]
    )


def generate_s1_paper_assets(
    retrieval_metrics_path,
    ablation_csv_path,
    out_dir,
    run_id="m1-grounding-seed42-r2",
    overlength_json_path=None,
    retriever_checkpoint="runs/m1-grounding-seed42-r2/train/grounding/final",
    commit="",
    litesql_page_note="Table 3, Sec. 5.3",
    skip_figures=False,
) -> dict:
    """Generate S1.5/S1.6 tables, figures, section draft, and metadata without overwriting."""
    metrics_file = Path(retrieval_metrics_path)
    ablation_file = Path(ablation_csv_path)
    ablation_meta_file = ablation_file.with_suffix(".meta.json")
    out_root = Path(out_dir)

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    ablation_rows = _read_ablation_csv(ablation_file)

    if ablation_meta_file.is_file():
        csv_meta = json.loads(ablation_meta_file.read_text(encoding="utf-8"))
        csv_source_commit = str(csv_meta.get("commit", "")).strip() or "unknown"
    else:
        csv_source_commit = "unknown"

    overlength = None
    overlength_file = None
    if overlength_json_path:
        overlength_file = Path(overlength_json_path)
        overlength = json.loads(overlength_file.read_text(encoding="utf-8"))

    assets_commit = str(commit).strip() or _detect_git_commit() or str(metrics.get("commit", "")).strip()
    script_sha256 = dataset_fingerprint(Path(__file__).resolve())
    assets_short = assets_commit[:7] if assets_commit else "unknown"
    provenance_label = f"{assets_short} + script hand-in sha256 {script_sha256}"

    ret_md, ret_tex = _build_retrieval_tables(
        metrics=metrics,
        run_id=run_id,
        provenance_label=provenance_label,
        litesql_page_note=litesql_page_note,
    )
    abl_md, abl_tex, st, tk = _build_ablation_tables(
        ablation_rows=ablation_rows,
        run_id=run_id,
        csv_source_commit=csv_source_commit,
        provenance_label=provenance_label,
    )
    fig_tex = _build_figure_tex(
        st=st,
        run_id=run_id,
        csv_source_commit=csv_source_commit,
        provenance_label=provenance_label,
    )
    draft_md = _build_section_draft(
        metrics=metrics,
        st=st,
        tk=tk,
        run_id=run_id,
        csv_source_commit=csv_source_commit,
        provenance_label=provenance_label,
        overlength=overlength,
        litesql_page_note=litesql_page_note,
    )

    out_files = {
        "table_retrieval_md": out_root / "table_s1_retrieval_cal_a.md",
        "table_retrieval_tex": out_root / "table_s1_retrieval_cal_a.tex",
        "table_ablation_md": out_root / "table_s1_ablation_steiner_topk.md",
        "table_ablation_tex": out_root / "table_s1_ablation_steiner_topk.tex",
        "figure_ablation_tex": out_root / "fig_s1_ablation_steiner_topk.tex",
        "section_draft_md": out_root / "section_s1_grounding_draft.md",
        "meta_json": out_root / "paper_assets.meta.json",
    }
    if not skip_figures:
        out_files["figure_ablation_png"] = out_root / "fig_s1_ablation_steiner_topk.png"
        out_files["figure_ablation_pdf"] = out_root / "fig_s1_ablation_steiner_topk.pdf"

    # Pre-check every output file before writing anything (never overwrite)
    for path in out_files.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    _write_lf_text_new(out_files["table_retrieval_md"], ret_md)
    _write_lf_text_new(out_files["table_retrieval_tex"], ret_tex)
    _write_lf_text_new(out_files["table_ablation_md"], abl_md)
    _write_lf_text_new(out_files["table_ablation_tex"], abl_tex)
    _write_lf_text_new(out_files["figure_ablation_tex"], fig_tex)
    _write_lf_text_new(out_files["section_draft_md"], draft_md)

    if not skip_figures:
        _render_ablation_figure(
            st=st,
            tk=tk,
            out_png=out_files["figure_ablation_png"],
            out_pdf=out_files["figure_ablation_pdf"],
        )

    inputs_meta = {
        "retrieval_metrics": {
            "path": _rel_path(str(metrics_file)),
            "sha256": dataset_fingerprint(metrics_file),
        },
        "ablation_csv": {
            "path": _rel_path(str(ablation_file)),
            "sha256": dataset_fingerprint(ablation_file),
        },
    }
    if overlength_file is not None:
        inputs_meta["overlength_json"] = {
            "path": _rel_path(str(overlength_file)),
            "sha256": dataset_fingerprint(overlength_file),
        }

    outputs_meta = {
        key: {
            "file": path.name,
            "sha256": dataset_fingerprint(path),
        }
        for key, path in out_files.items()
        if key != "meta_json"
    }

    meta = {
        "task": "S1.6",
        "run_id": run_id,
        "commit": assets_commit,
        "script_sha256": script_sha256,
        "assets_generator_provenance": provenance_label,
        "ablation_source_commit": csv_source_commit,
        "retriever_checkpoint": _rel_path(retriever_checkpoint),
        "no_test_split_metrics": True,
        "limitations_documented": [
            "no_gnn",
            "join_connectivity_s_prime_not_gold",
            "single_seed_k_temperature_no_ci",
            "train_s_prime_in_sample",
            "overlength_count_unverified",
        ],
        "inputs": inputs_meta,
        "outputs": outputs_meta,
        "command": "python " + " ".join(shlex.quote(a) for a in sys.argv),
    }
    if overlength is not None:
        meta["overlength_provenance"] = {
            "tokenizer_id": overlength.get("tokenizer_id"),
            "tokenizer_revision": overlength.get("tokenizer_revision"),
            "max_length": overlength.get("max_length"),
            "prompt_format": overlength.get("prompt_format", "v2"),
            "n": overlength.get("n"),
            "n_dropped_overlength": overlength.get("n_dropped_overlength"),
        }

    _write_lf_text_new(
        out_files["meta_json"],
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
    )
    return meta


def main():
    parser = argparse.ArgumentParser(
        description="Generate S1.5/S1.6 paper tables, figures, and grounding section draft."
    )
    parser.add_argument("--retrieval_metrics", required=True)
    parser.add_argument("--ablation_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--run_id", default="m1-grounding-seed42-r2")
    parser.add_argument("--overlength_json", default=None)
    parser.add_argument(
        "--retriever_checkpoint",
        default="runs/m1-grounding-seed42-r2/train/grounding/final",
    )
    parser.add_argument("--commit", default="")
    parser.add_argument("--litesql_page_note", default="Table 3, Sec. 5.3")
    parser.add_argument("--skip_figures", action="store_true")
    args = parser.parse_args()

    meta = generate_s1_paper_assets(
        retrieval_metrics_path=args.retrieval_metrics,
        ablation_csv_path=args.ablation_csv,
        out_dir=args.out_dir,
        run_id=args.run_id,
        overlength_json_path=args.overlength_json,
        retriever_checkpoint=args.retriever_checkpoint,
        commit=args.commit,
        litesql_page_note=args.litesql_page_note,
        skip_figures=args.skip_figures,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
