#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Per-context plots (row-index aligned) — filter BOTH CSVs by dataset first, then match by row index.

Implements your requests:
- Y label = "Utility diff", y-axis starts at 0
- Remove "random pick"
- "Picked by similar": black hollow circle markers + connecting line
  * Line connects points by ascending similarity (x-axis)
- "Always kvzip_0p7": pink filled circle
- Swap markers for "Always base" (X) and "Always duo_0p5" (square)
- Remove all horizontal jitter (exact similarity positions)

Usage:
  python3 plot_sim_vs_scorediff_per_context.py \
    --scores /path/to/scores.csv \
    --sims /path/to/sims.csv \
    --out-pdf results_per_context.pdf \
    [--alphas 0.1 1.0 10.0] \
    [--skip-datasets dureader vcsum multifieldqa_zh]
"""

import argparse
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ---------------------- Config ----------------------
QUESTIONS = [f"q{i}" for i in range(1, 9)]
DEFAULT_ALPHAS = [0.1, 1.0, 10.0]
KNOWN_OPTIONS = ["base", "kvzip_0p5", "kvzip_0p7", "duo_0p75", "duo_0p5"]

COL_RE = re.compile(r"^alpha(?P<alpha>0\.1|1\.0|10\.0)_q(?P<qi>[1-8])_(?P<option>.+)$")
AVG_RE = re.compile(r"^alpha(0\.1|1\.0|10\.0)_avg_")

# --- Styles ---
SIMILAR_POINT_STYLE = dict(marker="o", facecolors="none", edgecolors="black", s=52)
SIMILAR_LINE_STYLE  = dict(color="black", linewidth=1.8)

METHOD_STYLE = {
    "base":      dict(color="tab:green",  marker="X", facecolors="tab:green",  edgecolors="none", s=44, label="Always base"),
    "kvzip_0p5": dict(color="tab:orange", marker="^", facecolors="tab:orange", edgecolors="none", s=40, label="Always kvzip_0p5"),
    "kvzip_0p7": dict(color="hotpink",    marker="o", facecolors="hotpink",    edgecolors="none", s=44, label="Always kvzip_0p7"),
    "duo_0p75":  dict(color="tab:purple", marker="D", facecolors="tab:purple", edgecolors="none", s=40, label="Always duo_0p75"),
    "duo_0p5":   dict(color="tab:brown",  marker="s", facecolors="tab:brown",  edgecolors="none", s=44, label="Always duo_0p5"),
}

# ---------------------- Helpers ----------------------
def extract_score_columns(scores_df: pd.DataFrame) -> Dict[float, Dict[str, Dict[str, str]]]:
    """alpha -> qi -> option -> column_name (skip *_avg_*)"""
    mapping: Dict[float, Dict[str, Dict[str, str]]] = {}
    for col in scores_df.columns:
        if AVG_RE.match(col):
            continue
        m = COL_RE.match(col)
        if not m:
            continue
        alpha = float(m.group("alpha"))
        qi = f"q{m.group('qi')}"
        option = m.group("option")
        if option not in KNOWN_OPTIONS:
            continue
        mapping.setdefault(alpha, {}).setdefault(qi, {})[option] = col
    return mapping


def best_option_for_q(row: pd.Series, alpha_map_q: Dict[str, str]) -> Tuple[str, float]:
    best_opt, best_score = None, -np.inf
    for opt, col in alpha_map_q.items():
        val = row[col]
        if pd.isna(val):
            continue
        if val > best_score:
            best_score = val
            best_opt = opt
    return best_opt, best_score


def fixed_option_score_for_q(row: pd.Series, alpha_map_q: Dict[str, str], opt: str) -> float:
    if opt not in alpha_map_q:
        return np.nan
    v = row[alpha_map_q[opt]]
    return float(v) if not pd.isna(v) else np.nan


def find_most_similar_pair(sim_row: pd.Series, qi: str) -> Tuple[str, float]:
    """Return (qj, sim) with max similarity to qi inside the same context."""
    i = int(qi[1:])
    best_j, best_sim = None, -np.inf
    for j in range(1, 9):
        if j == i:
            continue
        a, b = min(i, j), max(i, j)
        col = f"sim_q{a}_q{b}"
        if col not in sim_row:
            continue
        s = sim_row[col]
        if pd.isna(s):
            continue
        if s > best_sim:
            best_sim = s
            best_j = f"q{j}"
    return best_j, best_sim


def compute_per_context_points(row_scores: pd.Series,
                               row_sims: pd.Series,
                               colmap: Dict[float, Dict[str, Dict[str, str]]],
                               alpha: float):
    """
    Returns:
      - similar_pts: list of (x, y, qi)
      - method_pts: dict method -> list of (x, y, qi)
    """
    similar_pts: List[Tuple[float, float, str]] = []
    method_pts: Dict[str, List[Tuple[float, float, str]]] = {k: [] for k in KNOWN_OPTIONS}

    if alpha not in colmap:
        return similar_pts, method_pts

    for qi in QUESTIONS:
        if qi not in colmap[alpha] or not colmap[alpha][qi]:
            continue

        best_opt_qi, best_score_qi = best_option_for_q(row_scores, colmap[alpha][qi])
        if best_opt_qi is None or pd.isna(best_score_qi):
            continue

        qj, sim_val = find_most_similar_pair(row_sims, qi)
        if (qj is not None) and (not pd.isna(sim_val)) and (qj in colmap[alpha]) and colmap[alpha][qj]:
            best_opt_qj, _ = best_option_for_q(row_scores, colmap[alpha][qj])
            if (best_opt_qj is not None) and (best_opt_qj in colmap[alpha][qi]):
                score_qi_using_qj = row_scores[colmap[alpha][qi][best_opt_qj]]
                if not pd.isna(score_qi_using_qj):
                    y = float(best_score_qi) - float(score_qi_using_qj)
                    x = float(sim_val)  # no jitter
                    similar_pts.append((x, y, qi))

        for opt in KNOWN_OPTIONS:
            v = fixed_option_score_for_q(row_scores, colmap[alpha][qi], opt)
            if not pd.isna(v):
                y = float(best_score_qi) - float(v)
                x = float(sim_val) if not pd.isna(sim_val) else 0.5
                method_pts[opt].append((x, y, qi))

    return similar_pts, method_pts


# ---------------------- Per-entry PDF ----------------------
def plot_per_entry_pdf_rowmatch(scores_df: pd.DataFrame,
                                sims_df: pd.DataFrame,
                                out_pdf_path: str,
                                alphas: List[float],
                                skip_datasets: List[str]):
    """Filter BOTH dataframes by dataset first, then match by row index."""
    if "dataset" in sims_df.columns:
        mask_sims = ~sims_df["dataset"].isin(skip_datasets)
    else:
        mask_sims = np.ones(len(sims_df), dtype=bool)

    if "dataset" in scores_df.columns:
        mask_scores = ~scores_df["dataset"].isin(skip_datasets)
    else:
        mask_scores = np.ones(len(scores_df), dtype=bool)

    sims_before, sims_after = len(sims_df), int(mask_sims.sum())
    scores_before, scores_after = len(scores_df), int(mask_scores.sum())
    print(f"[INFO] sims.csv: before={sims_before}, after={sims_after}")
    print(f"[INFO] scores.csv: before={scores_before}, after={scores_after}")

    sims_f = sims_df.loc[mask_sims].reset_index(drop=True)
    scores_f = scores_df.loc[mask_scores].reset_index(drop=True)

    n = min(len(scores_f), len(sims_f))
    sims_f = sims_f.iloc[:n].reset_index(drop=True)
    scores_f = scores_f.iloc[:n].reset_index(drop=True)
    print(f"[INFO] aligned rows: {n}")

    colmap = extract_score_columns(scores_f)

    with PdfPages(out_pdf_path) as pdf:
        for i in range(n):
            srow = scores_f.iloc[i]
            simrow = sims_f.iloc[i]

            title_ds = simrow.get("dataset", srow.get("dataset", "NA"))
            title_idx = simrow.get("index_in_dataset", srow.get("index_in_dataset", i))

            fig, axes = plt.subplots(1, len(alphas), figsize=(5.8 * len(alphas), 4.8))
            if len(alphas) == 1:
                axes = [axes]
            fig.suptitle(f"Context #{i}: dataset={title_ds}, index={title_idx}", fontsize=12)

            for col_i, a in enumerate(alphas):
                ax = axes[col_i]
                ax.set_title(f"alpha={a}")
                ax.set_xlabel("Similarity")
                ax.set_ylabel("Utility diff")
                ax.set_xlim(0.0, 1.0)

                similar_pts, method_pts = compute_per_context_points(srow, simrow, colmap, a)

                plotted_any = False
                for method, plist in method_pts.items():
                    if not plist:
                        continue
                    plotted_any = True
                    xs = [p[0] for p in plist]
                    ys = [p[1] for p in plist]
                    style = METHOD_STYLE[method].copy()
                    label = style.pop("label")
                    ax.scatter(xs, ys, **style, label=label)

                # Picked by similar
                if similar_pts:
                    plotted_any = True
                    xs = [p[0] for p in similar_pts]
                    ys = [p[1] for p in similar_pts]
                    ax.scatter(xs, ys, **SIMILAR_POINT_STYLE, label="Picked by similar")
                    # connect by ascending similarity
                    order = np.argsort(xs)
                    ax.plot(np.array(xs)[order], np.array(ys)[order], **SIMILAR_LINE_STYLE)

                if plotted_any:
                    all_y = [p[1] for plist in method_pts.values() for p in plist]
                    all_y += [p[1] for p in similar_pts]
                    ymax = float(np.nanmax(all_y)) if all_y else 1.0
                    pad = 0.1 * max(1e-6, ymax)
                    ax.set_ylim(0.0, ymax + pad)

                if col_i == 0:
                    ax.legend(loc="best", fontsize=8)

            fig.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Saved per-context PDF: {out_pdf_path}")


# ---------------------- Main ----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--sims", required=True)
    parser.add_argument("--out-pdf", required=True)
    parser.add_argument("--alphas", nargs="*", type=float, default=DEFAULT_ALPHAS)
    parser.add_argument("--skip-datasets", nargs="*", default=["dureader", "vcsum", "multifieldqa_zh"])
    args = parser.parse_args()

    scores_df = pd.read_csv(args.scores)
    sims_df = pd.read_csv(args.sims)

    plot_per_entry_pdf_rowmatch(scores_df, sims_df, args.out_pdf, args.alphas, args.skip_datasets)


if __name__ == "__main__":
    main()
