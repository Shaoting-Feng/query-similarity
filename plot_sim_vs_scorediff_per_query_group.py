#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot sim vs score_diff grouped by question sets, for three alphas (0.1, 1.0, 10.0):
Groups:
  - G123: q1, q2, q3
  - G45 : q4, q5
  - G67 : q6, q7
  - G8  : q8

For each (alpha, group):
  - Scatter points (all pairs in the group)
  - Binned median & mean curves
  - Horizontal baselines: Random pick + 5 fixed options (computed within the group)

Outputs are written into --out-dir:
  - pairs_alpha{alpha}_group_{group}.csv
  - simdiff_alpha{alpha}_group_{group}.png

Usage:
  python3 plot_sim_vs_scorediff_grouped.py --scores scores.csv --sims sims.csv --out-dir out/simdiff_groups
"""

import argparse
import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------- Config ----------------------
QUESTIONS = [f"q{i}" for i in range(1, 9)]
DEFAULT_ALPHAS = [0.1, 1.0, 10.0]
KNOWN_OPTIONS = ["base", "kvzip_0p5", "kvzip_0p7", "duo_0p75", "duo_0p5"]

# Groups
GROUPS = {
    "G123": ["q1", "q2", "q3"],
    "G45":  ["q4", "q5"],
    "G67":  ["q6", "q7"],
    "G8":   ["q8"],
}

COL_RE = re.compile(r"^alpha(?P<alpha>0\.1|1\.0|10\.0)_q(?P<qi>[1-8])_(?P<option>.+)$")
AVG_RE = re.compile(r"^alpha(0\.1|1\.0|10\.0)_avg_")

COLOR_MAP = {
    "Random pick (expected)": "black",
    "Always base": "tab:blue",
    "Always kvzip_0p5": "tab:orange",
    "Always kvzip_0p7": "tab:green",
    "Always duo_0p75": "tab:red",
    "Always duo_0p5": "tab:purple",
}

# ---------------------- Helpers ----------------------
def extract_score_columns(scores_df: pd.DataFrame) -> Dict[float, Dict[str, Dict[str, str]]]:
    """Return mapping: alpha -> qi -> option -> column name."""
    mapping: Dict[float, Dict[str, Dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    for col in scores_df.columns:
        if AVG_RE.match(col):
            continue
        m = COL_RE.match(col)
        if not m:
            continue
        alpha = float(m.group("alpha"))
        qi = f"q{m.group('qi')}"
        option = m.group("option")
        if option in KNOWN_OPTIONS and qi in QUESTIONS:
            mapping[alpha][qi][option] = col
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

def mean_option_score_for_q(row: pd.Series, alpha_map_q: Dict[str, str]) -> float:
    vals = []
    for _, col in alpha_map_q.items():
        v = row[col]
        if not pd.isna(v):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else np.nan

def fixed_option_score_for_q(row: pd.Series, alpha_map_q: Dict[str, str], opt: str) -> float:
    if opt not in alpha_map_q:
        return np.nan
    v = row[alpha_map_q[opt]]
    return float(v) if not pd.isna(v) else np.nan

def find_most_similar_pair(sim_row: pd.Series, qi: str) -> Tuple[str, float]:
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

# ---------------------- Core computation ----------------------
def collect_pairs_and_baselines_grouped(
    scores_df: pd.DataFrame,
    sims_df: pd.DataFrame,
    alphas: List[float],
):
    """
    Returns:
      pairs_by_alpha_group: Dict[alpha, Dict[group_name, DataFrame]]
      baselines_by_alpha_group: Dict[alpha, Dict[group_name, Dict[label, value]]]
    """
    key_cols = ["dataset", "index_in_dataset"]
    merged = pd.merge(scores_df, sims_df, on=key_cols, how="inner")
    colmap = extract_score_columns(scores_df)

    # Prepare containers
    pairs_by_alpha_group: Dict[float, Dict[str, List[Dict]]] = {
        a: {g: [] for g in GROUPS} for a in alphas
    }
    # Baselines stored as lists first, then averaged
    baseline_diffs_random: Dict[float, Dict[str, List[float]]] = {
        a: {g: [] for g in GROUPS} for a in alphas
    }
    baseline_diffs_fixed: Dict[float, Dict[str, Dict[str, List[float]]]] = {
        a: {g: {opt: [] for opt in KNOWN_OPTIONS} for g in GROUPS} for a in alphas
    }

    # Iterate rows
    for _, row in merged.iterrows():
        for alpha in alphas:
            if alpha not in colmap:
                continue
            for group_name, group_qs in GROUPS.items():
                for qi in group_qs:
                    if qi not in colmap[alpha] or not colmap[alpha][qi]:
                        continue

                    # Best for qi
                    best_opt_qi, best_score_qi = best_option_for_q(row, colmap[alpha][qi])
                    if best_opt_qi is None or pd.isna(best_score_qi):
                        continue

                    # (sim, score_diff) using most similar question's best option
                    qj, sim_val = find_most_similar_pair(row, qi)
                    if (qj is not None) and (not pd.isna(sim_val)) and (qj in colmap[alpha]) and colmap[alpha][qj]:
                        best_opt_qj, _ = best_option_for_q(row, colmap[alpha][qj])
                        if (best_opt_qj is not None) and (best_opt_qj in colmap[alpha][qi]):
                            score_qi_using_qj_choice = row[colmap[alpha][qi][best_opt_qj]]
                            if not pd.isna(score_qi_using_qj_choice):
                                score_diff = float(best_score_qi) - float(score_qi_using_qj_choice)
                                pairs_by_alpha_group[alpha][group_name].append({
                                    "dataset": row["dataset"],
                                    "index_in_dataset": row["index_in_dataset"],
                                    "qi": qi,
                                    "qj": qj,
                                    "sim": float(sim_val),
                                    "score_diff": float(score_diff),
                                })

                    # --- Baselines (Random + Fixed), computed within the group (i.e., per qi in group) ---
                    mean_qi = mean_option_score_for_q(row, colmap[alpha][qi])
                    if not pd.isna(mean_qi):
                        baseline_diffs_random[alpha][group_name].append(float(best_score_qi) - float(mean_qi))
                    for opt in KNOWN_OPTIONS:
                        v = fixed_option_score_for_q(row, colmap[alpha][qi], opt)
                        if not pd.isna(v):
                            baseline_diffs_fixed[alpha][group_name][opt].append(float(best_score_qi) - float(v))

    # Convert to DataFrames and average baselines
    pairs_dfs_by_alpha_group: Dict[float, Dict[str, pd.DataFrame]] = {a: {} for a in alphas}
    baselines_by_alpha_group: Dict[float, Dict[str, Dict[str, float]]] = {a: {} for a in alphas}

    for a in alphas:
        for g in GROUPS:
            dfp = pd.DataFrame(pairs_by_alpha_group[a][g])
            pairs_dfs_by_alpha_group[a][g] = dfp

            lines = {}
            rnd_list = baseline_diffs_random[a][g]
            lines["Random pick (expected)"] = np.nanmean(rnd_list) if rnd_list else np.nan
            for opt in KNOWN_OPTIONS:
                lst = baseline_diffs_fixed[a][g][opt]
                lines[f"Always {opt}"] = np.nanmean(lst) if lst else np.nan
            baselines_by_alpha_group[a][g] = lines

    return pairs_dfs_by_alpha_group, baselines_by_alpha_group

# ---------------------- Plotting ----------------------
def plot_scatter_with_binned_and_baselines(
    df: pd.DataFrame,
    alpha_val: float,
    out_path: str,
    baselines: Dict[str, float],
    title_suffix: str = "",
    bins: int = 10,
    point_alpha: float = 0.25,
    dot_size: float = 10.0,
):
    if df.empty:
        print(f"[alpha {alpha_val} {title_suffix}] No data to plot.")
        return

    x = df["sim"].values
    y = df["score_diff"].values

    plt.figure(figsize=(7.5, 4.8))
    plt.scatter(x, y, s=dot_size, alpha=point_alpha, edgecolors="none", label="_scatter")
    plt.xlabel("Similarity")
    plt.ylabel("Score Diff (best_q − q using most-similar's best option)")
    ttl = f"sim vs score_diff (alpha = {alpha_val})"
    if title_suffix:
        ttl += f" — {title_suffix}"
    plt.title(ttl)

    # --- binned median & mean curves ---
    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    medians, means, counts = [], [], []
    for i in range(bins):
        mask = (x >= bin_edges[i]) & (x < bin_edges[i + 1] if i < bins - 1 else x <= bin_edges[i + 1])
        if np.any(mask):
            medians.append(np.nanmedian(y[mask]))
            means.append(np.nanmean(y[mask]))
            counts.append(int(mask.sum()))
        else:
            medians.append(np.nan)
            means.append(np.nan)
            counts.append(0)

    medians, means = np.array(medians), np.array(means)
    valid = np.array(counts) >= 10
    if np.any(valid):
        plt.plot(bin_centers[valid], medians[valid],
                 linewidth=2.2, color='tab:gray', label="Binned median")
        plt.plot(bin_centers[valid], means[valid],
                 linewidth=2.2, color='tab:orange', linestyle='-', label="Binned average")

    # --- Baseline horizontal lines ---
    draw_order = ["Random pick (expected)"] + [f"Always {opt}" for opt in KNOWN_OPTIONS]
    for name in draw_order:
        val = baselines.get(name, np.nan)
        if not np.isnan(val):
            color = COLOR_MAP.get(name, "gray")
            plt.axhline(val, linestyle="--", linewidth=1.8, color=color, label=f"{name}: {val:.3f}")

    plt.axhline(0.0, linestyle=":", color="gray", linewidth=1, label="0 reference")
    plt.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved figure: {out_path}")

# ---------------------- Main ----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--sims", required=True)
    parser.add_argument("--out-dir", required=True, help="Directory to write PNGs and CSVs")
    parser.add_argument("--alphas", nargs="*", type=float, default=DEFAULT_ALPHAS)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    scores_df = pd.read_csv(args.scores)
    sims_df = pd.read_csv(args.sims)

    for c in ["dataset", "index_in_dataset"]:
        if c not in scores_df.columns or c not in sims_df.columns:
            raise ValueError(f"Missing key column '{c}' in inputs")

    pairs_by_alpha_group, baselines_by_alpha_group = collect_pairs_and_baselines_grouped(
        scores_df, sims_df, args.alphas
    )

    # Save CSVs and plots by (alpha, group)
    for a in args.alphas:
        for group_name, _group_qs in GROUPS.items():
            df_pairs = pairs_by_alpha_group[a][group_name]
            csv_path = os.path.join(args.out_dir, f"pairs_alpha{a}_group_{group_name}.csv")
            df_pairs.to_csv(csv_path, index=False)
            print(f"Saved pairs: {csv_path} ({len(df_pairs)} rows)")

            png_path = os.path.join(args.out_dir, f"simdiff_alpha{a}_group_{group_name}.png")
            plot_scatter_with_binned_and_baselines(
                df_pairs,
                a,
                png_path,
                baselines_by_alpha_group[a][group_name],
                title_suffix=f"group {group_name}",
                bins=args.bins,
            )

if __name__ == "__main__":
    main()
