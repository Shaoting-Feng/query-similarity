#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute pairwise semantic similarity between question1..question8 for each row.

Input CSV must have (at least) these columns:
  dataset  index_in_dataset  context  input  answers  length
  question1 answer1 question2 answer2 ... question8 answer8

Output CSV will include:
  dataset, index_in_dataset, and similarity columns:
    sim_q1_q2, sim_q1_q3, ..., sim_q7_q8

Usage:
  python3 questions_similarity.py --in input.csv --out output.csv
  # Optional: choose model
  python3 questions_similarity.py --in input.csv --out output.csv --model all-MiniLM-L12-v2
"""

import argparse
import itertools
import sys
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    print("ERROR: You need the 'sentence-transformers' package.\n"
          "Install with: pip install -U sentence-transformers", file=sys.stderr)
    raise

QUESTION_COLS = [f"question{i}" for i in range(1, 9)]
# All i<j combinations for 8 questions
PAIR_COLS: List[Tuple[int, int]] = [(i, j) for i in range(1, 9) for j in range(i + 1, 9)]

def normalize(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    s = str(s).strip()
    return s if s else None

def encode_row_questions(model: SentenceTransformer, row: pd.Series) -> Dict[int, np.ndarray]:
    """
    Encode available questions q1..q8 for a single row.
    Returns a dict {question_index -> embedding_vector}.
    Missing/empty questions are skipped.
    """
    texts: List[str] = []
    idxs: List[int] = []
    for i in range(1, 9):
        q = normalize(row.get(f"question{i}", None))
        if q is not None:
            texts.append(q)
            idxs.append(i)

    if not texts:
        return {}

    # Normalize embeddings=True gives unit vectors -> cosine = dot
    embs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return {idxs[k]: embs[k] for k in range(len(idxs))}

def compute_pairwise_cosines(embs: Dict[int, np.ndarray]) -> Dict[str, float]:
    """
    Given {question_index -> unit embedding}, compute cosine for all i<j pairs.
    Missing questions produce NaN for that pair.
    """
    out: Dict[str, float] = {}
    for (i, j) in PAIR_COLS:
        col = f"sim_q{i}_q{j}"
        if i in embs and j in embs:
            # embeddings are unit-length => cosine = dot
            out[col] = float(np.dot(embs[i], embs[j]))
        else:
            out[col] = np.nan
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Path to input CSV")
    ap.add_argument("--out", dest="out_csv", required=True, help="Path to output CSV")
    ap.add_argument("--model", default="all-MiniLM-L6-v2",
                    help="SentenceTransformer model name (default: all-MiniLM-L6-v2)")
    args = ap.parse_args()

    # Load data
    df = pd.read_csv(args.in_csv)

    # Validate presence of question columns (others can be present; we only require dataset & index_in_dataset)
    missing_q = [c for c in QUESTION_COLS if c not in df.columns]
    missing_meta = [c for c in ["dataset", "index_in_dataset"] if c not in df.columns]
    if missing_q:
        raise ValueError(f"Missing question columns in input CSV: {missing_q}")
    if missing_meta:
        raise ValueError(f"Missing required columns in input CSV: {missing_meta}")

    # Load model
    model = SentenceTransformer(args.model)

    # Prepare output rows
    out_rows = []
    sim_cols = [f"sim_q{i}_q{j}" for (i, j) in PAIR_COLS]

    for _, row in df.iterrows():
        embs = encode_row_questions(model, row)
        sims = compute_pairwise_cosines(embs)

        out_row = {
            "dataset": row["dataset"],
            "index_in_dataset": row["index_in_dataset"],
        }
        out_row.update(sims)
        out_rows.append(out_row)

    out_df = pd.DataFrame(out_rows, columns=["dataset", "index_in_dataset"] + sim_cols)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Wrote similarities to: {args.out_csv}")

if __name__ == "__main__":
    main()
