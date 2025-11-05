#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate model answers against base answers using cosine similarity of
SentenceTransformer embeddings (MiniLM-L6-v2) and replace texts with scores.

Changes from ROUGE-L version:
- No preprocessing (no lowercasing, no punctuation stripping, no tokenization).
- Removed --overwrite-base; base_answer{i} is always set to 1.0.
- Cosine similarity on raw strings via SentenceTransformer.

New:
- --remove-answers: if set, drop bare 'answer{n}' columns (e.g., 'answer1'),
  while keeping columns like 'base_answer{n}' and 'xxx_answer{n}' where 'xxx_'
  is a method prefix.
"""

import argparse
import math
import re
from typing import List, Tuple, Iterable, Dict

import pandas as pd
from sentence_transformers import SentenceTransformer, util

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_csv", required=True, help="Path to input CSV.")
    ap.add_argument("--out", dest="out_csv", required=True, help="Path to output CSV.")
    ap.add_argument("--keep-empty-zero", action="store_true", default=True,
                    help="Empty hypothesis -> 0.0 (default: True).")
    ap.add_argument("--remove-answers", action="store_true", default=False,
                    help="Drop columns named exactly 'answer{n}' before writing output.")
    return ap.parse_args()

# Global embedding model and cache
_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
_EMB_CACHE: Dict[str, "torch.Tensor"] = {}

def _is_empty(text) -> bool:
    """Treat None/NaN/empty-string as empty. Note: strings of only spaces are NOT treated as empty."""
    if text is None:
        return True
    if isinstance(text, float):
        try:
            # pandas NaN check
            return pd.isna(text)
        except Exception:
            pass
    if isinstance(text, str):
        return text == ""
    return False

def _to_str(text) -> str:
    """Convert to string without altering content semantics; caller guarantees not empty/NaN."""
    if isinstance(text, str):
        return text
    return str(text)

def _embed(raw_text: str):
    """Get (and cache) embedding for a raw string."""
    e = _EMB_CACHE.get(raw_text)
    if e is None:
        e = _MODEL.encode(raw_text, convert_to_tensor=True)
        _EMB_CACHE[raw_text] = e
    return e

ANSWER_SUFFIX_RE = re.compile(r"answer(\d+)$")
BARE_ANSWER_RE   = re.compile(r"^answer(\d+)$")
BASE_PREFIX = "base_"

def collect_question_indices(columns: Iterable[str]) -> List[int]:
    """Find all question indices i for which 'base_answer{i}' exists."""
    idxs = []
    for col in columns:
        m = ANSWER_SUFFIX_RE.search(col)
        if m and col.startswith(BASE_PREFIX):
            idxs.append(int(m.group(1)))
    return sorted(set(idxs))

def columns_for_question(columns: Iterable[str], q_idx: int) -> Tuple[str, List[str]]:
    """
    For a question index, return:
      - base column name 'base_answer{q_idx}'
      - list of all other columns ending with 'answer{q_idx}' but not starting with 'base_'
    """
    base = f"base_answer{q_idx}"
    others = []
    suffix = f"answer{q_idx}"
    for c in columns:
        if c.endswith(suffix) and not c.startswith(BASE_PREFIX):
            others.append(c)
    return base, sorted(others)

def main():
    args = parse_args()
    df = pd.read_csv(args.in_csv)
    cols = list(df.columns)

    # Determine question indices by presence of base_answer{i}
    q_indices = collect_question_indices(cols)
    if not q_indices:
        raise ValueError("No 'base_answer{i}' columns found in the CSV.")

    # Build per-question column mappings
    per_q_cols: Dict[int, Tuple[str, List[str]]] = {}
    total_targets = 0
    for qi in q_indices:
        base_col, other_cols = columns_for_question(cols, qi)
        if base_col not in df.columns:
            continue
        per_q_cols[qi] = (base_col, other_cols)
        total_targets += len(other_cols)

    if total_targets == 0:
        print("No non-base answer columns detected; nothing to evaluate.")
        # Optional removal step still applies
        if args.remove_answers:
            drop_cols = [c for c in df.columns if BARE_ANSWER_RE.fullmatch(c)]
            if drop_cols:
                df = df.drop(columns=drop_cols, errors="ignore")
        df.to_csv(args.out_csv, index=False)
        return

    # Process row by row to avoid pandas fragmentation
    for ridx in range(len(df)):
        row = df.iloc[ridx]
        for qi, (base_col, other_cols) in per_q_cols.items():
            ref_text = row.get(base_col, None)

            # If reference missing/empty, set all targets to NaN (cannot score)
            if _is_empty(ref_text):
                for oc in other_cols:
                    df.iat[ridx, df.columns.get_loc(oc)] = float("nan")
                # When ref is empty, set base to NaN to reflect unusable reference.
                df.iat[ridx, df.columns.get_loc(base_col)] = float("nan")
                continue

            ref_str = _to_str(ref_text)
            ref_emb = _embed(ref_str)

            # Score all other columns for this question
            for oc in other_cols:
                hyp_text = row.get(oc, None)
                if args.keep_empty_zero and _is_empty(hyp_text):
                    score = 0.0
                else:
                    hyp_str = _to_str(hyp_text)
                    hyp_emb = _embed(hyp_str)
                    score = float(util.cos_sim(ref_emb, hyp_emb).item())
                df.iat[ridx, df.columns.get_loc(oc)] = round(float(score), 4)

            # Always set base to 1.0 when reference exists
            df.iat[ridx, df.columns.get_loc(base_col)] = 1.0

        if (ridx + 1) % 50 == 0:
            print(f"Processed {ridx + 1}/{len(df)} rows...")

    # Optionally drop bare 'answer{n}' columns
    if args.remove_answers:
        drop_cols = [c for c in df.columns if BARE_ANSWER_RE.fullmatch(c)]
        if drop_cols:
            df = df.drop(columns=drop_cols, errors="ignore")

    # Write output
    df.to_csv(args.out_csv, index=False)
    print(f"Done. Wrote scores to: {args.out_csv}")

if __name__ == "__main__":
    main()
