#!/usr/bin/env python3
"""
Split documents into n cumulative windows [0:idx_k], compute entropy per window,
evaluate y = 9.6 * tanh(ln(x)/6) at each idx_k, and return percentage differences.

Outputs a CSV per input file named `<basename>_segment_compare.csv` in `outdir` and
prints the percent differences to stdout.

Usage:
    python segment_entropy_compare.py --n 10 --pattern "test_doc_*.md" --outdir entropy_plots
"""

import os
import glob
import math
import argparse
import csv
from collections import Counter


def shannon_entropy_from_counts(counts, total):
    if total == 0:
        return 0.0
    return -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())


def compute_cumulative_entropies(text):
    counts = Counter()
    entropies = []
    total = 0
    for ch in text:
        counts[ch] += 1
        total += 1
        entropies.append(shannon_entropy_from_counts(counts, total))
    return entropies


def compute_endpoints(L, n):
    # New policy:
    # - If L < 300: return single endpoint [L].
    # - Else: first endpoint is 300, remaining R = L-300 is evenly split into (n-1)
    #   segments (integer division with remainder distributed to early segments).
    # - If (n-1) > R (not enough chars to give each remaining segment >=1),
    #   we create at most 1+R segments (first 300 + R one-char segments) and
    #   return fewer than n endpoints.
    if n <= 1:
        return [L]
    if L <= 0:
        return [0]
    if L < 300:
        return [L]

    first = 300
    R = L - first
    if R <= 0:
        return [L]

    # available remaining segment count
    rem_segs = n - 1
    if rem_segs <= 0:
        return [L]

    # if not enough chars to give each segment at least 1 char,
    # reduce the number of segments to 1 + R (first + R one-char segments)
    if R < rem_segs:
        seg_count = R
        endpoints = [first]
        prev = first
        for i in range(seg_count):
            prev += 1
            endpoints.append(prev)
        # ensure last equals L
        if endpoints[-1] != L:
            endpoints[-1] = L
        return endpoints

    base, extra = divmod(R, rem_segs)
    endpoints = [first]
    prev = first
    for i in range(1, rem_segs + 1):
        seg = base + (1 if i <= extra else 0)
        prev += seg
        endpoints.append(prev)

    # last endpoint should equal L
    endpoints[-1] = L
    return endpoints


def fitted_value(x):
    if x <= 0:
        return 0.0
    return 9.6 * math.tanh(math.log(x) / 6.0)


def percent_diff(measured, fit):
    if abs(fit) < 1e-12:
        return float('nan')
    return (measured - fit) / fit * 100.0


def process_file(path, n, outdir):
    base = os.path.splitext(os.path.basename(path))[0]
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    L = len(text)
    if L == 0:
        print(f"Skipping empty file: {path}")
        return base, []

    endpoints = compute_endpoints(L, n)
    entropies_full = compute_cumulative_entropies(text)

    rows = []
    prev = 0
    pct_list = []
    for i, idx in enumerate(endpoints, start=1):
        if idx <= 0:
            idx = 1
        if idx > L:
            idx = L
        entropy = entropies_full[idx - 1] if idx - 1 < len(entropies_full) else entropies_full[-1]
        seg_len = idx - prev
        fit = fitted_value(idx)
        pct = percent_diff(entropy, fit)
        rows.append((i, idx, seg_len, entropy, fit, pct))
        pct_list.append(pct)
        prev = idx

    os.makedirs(outdir, exist_ok=True)
    out_csv = os.path.join(outdir, f"{base}_segment_compare.csv")
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['segment_index', 'cumulative_idx', 'segment_len', 'entropy', 'fit', 'percent_diff'])
        for r in rows:
            writer.writerow(r)

    return base, pct_list


def main(n, pattern='test_doc_*.md', outdir='entropy_plots'):
    files = sorted(glob.glob(pattern))
    if not files:
        print('No files found for pattern:', pattern)
        return

    all_results = {}
    for path in files:
        base, pct_list = process_file(path, n, outdir)
        all_results[base] = pct_list
        # print concise single-line summary
        pct_str = ', '.join('nan' if (v != v) else f"{v:.3f}%" for v in pct_list)
        print(f"{base}: {pct_str}")

    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split document into n cumulative windows and compare entropy to fit')
    parser.add_argument('--n', '-n', type=int, required=True, help='Number of cumulative windows')
    parser.add_argument('--pattern', '-p', default='test_doc_*.md', help='Glob pattern to select files')
    parser.add_argument('--outdir', '-o', default='entropy_plots', help='Output directory to write CSVs')
    args = parser.parse_args()
    main(args.n, pattern=args.pattern, outdir=args.outdir)
