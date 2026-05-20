#!/usr/bin/env python3
"""
0A-003: Entropy Curve Similarity Functions
Compute pairwise distances and similarities between entropy curves.

Distance functions:
  - L2: level distance on normalized positions
  - Shape: derivative-enhanced distance (level + slope + curvature)
  - DTW: dynamic time warping
  - JS: Jensen-Shannon divergence between window distributions (future)

Usage:
    python tools/curve_similarity.py --input results/0A-002-local-entropy.csv
"""

import os
import argparse
import csv
import math
import itertools
from collections import defaultdict

import numpy as np


# ---- Distance Functions ----


def interp_to_common_x(curves, n_points=100):
    """Interpolate multiple (x, y) curves to a common x grid [0, 1].

    curves: list of (x, y) tuples where x is a list of normalized positions [0,1]
    returns: (x_common, y_matrix) where y_matrix is shape (n_curves, n_points)
    """
    x_common = np.linspace(0, 1, n_points)
    y_matrix = []
    for x, y in curves:
        x_a = np.asarray(x, dtype=float)
        y_a = np.asarray(y, dtype=float)
        if len(x_a) == 1:
            y_interp = np.full(n_points, float(y_a[0]))
        else:
            y_interp = np.interp(x_common, x_a, y_a)
        y_matrix.append(y_interp)
    return x_common, np.array(y_matrix)


def l2_distance(h, g):
    """L2 distance between two entropy curves."""
    return math.sqrt(np.mean((h - g) ** 2))


def derivative(arr):
    """Simple finite difference derivative."""
    return np.gradient(arr)


def shape_distance(h, g, alpha=1.0, beta=0.5, gamma=0.25):
    """Derivative-enhanced distance.

    D^2 = alpha * level + beta * slope + gamma * curvature
    """
    dh = derivative(h)
    dg = derivative(g)
    d2h = derivative(dh)
    d2g = derivative(dg)

    level = np.mean((h - g) ** 2)
    slope = np.mean((dh - dg) ** 2)
    curv = np.mean((d2h - d2g) ** 2)

    return math.sqrt(alpha * level + beta * slope + gamma * curv)


def dtw_distance(h, g):
    """Dynamic Time Warping distance (simple O(n*m) implementation)."""
    n, m = len(h), len(g)
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = (h[i - 1] - g[j - 1]) ** 2
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    return math.sqrt(dtw[n, m])


def similarity_from_distance(d, tau=1.0):
    """Convert distance to similarity: S = exp(-D/tau)"""
    return math.exp(-d / tau) if tau > 0 else 0.0


# ---- Data Loading ----


def load_entropy_csv(path, mode='local', window_size=600):
    """Load entropy curves grouped by file.

    Returns dict: file -> {label, positions, entropies}
    """
    by_file = defaultdict(lambda: {'label': None, 'positions': [], 'entropies': []})
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['mode'] != mode:
                continue
            if int(row['window_size']) != window_size:
                continue
            fname = row['file']
            by_file[fname]['label'] = row['label']
            by_file[fname]['positions'].append(float(row['position']))
            by_file[fname]['entropies'].append(float(row['entropy']))
    # sort each by position
    for fname in by_file:
        p = by_file[fname]['positions']
        e = by_file[fname]['entropies']
        sorted_pairs = sorted(zip(p, e))
        by_file[fname]['positions'] = [sp[0] for sp in sorted_pairs]
        by_file[fname]['entropies'] = [sp[1] for sp in sorted_pairs]
    return by_file


def build_relation(label_a, label_b):
    if label_a == label_b:
        return 'same_label'
    return 'different_label'


# ---- Main ----


def main(input_csv, results_dir, reports_dir,
         mode='local', window_size=600, n_points=100,
         tau=1.0, alpha=1.0, beta=0.5, gamma=0.25):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    by_file = load_entropy_csv(input_csv, mode=mode, window_size=window_size)
    files = sorted(by_file.keys())
    if len(files) < 2:
        print('Need at least 2 files for pairwise comparison.')
        return

    print(f'Loaded {len(files)} files (mode={mode}, ws={window_size})')

    # Interpolate all curves to common grid
    curves = []
    for fname in files:
        d = by_file[fname]
        curves.append((d['positions'], d['entropies']))
    x_common, y_matrix = interp_to_common_x(curves, n_points=n_points)

    # Compute pairwise distances
    rows = []
    for (i, j) in itertools.combinations(range(len(files)), 2):
        fname_a = files[i]
        fname_b = files[j]
        label_a = by_file[fname_a]['label']
        label_b = by_file[fname_b]['label']
        rel = build_relation(label_a, label_b)

        h = y_matrix[i]
        g = y_matrix[j]

        d_l2 = l2_distance(h, g)
        d_shape = shape_distance(h, g, alpha=alpha, beta=beta, gamma=gamma)
        d_dtw = dtw_distance(h, g)

        for metric, d_val in [('l2', d_l2), ('shape', d_shape), ('dtw', d_dtw)]:
            rows.append({
                'file_a': fname_a,
                'file_b': fname_b,
                'label_a': label_a,
                'label_b': label_b,
                'relation': rel,
                'metric': metric,
                'distance': round(d_val, 6),
                'similarity': round(similarity_from_distance(d_val, tau=tau), 6),
                'window_size': window_size,
                'unit': 'char',
            })

    # Write CSV
    csv_path = os.path.join(results_dir, '0A-003-pairwise-distances.csv')
    fieldnames = [
        'file_a', 'file_b', 'label_a', 'label_b', 'relation',
        'metric', 'distance', 'similarity', 'window_size', 'unit',
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print('Saved:', csv_path)

    # Summary: print sorted tables per metric
    for metric in ['l2', 'shape', 'dtw']:
        mrows = [r for r in rows if r['metric'] == metric]
        mrows.sort(key=lambda x: x['distance'])
        print(f'\n--- {metric.upper()} distance (sorted) ---')
        for r in mrows:
            rel = r['relation']
            print(f'  {r["file_a"]:20s} vs {r["file_b"]:20s}  [{rel:15s}]  D={r["distance"]:.6f}  S={r["similarity"]:.6f}')

    # Check ranking consistency across metrics
    print('\n--- Ranking Consistency ---')
    for (m1, m2) in [('l2', 'shape'), ('l2', 'dtw'), ('shape', 'dtw')]:
        r1 = sorted([r for r in rows if r['metric'] == m1], key=lambda x: x['file_a'] + x['file_b'])
        r2 = sorted([r for r in rows if r['metric'] == m2], key=lambda x: x['file_a'] + x['file_b'])
        ranks1 = np.argsort(np.argsort([r['distance'] for r in r1]))
        ranks2 = np.argsort(np.argsort([r['distance'] for r in r2]))
        # Spearman rank correlation
        n = len(ranks1)
        if n > 1:
            d = ranks1 - ranks2
            rho = 1 - 6 * sum(d ** 2) / (n * (n ** 2 - 1))
            print(f'  Spearman rho({m1}, {m2}) = {rho:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Entropy curve similarity')
    parser.add_argument('--input', '-i', default='results/0A-002-local-entropy.csv',
                        help='Input CSV from 0A-002')
    parser.add_argument('--results', default='results')
    parser.add_argument('--reports', default='reports')
    parser.add_argument('--mode', '-m', default='local', choices=['local', 'cumulative', 'multiscale'])
    parser.add_argument('--window-size', '-w', type=int, default=600)
    parser.add_argument('--n-points', type=int, default=100, help='Interpolation resolution')
    parser.add_argument('--tau', type=float, default=1.0, help='Similarity temperature')
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=0.5)
    parser.add_argument('--gamma', type=float, default=0.25)
    args = parser.parse_args()
    main(input_csv=args.input, results_dir=args.results, reports_dir=args.reports,
         mode=args.mode, window_size=args.window_size,
         n_points=args.n_points, tau=args.tau,
         alpha=args.alpha, beta=args.beta, gamma=args.gamma)
