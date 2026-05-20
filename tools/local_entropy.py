#!/usr/bin/env python3
"""
0A-002: Local Window & Multiscale Entropy Curves
Compute sliding-window and multiscale Shannon entropy over Markdown documents.
Supports cumulative, local, and multiscale modes.

Usage:
    python tools/local_entropy.py --mode local --window-size 600 --stride 300
    python tools/local_entropy.py --mode multiscale
    python tools/local_entropy.py --mode cumulative  # legacy mode
"""

import os
import glob
import math
import argparse
import csv
from collections import Counter

import matplotlib.pyplot as plt


def shannon_entropy(text):
    """Compute Shannon entropy of a fixed text block."""
    if not text:
        return 0.0
    total = len(text)
    counts = Counter(text)
    return -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())


def compute_cumulative_entropies(text):
    """Original prefix-cumulative entropy (legacy)."""
    counts = Counter()
    entropies = []
    total = 0
    for ch in text:
        counts[ch] += 1
        total += 1
        entropies.append(shannon_entropy(text[:total]) if False else
                         -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values()))
    return entropies


def compute_local_entropies(text, window_size, stride):
    """Sliding-window local entropy.

    Returns list of dicts with window metadata.
    """
    rows = []
    L = len(text)
    start = 0
    idx = 0
    while start < L:
        end = min(start + window_size, L)
        chunk = text[start:end]
        entropy = shannon_entropy(chunk)
        unique = len(set(chunk))
        rows.append({
            'window_index': idx,
            'start': start,
            'end': end,
            'position': round((start + end) / 2 / L, 6),
            'entropy': round(entropy, 6),
            'unique_count': unique,
            'total_count': end - start,
        })
        if end >= L:
            break
        start += stride
        idx += 1
    return rows


def process_file(path, mode, window_size, stride, window_sizes):
    """Process one file, return list of result rows."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    L = len(text)
    base = os.path.splitext(os.path.basename(path))[0]
    label = 'real' if ('_human' in base.lower() or '_real' in base.lower()) else ('aigc' if '_chatgpt' in base.lower() or '_aigc' in base.lower() else 'unknown')

    rows = []

    if mode == 'cumulative':
        entropies = compute_cumulative_entropies(text)
        for i, e in enumerate(entropies):
            rows.append({
                'file': base, 'label': label, 'mode': 'cumulative', 'unit': 'char',
                'window_size': i + 1, 'stride': 1,
                'window_index': i, 'start': 0, 'end': i + 1,
                'position': round((i + 1) / L, 6), 'entropy': round(e, 6),
                'unique_count': 0, 'total_count': i + 1,
            })

    elif mode == 'local':
        local_rows = compute_local_entropies(text, window_size, stride)
        for r in local_rows:
            rows.append({
                'file': base, 'label': label, 'mode': 'local', 'unit': 'char',
                'window_size': window_size, 'stride': stride,
                **r,
            })

    elif mode == 'multiscale':
        for ws in window_sizes:
            st = max(1, ws // 2)  # 50% overlap
            local_rows = compute_local_entropies(text, ws, st)
            for r in local_rows:
                rows.append({
                    'file': base, 'label': label, 'mode': 'multiscale', 'unit': 'char',
                    'window_size': ws, 'stride': st,
                    **r,
                })

    return rows


def classify_label(filename):
    base = os.path.splitext(os.path.basename(filename))[0].lower()
    if '_human' in base or '_real' in base:
        return 'real'
    if '_chatgpt' in base or '_aigc' in base:
        return 'aigc'
    return 'unknown'


def plot_local_entropy(results_rows, out_dir, window_size, stride):
    """Plot local entropy curves per file."""
    # group by file
    from collections import defaultdict
    by_file = defaultdict(list)
    for r in results_rows:
        if r['mode'] == 'local':
            by_file[r['file']].append(r)

    for fname, rows in by_file.items():
        rows.sort(key=lambda x: x['window_index'])
        positions = [r['position'] for r in rows]
        entropies = [r['entropy'] for r in rows]

        plt.figure(figsize=(10, 4))
        plt.plot(positions, entropies, marker='.', markersize=2, linewidth=1)
        plt.axhline(y=sum(entropies) / len(entropies), color='orange', linestyle='--',
                    label=f'mean={sum(entropies)/len(entropies):.3f}')
        plt.xlabel('Normalized text position')
        plt.ylabel('Local Shannon entropy (bits)')
        plt.title(f'{fname}  local entropy  ws={window_size} stride={stride}')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out_png = os.path.join(out_dir, f'{fname}_local_entropy.png')
        plt.savefig(out_png)
        plt.close()
        print('  Plot:', out_png)


def plot_multiscale_comparison(results_rows, out_dir):
    """Plot multiscale entropies: one panel per file, one line per scale."""
    from collections import defaultdict
    by_file = defaultdict(list)
    for r in results_rows:
        if r['mode'] == 'multiscale':
            by_file[r['file']].append(r)

    for fname, rows in by_file.items():
        rows.sort(key=lambda x: (x['window_size'], x['window_index']))
        by_ws = defaultdict(list)
        for r in rows:
            by_ws[r['window_size']].append(r)

        plt.figure(figsize=(10, 5))
        for ws, wrows in sorted(by_ws.items()):
            wrows.sort(key=lambda x: x['window_index'])
            positions = [r['position'] for r in wrows]
            entropies = [r['entropy'] for r in wrows]
            plt.plot(positions, entropies, label=f'ws={ws}', linewidth=1)

        plt.xlabel('Normalized text position')
        plt.ylabel('Local Shannon entropy (bits)')
        plt.title(f'{fname}  multiscale entropy comparison')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out_png = os.path.join(out_dir, f'{fname}_multiscale.png')
        plt.savefig(out_png)
        plt.close()
        print('  Plot:', out_png)


def main(pattern='test_doc_*.md', mode='local',
         window_size=600, stride=300,
         window_sizes=(300, 600, 1200),
         results_dir='results', reports_dir='reports', plots_dir='entropy_plots'):

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    files = sorted(glob.glob(pattern))
    if not files:
        print('No files found for pattern:', pattern)
        return

    all_rows = []
    for path in files:
        print(f'Processing: {os.path.basename(path)}  mode={mode}')
        rows = process_file(path, mode, window_size, stride, window_sizes)
        all_rows.extend(rows)

    # write CSV
    csv_path = os.path.join(results_dir, '0A-002-local-entropy.csv')
    fieldnames = [
        'file', 'label', 'mode', 'unit', 'window_size', 'stride',
        'window_index', 'start', 'end', 'position', 'entropy',
        'unique_count', 'total_count',
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print('Saved:', csv_path)

    # generate plots
    if mode == 'local':
        plot_local_entropy(all_rows, plots_dir, window_size, stride)
    elif mode == 'multiscale':
        plot_multiscale_comparison(all_rows, plots_dir)

    print(f'\nDone. {len(all_rows)} rows written.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Local window / multiscale entropy')
    parser.add_argument('--pattern', '-p', default='test_doc_*.md')
    parser.add_argument('--mode', '-m', default='local',
                        choices=['cumulative', 'local', 'multiscale'])
    parser.add_argument('--window-size', '-w', type=int, default=600)
    parser.add_argument('--stride', '-s', type=int, default=300)
    parser.add_argument('--results', default='results')
    parser.add_argument('--reports', default='reports')
    parser.add_argument('--plots', default='entropy_plots')
    parser.add_argument('--window-sizes', nargs='+', type=int,
                        default=[300, 600, 1200],
                        help='Window sizes for multiscale mode')
    args = parser.parse_args()
    main(pattern=args.pattern, mode=args.mode,
         window_size=args.window_size, stride=args.stride,
         window_sizes=args.window_sizes,
         results_dir=args.results, reports_dir=args.reports,
         plots_dir=args.plots)
