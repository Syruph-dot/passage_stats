#!/usr/bin/env python3
"""
Plot derivatives of the entropy curve and the fitted curve.

Behavior:
- For each input file matching the glob pattern (default `test_doc_*.md`),
  if a CSV named `<basename>.csv` exists in `outdir`, it will be used
  (expecting columns `window_id,entropy`). Otherwise the script will
  compute cumulative entropies from the text.
- For each file the script computes the numerical derivative of the
  entropy curve and of the fitted curve `y=9.6*tanh(ln(x)/6)`, saves
  a per-file PNG and CSV, and also a combined multi-panel PNG.

Usage:
    python plot_derivatives.py --pattern "test_doc_*.md" --outdir entropy_plots
"""

import os
import glob
import math
import argparse
import csv
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt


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


def read_csv_entropy(csv_path):
    x = []
    y = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row:
                continue
            try:
                xi = int(row[0])
                yi = float(row[1])
            except Exception:
                # try to be forgiving
                vals = [c for c in row if c.strip()]
                if len(vals) < 2:
                    continue
                try:
                    xi = int(vals[0]); yi = float(vals[1])
                except Exception:
                    continue
            x.append(xi)
            y.append(yi)
    return x, y


def fitted_curve(x_arr):
    # y = 9.6 * tanh(ln(x) / 6)
    # x_arr expected to be numpy array with x>0
    with np.errstate(divide='ignore', invalid='ignore'):
        return 9.6 * np.tanh(np.log(x_arr) / 6.0)


def compute_derivatives(x, y):
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.size < 2:
        return x_arr, np.zeros_like(y_arr)
    dy = np.gradient(y_arr, x_arr)
    return x_arr, dy


def smooth_signal(arr, window_len):
    """Smooth 1D array `arr` using a Hanning window of length `window_len`.
    Returns an array of the same length. If window_len<=1, returns original.
    """
    if not window_len or window_len <= 1:
        return arr
    a = np.asarray(arr, dtype=float)
    n = a.size
    if n < 3:
        return a
    w = int(window_len)
    if w > n:
        w = n
    if w < 3:
        return a
    win = np.hanning(w)
    win = win / win.sum()
    pad = w // 2
    a_padded = np.pad(a, pad, mode='reflect')
    smooth = np.convolve(a_padded, win, mode='valid')
    if smooth.size != n:
        smooth = np.convolve(a, np.ones(w) / w, mode='same')
    return smooth


def save_derivative_csv(out_csv, x_arr, dy_arr, dy_fit_arr):
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['window_id', 'd_entropy_dx', 'd_fit_dx'])
        for xi, dyi, dfi in zip(x_arr, dy_arr, dy_fit_arr):
            writer.writerow([int(xi), float(dyi), float(dfi)])


def plot_and_save_derivative(x_arr, dy_arr, dy_fit_arr, title, out_png, figsize=(8, 4)):
    plt.figure(figsize=figsize)
    plt.plot(x_arr, dy_arr, label='d(entropy)/dx')
    plt.plot(x_arr, dy_fit_arr, linestyle='--', color='orange', label='d(fit)/dx')
    plt.xscale('log')
    # use symmetric log scale for y to support negative derivatives
    plt.yscale('symlog', linthresh=1e-6)
    plt.xlabel('Window id (chars)')
    plt.ylabel('Derivative')
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main(pattern='test_doc_*.md', outdir='entropy_plots', show=False, smooth_window=0):
    os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(pattern))
    if not files:
        print('No files found for pattern:', pattern)
        return

    results = []
    for path in files:
        base = os.path.splitext(os.path.basename(path))[0]
        csv_path = os.path.join(outdir, f"{base}.csv")
        if os.path.exists(csv_path):
            x, y = read_csv_entropy(csv_path)
        else:
            # compute from text
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
            y = compute_cumulative_entropies(text)
            x = list(range(1, len(y) + 1))

        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        y_fit = fitted_curve(x_arr)

        # derivatives
        _, dy = compute_derivatives(x_arr, y_arr)
        _, dy_fit = compute_derivatives(x_arr, y_fit)
        # optional smoothing
        if smooth_window and smooth_window > 1:
            dy = smooth_signal(dy, smooth_window)
            dy_fit = smooth_signal(dy_fit, smooth_window)

        # save per-file outputs
        out_png = os.path.join(outdir, f"{base}_derivative.png")
        out_csv = os.path.join(outdir, f"{base}_derivative.csv")
        plot_and_save_derivative(x_arr, dy, dy_fit, base + ' derivatives', out_png)
        save_derivative_csv(out_csv, x_arr, dy, dy_fit)
        print('Saved:', out_png, out_csv)

        results.append((base, x_arr, dy, dy_fit))

    # combined figure
    n = len(results)
    cols = 2
    rows = math.ceil(n / cols)
    plt.figure(figsize=(8 * cols, 4 * rows))
    for i, (base, x_arr, dy, dy_fit) in enumerate(results, start=1):
        ax = plt.subplot(rows, cols, i)
        ax.plot(x_arr, dy, label='d(entropy)/dx')
        ax.plot(x_arr, dy_fit, linestyle='--', color='orange', label='d(fit)/dx')
        ax.set_xscale('log')
        ax.set_yscale('symlog', linthresh=1e-6)
        ax.set_title(base)
        ax.set_xlabel('Window id (chars)')
        ax.set_ylabel('Derivative')
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    combined_png = os.path.join(outdir, 'combined_derivatives.png')
    plt.savefig(combined_png)
    plt.close()
    print('Saved combined derivatives figure:', combined_png)

    if show:
        try:
            import subprocess
            subprocess.run(["python", "-c", "import webbrowser,sys;webbrowser.open('file://'+sys.argv[1])", combined_png])
        except Exception:
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot derivatives of entropy and fitted curve')
    parser.add_argument('--pattern', '-p', default='test_doc_*.md', help='Glob pattern to select files')
    parser.add_argument('--outdir', '-o', default='entropy_plots', help='Output directory (contains CSVs from entropy script)')
    parser.add_argument('--show', action='store_true', help='Attempt to open combined figure after generation')
    parser.add_argument('--smooth-window', '-w', type=int, default=0, help='Smoothing window length (>1). 0 disables smoothing')
    args = parser.parse_args()
    main(pattern=args.pattern, outdir=args.outdir, show=args.show, smooth_window=args.smooth_window)
