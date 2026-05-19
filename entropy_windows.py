#!/usr/bin/env python3
"""
Compute Shannon entropy for cumulative windows [0:idx] over input markdown files
and generate per-file PNG plots and CSVs. Default selects files matching
`test_doc_*.md` and writes outputs to `entropy_plots/`.

Usage:
    python entropy_windows.py --pattern "test_doc_*.md" --outdir entropy_plots
"""

import os
import glob
import math
import argparse
import csv
from collections import Counter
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


def save_csv(x, y, out_csv):
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["window_id", "entropy"])  # window id starts at 1
        for xi, yi in zip(x, y):
            writer.writerow([xi, yi])


def plot_and_save(x, y, title, out_png, figsize=(8, 4)):
    plt.figure(figsize=figsize)
    plt.plot(x, y, linewidth=1, label="entropy")
    # overlay fitted curve y = 9.6 * tanh(ln(x)/6)
    y_fit = [9.6 * math.tanh(math.log(xi) / 6.0) if xi > 0 else 0.0 for xi in x]
    plt.plot(x, y_fit, linestyle='--', color='orange', label='fit: 9.6*tanh(ln(x)/6)')
    plt.xscale("log")
    plt.xlabel("Window id (chars)")
    plt.ylabel("Shannon entropy (bits)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main(pattern="test_doc_*.md", outdir="entropy_plots", show=False):
    os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(pattern))
    if not files:
        print("No files found for pattern:", pattern)
        return

    results = []
    for path in files:
        print("Processing", path)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        entropies = compute_cumulative_entropies(text)
        x = list(range(1, len(entropies) + 1))
        results.append((path, x, entropies))

    for path, x, y in results:
        base = os.path.splitext(os.path.basename(path))[0]
        out_png = os.path.join(outdir, f"{base}.png")
        out_csv = os.path.join(outdir, f"{base}.csv")
        plot_and_save(x, y, base, out_png)
        save_csv(x, y, out_csv)
        print("Saved:", out_png, out_csv)

    # combined figure with subplots
    n = len(results)
    cols = 2
    rows = math.ceil(n / cols)
    plt.figure(figsize=(8 * cols, 4 * rows))
    for i, (path, x, y) in enumerate(results, start=1):
        ax = plt.subplot(rows, cols, i)
        ax.plot(x, y, label='entropy')
        # overlay fitted curve y = 9.6 * tanh(ln(x)/6)
        y_fit = [9.6 * math.tanh(math.log(xi) / 6.0) if xi > 0 else 0.0 for xi in x]
        ax.plot(x, y_fit, linestyle='--', color='orange', label='fit: 9.6*tanh(ln(x)/6)')
        ax.set_xscale("log")
        ax.set_title(os.path.basename(path))
        ax.set_xlabel("Window id (chars)")
        ax.set_ylabel("Shannon entropy (bits)")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    combined_png = os.path.join(outdir, "combined.png")
    plt.savefig(combined_png)
    plt.close()
    print("Saved combined figure:", combined_png)

    if show:
        # If show was requested, open the combined figure interactively
        try:
            import subprocess
            subprocess.run(["python", "-c", "import webbrowser,sys;webbrowser.open('file://'+sys.argv[1])", combined_png])
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute cumulative window entropy and plot")
    parser.add_argument("--pattern", "-p", default="test_doc_*.md", help="Glob pattern to select files")
    parser.add_argument("--outdir", "-o", default="entropy_plots", help="Output directory")
    parser.add_argument("--show", action="store_true", help="Attempt to open combined figure after generation")
    args = parser.parse_args()
    main(pattern=args.pattern, outdir=args.outdir, show=args.show)
