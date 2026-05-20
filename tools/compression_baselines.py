#!/usr/bin/env python3
"""
0A-004: Compression Distance Baseline
Compute single-file compression stats and pairwise Normalized Compression Distance (NCD)
using zlib, bz2, and lzma.

Usage:
    python tools/compression_baselines.py --pattern "test_doc_*.md"
"""

import os
import glob
import argparse
import csv
import zlib
import bz2
import lzma
import itertools


def compressed_size(data, compressor):
    """Return compressed size in bytes."""
    if compressor == 'zlib':
        return len(zlib.compress(data, level=9))
    elif compressor == 'bz2':
        return len(bz2.compress(data, compresslevel=9))
    elif compressor == 'lzma':
        return len(lzma.compress(data, preset=9))
    else:
        raise ValueError(f'Unknown compressor: {compressor}')


def ncd(x, y, compressor_func):
    """Normalized Compression Distance.

    NCD(x,y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))
    Uses b'<SEP>' as separator to avoid boundary smearing.
    """
    cx = len(compressor_func(x))
    cy = len(compressor_func(y))
    cxy = len(compressor_func(x + b'<SEP>' + y))
    return (cxy - min(cx, cy)) / max(cx, cy)


def classify_label(filename):
    base = os.path.splitext(os.path.basename(filename))[0].lower()
    if '_human' in base or '_real' in base:
        return 'real'
    if '_chatgpt' in base or '_aigc' in base:
        return 'aigc'
    return 'unknown'


def main(pattern='test_doc_*.md', results_dir='results', reports_dir='reports'):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    files = sorted(glob.glob(pattern))
    if not files:
        print('No files found for pattern:', pattern)
        return

    compressors = {
        'zlib': lambda d: zlib.compress(d, level=9),
        'bz2': lambda d: bz2.compress(d, compresslevel=9),
        'lzma': lambda d: lzma.compress(d, preset=9),
    }

    # read all files
    file_data = []
    for path in files:
        with open(path, 'rb') as f:
            raw = f.read()
        base = os.path.basename(path)
        file_data.append({
            'path': path,
            'file': os.path.splitext(base)[0],
            'label': classify_label(base),
            'raw': raw,
            'raw_size': len(raw),
        })
        print(f'  Read {os.path.basename(path)}  ({len(raw)} bytes)')

    # --- single-file compression features ---
    feature_rows = []
    for fd in file_data:
        for cname, cfunc in compressors.items():
            cs = len(cfunc(fd['raw']))
            feature_rows.append({
                'file': fd['file'],
                'label': fd['label'],
                'compressor': cname,
                'raw_size': fd['raw_size'],
                'compressed_size': cs,
                'compression_ratio': round(cs / fd['raw_size'], 6),
            })
    feature_csv = os.path.join(results_dir, '0A-004-compression-features.csv')
    with open(feature_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=[
            'file', 'label', 'compressor', 'raw_size', 'compressed_size', 'compression_ratio'])
        w.writeheader()
        w.writerows(feature_rows)
    print('Saved:', feature_csv)

    # --- pairwise NCD ---
    ncd_rows = []
    for (a, b) in itertools.combinations(file_data, 2):
        for cname, cfunc in compressors.items():
            d = ncd(a['raw'], b['raw'], cfunc)
            ncd_rows.append({
                'file_a': a['file'],
                'file_b': b['file'],
                'label_a': a['label'],
                'label_b': b['label'],
                'compressor': cname,
                'ncd': round(d, 6),
            })
    ncd_csv = os.path.join(results_dir, '0A-004-ncd-pairwise.csv')
    with open(ncd_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=[
            'file_a', 'file_b', 'label_a', 'label_b', 'compressor', 'ncd'])
        w.writeheader()
        w.writerows(ncd_rows)
    print('Saved:', ncd_csv)

    # --- brief summary ---
    print(f'\n=== Compression Ratios (zlib) ===')
    for r in feature_rows:
        if r['compressor'] == 'zlib':
            print(f'  {r["file"]:30s}  ratio={r["compression_ratio"]:.4f}')

    print(f'\n=== NCD (zlib) sorted ===')
    zlib_ncd = [r for r in ncd_rows if r['compressor'] == 'zlib']
    zlib_ncd.sort(key=lambda x: x['ncd'])
    for r in zlib_ncd:
        rel = 'same' if r['label_a'] == r['label_b'] else 'diff'
        print(f'  {r["file_a"]:20s} vs {r["file_b"]:20s}  [{rel}]  NCD={r["ncd"]:.6f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compression baselines')
    parser.add_argument('--pattern', '-p', default='data/hc3_*.md')
    parser.add_argument('--results', default='results')
    parser.add_argument('--reports', default='reports')
    args = parser.parse_args()
    main(pattern=args.pattern, results_dir=args.results, reports_dir=args.reports)
