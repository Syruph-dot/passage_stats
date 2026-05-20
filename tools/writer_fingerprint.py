#!/usr/bin/env python3
"""
0A-005: Writer Fingerprint Minimal Verification
Construct pairwise same-author vs different-author verification using
entropy, compression, and stylometry features.

Requires: metadata/corpus_manifest.csv with author_id filled in.

Usage:
    python tools/writer_fingerprint.py --manifest metadata/corpus_manifest.csv
"""

import os
import argparse
import csv
import math
import itertools
import json
from collections import defaultdict, Counter

import numpy as np


# ---- helpers ----


def shannon_entropy(text):
    if not text:
        return 0.0
    total = len(text)
    counts = Counter(text)
    return -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())


def extract_author_text_features(text):
    """Extract feature vector from a text for author comparison."""
    L = len(text)
    words = text.split()
    lines = text.split('\n')
    non_empty = [l for l in lines if l.strip()]
    paras = [p for p in text.split('\n\n') if p.strip()]

    feats = {}
    feats['char_count'] = L
    feats['word_count'] = len(words)
    feats['final_entropy'] = shannon_entropy(text)

    # local entropy stats
    ws = min(600, L)
    stride = max(1, ws // 2)
    local_ents = []
    start = 0
    while start < L:
        end = min(start + ws, L)
        local_ents.append(shannon_entropy(text[start:end]))
        if end >= L:
            break
        start += stride
    feats['local_entropy_mean'] = float(np.mean(local_ents)) if local_ents else 0
    feats['local_entropy_std'] = float(np.std(local_ents)) if local_ents else 0

    # derivative energy
    deriv = [abs(local_ents[i] - local_ents[i-1]) for i in range(1, len(local_ents))]
    feats['derivative_energy'] = float(np.sum(deriv)) if deriv else 0

    # compression ratio
    import zlib
    raw = text.encode('utf-8')
    feats['compression_ratio'] = len(zlib.compress(raw, level=9)) / max(len(raw), 1)

    # punctuation ratio
    feats['punctuation_ratio'] = sum(1 for ch in text if not ch.isalnum() and not ch.isspace()) / max(L, 1)

    # avg line / sentence length
    feats['avg_line_length'] = sum(len(l) for l in non_empty) / max(len(non_empty), 1)
    feats['avg_paragraph_length'] = sum(len(p) for p in paras) / max(len(paras), 1)

    # entropy of paragraph lengths
    feats['para_entropy'] = shannon_entropy(' '.join(str(len(p)) for p in paras))

    # unique char ratio
    feats['unique_ratio'] = len(set(text)) / max(L, 1)

    return feats


def feature_distance(f_a, f_b, feature_cols):
    """Normalized L2 distance on selected feature columns."""
    diff_sum = 0
    count = 0
    for col in feature_cols:
        v_a = f_a.get(col, 0)
        v_b = f_b.get(col, 0)
        # naive normalization by mean of abs values
        scale = max(abs(v_a), abs(v_b), 1e-10)
        diff_sum += ((v_a - v_b) / scale) ** 2
        count += 1
    return math.sqrt(diff_sum / count) if count else 0


def read_manifest(path):
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)


# ---- main ----


def main(manifest_path, pattern='test_doc_*.md',
         results_dir='results', reports_dir='reports'):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # read manifest
    manifest = read_manifest(manifest_path)
    if not manifest:
        print('Empty or missing manifest:', manifest_path)
        print(f'Please fill in metadata/corpus_manifest.csv with author_id values.')
        return

    # check for unknown author_ids
    unknowns = [r['file'] for r in manifest if r.get('author_id', '').strip() in ('', 'unknown')]
    if unknowns:
        print(f'WARNING: {len(unknowns)} files have unknown author_id:')
        for f in unknowns:
            print(f'  - {f}')
        print('Please update metadata/corpus_manifest.csv first.')
        # still proceed but warn

    # map file -> author_id
    file_to_author = {}
    file_to_label = {}
    for r in manifest:
        base = os.path.splitext(r['file'])[0] if r['file'].endswith('.md') else r['file']
        file_to_author[base] = r.get('author_id', 'unknown')
        file_to_label[base] = r.get('label', 'unknown')

    # read texts and extract features
    import glob
    md_files = sorted(glob.glob(pattern))
    if not md_files:
        print('No files found:', pattern)
        return

    features = {}
    for path in md_files:
        base = os.path.splitext(os.path.basename(path))[0]
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        features[base] = extract_author_text_features(text)
        author = file_to_author.get(base, 'unknown')
        print(f'  {base:30s} author={author:10s}  H_final={features[base]["final_entropy"]:.3f}')

    # feature sets
    feature_sets = {
        'entropy_only': ['final_entropy', 'local_entropy_mean', 'local_entropy_std', 'derivative_energy'],
        'compression_only': ['compression_ratio'],
        'stylometry': ['punctuation_ratio', 'avg_line_length', 'avg_paragraph_length',
                       'para_entropy', 'unique_ratio'],
        'all': ['final_entropy', 'local_entropy_mean', 'local_entropy_std', 'derivative_energy',
                'compression_ratio', 'punctuation_ratio', 'avg_line_length',
                'avg_paragraph_length', 'para_entropy', 'unique_ratio'],
    }

    all_pair_rows = []

    # pairwise comparisons
    for f_a, f_b in itertools.combinations(sorted(features.keys()), 2):
        auth_a = file_to_author.get(f_a, 'unknown')
        auth_b = file_to_author.get(f_b, 'unknown')
        same_author = (auth_a == auth_b) and (auth_a != 'unknown')

        for fs_name, fs_cols in feature_sets.items():
            d = feature_distance(features[f_a], features[f_b], fs_cols)
            all_pair_rows.append({
                'file_a': f_a,
                'file_b': f_b,
                'author_a': auth_a,
                'author_b': auth_b,
                'same_author': str(same_author),
                'label_a': file_to_label.get(f_a, ''),
                'label_b': file_to_label.get(f_b, ''),
                'feature_set': fs_name,
                'distance': round(d, 6),
            })

    # write CSV
    pair_csv = os.path.join(results_dir, '0A-005-author-verification-pairs.csv')
    pair_fields = ['file_a', 'file_b', 'author_a', 'author_b', 'same_author',
                   'label_a', 'label_b', 'feature_set', 'distance']
    with open(pair_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=pair_fields)
        w.writeheader()
        w.writerows(all_pair_rows)
    print('\nSaved:', pair_csv)

    # summary
    print(f'\n=== Same-Author vs Different-Author Distances ===')
    for fs_name in feature_sets:
        same_d = [r['distance'] for r in all_pair_rows
                  if r['feature_set'] == fs_name and r['same_author'] == 'True']
        diff_d = [r['distance'] for r in all_pair_rows
                  if r['feature_set'] == fs_name and r['same_author'] == 'False']
        unknown_d = [r['distance'] for r in all_pair_rows
                     if r['feature_set'] == fs_name and r['same_author'] not in ('True', 'true')]

        print(f'\n  [{fs_name:20s}]')
        if same_d:
            print(f'    same_author:  mean={np.mean(same_d):.4f}  std={np.std(same_d):.4f}  n={len(same_d)}')
        else:
            print(f'    same_author:  N/A (no labeled same-author pairs)')
        if diff_d:
            print(f'    diff_author:  mean={np.mean(diff_d):.4f}  std={np.std(diff_d):.4f}  n={len(diff_d)}')
        if unknown_d:
            print(f'    unknown:      mean={np.mean(unknown_d):.4f}  std={np.std(unknown_d):.4f}  n={len(unknown_d)}')

    print(f'\nNote: Requires metadata/corpus_manifest.csv with author_id filled in.')
    print(f'Currently {len(unknowns)} files have unknown author_id.')
    print(f'Open metadata/corpus_manifest.csv and add author_id values.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Writer fingerprint verification')
    parser.add_argument('--manifest', '-m', default='metadata/corpus_manifest.csv')
    parser.add_argument('--pattern', '-p', default='data/hc3_*.md')
    parser.add_argument('--results', default='results')
    parser.add_argument('--reports', default='reports')
    args = parser.parse_args()
    main(manifest_path=args.manifest, pattern=args.pattern,
         results_dir=args.results, reports_dir=args.reports)
