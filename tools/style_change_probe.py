#!/usr/bin/env python3
"""
0A-007: Style Change Probe
Construct synthetic mixed texts (real+AIGC, AIGC+real, real+real, AIGC+AIGC)
and detect change-points using local entropy and other window-level features.

Usage:
    python tools/style_change_probe.py --pattern "test_doc_*.md"
"""

import os
import glob
import random
import argparse
import csv
import math
from collections import Counter

random.seed(42)


# ---- helpers ----


def classify_label(filename):
    base = os.path.splitext(os.path.basename(filename))[0].lower()
    if '_human' in base or '_real' in base:
        return 'real'
    if '_chatgpt' in base or '_aigc' in base:
        return 'aigc'
    return 'unknown'


def shannon_entropy(text):
    if not text:
        return 0.0
    total = len(text)
    counts = Counter(text)
    return -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())


def compression_ratio(text_bytes):
    """Quick zlib compression ratio for a text block."""
    import zlib
    if not text_bytes:
        return 1.0
    return len(zlib.compress(text_bytes, level=6)) / len(text_bytes)


def punctuation_ratio(text):
    if not text:
        return 0.0
    punc = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    return punc / len(text)


def avg_line_length(text):
    lines = [l for l in text.split('\n') if l.strip()]
    if not lines:
        return 0.0
    return sum(len(l) for l in lines) / len(lines)


# ---- synthetic mix construction ----


def build_mixes(file_data, max_per_type=10):
    """Build synthetic mixed texts.

    Returns list of mix dicts:
      file, source_a, source_b, boundary_char, label_a, label_b, text

    Limits to max_per_type mixes per type to keep output manageable.
    """
    real_files = [fd for fd in file_data if fd['label'] == 'real']
    aigc_files = [fd for fd in file_data if fd['label'] == 'aigc']

    if not real_files or not aigc_files:
        return []

    mixes = []
    idx = 0
    rng = random.Random(42)

    def add(a_list, b_list, label_a, label_b, limit):
        nonlocal idx
        count = 0
        indices = list(range(len(a_list)))
        rng.shuffle(indices)
        for ai in indices:
            a_fd = a_list[ai]
            b_indices = [j for j in range(len(b_list)) if b_list[j]['file'] != a_fd['file']]
            rng.shuffle(b_indices)
            for bi in b_indices:
                if count >= limit:
                    break
                b_fd = b_list[bi]
                a_text = a_fd['text']
                b_text = b_fd['text']
                mid_a = len(a_text) // 2
                mid_b = len(b_text) // 2
                mixed = a_text[:mid_a] + b_text[mid_b:]
                boundary = mid_a
                mixes.append({
                    'file': f'mix_{idx:04d}',
                    'source_a': a_fd['file'],
                    'source_b': b_fd['file'],
                    'boundary_char': boundary,
                    'label_a': label_a,
                    'label_b': label_b,
                    'text': mixed,
                })
                idx += 1
                count += 1
                if count >= limit:
                    break

    add(real_files, aigc_files, 'real', 'aigc', max_per_type)
    add(aigc_files, real_files, 'aigc', 'real', max_per_type)
    add(real_files, real_files, 'real', 'real', max_per_type)
    add(aigc_files, aigc_files, 'aigc', 'aigc', max_per_type)

    return mixes


def compute_window_features(text, window_size=600, stride=300):
    """Compute window-level features for change-point detection."""
    rows = []
    L = len(text)
    start = 0
    idx = 0
    while start < L:
        end = min(start + window_size, L)
        chunk = text[start:end]
        chunk_bytes = chunk.encode('utf-8')
        rows.append({
            'window_index': idx,
            'start_char': start,
            'end_char': end,
            'position': (start + end) / 2 / L if L else 0,
            'local_entropy': shannon_entropy(chunk),
            'compression_ratio': compression_ratio(chunk_bytes),
            'punctuation_ratio': punctuation_ratio(chunk),
            'avg_line_length': avg_line_length(chunk),
        })
        if end >= L:
            break
        start += stride
        idx += 1
    return rows


def detect_change_points(feature_rows, feature='local_entropy'):
    """Simple adjacent-window diff change-point detection.

    Returns list of (window_index, diff_score) sorted by diff descending.
    """
    scores = []
    for i in range(1, len(feature_rows)):
        diff = abs(feature_rows[i][feature] - feature_rows[i-1][feature])
        # also compute rolling mean diff
        left = feature_rows[i-1][feature]
        right = feature_rows[i][feature]
        scores.append({
            'change_window': i,
            'change_position': feature_rows[i]['position'],
            'diff_score': round(diff, 6),
            'left_value': round(left, 6),
            'right_value': round(right, 6),
            'feature': feature,
        })
    scores.sort(key=lambda x: x['diff_score'], reverse=True)
    return scores


def estimate_change_position(feature_rows, feature='local_entropy'):
    """Use the max-diff window's position as estimated change-point."""
    scores = detect_change_points(feature_rows, feature=feature)
    if not scores:
        return None, 0
    best = scores[0]
    return best['change_position'], best['diff_score']


# ---- main ----


def main(pattern='test_doc_*.md',
         data_dir='data',
         results_dir='results',
         reports_dir='reports',
         window_size=600,
         stride=300,
         max_per_type=10):

    os.makedirs(os.path.join(data_dir, '0A-007-synthetic-mixed'), exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # read files
    files = sorted(glob.glob(pattern))
    if not files:
        print('No files found:', pattern)
        return

    file_data = []
    for path in files:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        base = os.path.basename(path)
        file_data.append({
            'file': os.path.splitext(base)[0],
            'label': classify_label(base),
            'text': text,
        })

    # build synthetic mixes
    mixes = build_mixes(file_data, max_per_type=max_per_type)
    print(f'Constructed {len(mixes)} synthetic mixed texts')

    if not mixes:
        print('No mixes constructed.')
        return

    # save mixed texts and compute features
    all_change_rows = []
    all_feature_rows = []
    stats = []  # for report summary

    for mix in mixes:
        fname = mix['file']
        text = mix['text']

        # save mixed text
        mix_path = os.path.join(data_dir, '0A-007-synthetic-mixed', f'{fname}.md')
        with open(mix_path, 'w', encoding='utf-8') as f:
            f.write(text)

        # compute window features
        features = compute_window_features(text, window_size=window_size, stride=stride)

        # estimate change point for each feature
        true_boundary = mix['boundary_char'] / max(len(text), 1)

        for feat_name in ['local_entropy', 'compression_ratio', 'punctuation_ratio']:
            est_pos, score = estimate_change_position(features, feature=feat_name)
            error = abs(est_pos - true_boundary) if est_pos is not None else float('nan')
            all_change_rows.append({
                'file': fname,
                'source_a': mix['source_a'],
                'source_b': mix['source_b'],
                'label_a': mix['label_a'],
                'label_b': mix['label_b'],
                'true_boundary_char': mix['boundary_char'],
                'true_boundary_pos': round(true_boundary, 6),
                'feature': feat_name,
                'estimated_pos': round(est_pos, 6) if est_pos is not None else 0.5,
                'diff_score': round(score, 6),
                'position_error': round(error, 6),
            })

        # save feature rows
        for fr in features:
            all_feature_rows.append({
                'file': fname,
                **fr,
            })

        # collect stats
        stats.append({
            'file': fname,
            'type': f"{mix['label_a']}+{mix['label_b']}",
            'true_pos': round(true_boundary, 4),
            'len': len(text),
            'windows': len(features),
        })

    # --- save results ---

    # change-point summary
    cp_csv = os.path.join(results_dir, '0A-007-change-points.csv')
    cp_fields = [
        'file', 'source_a', 'source_b', 'label_a', 'label_b',
        'true_boundary_char', 'true_boundary_pos',
        'feature', 'estimated_pos', 'diff_score', 'position_error',
    ]
    with open(cp_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cp_fields)
        w.writeheader()
        w.writerows(all_change_rows)
    print('Saved:', cp_csv)

    # full feature table
    feat_csv = os.path.join(results_dir, '0A-007-window-features.csv')
    feat_fields = ['file', 'window_index', 'start_char', 'end_char', 'position',
                   'local_entropy', 'compression_ratio', 'punctuation_ratio', 'avg_line_length']
    with open(feat_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=feat_fields)
        w.writeheader()
        w.writerows(all_feature_rows)
    print('Saved:', feat_csv)

    # --- quick summary ---
    print(f'\n=== Change-Point Detection Summary (local_entropy) ===\n')
    cp_entropy = [r for r in all_change_rows if r['feature'] == 'local_entropy']
    cp_entropy.sort(key=lambda x: x['position_error'])

    for r in cp_entropy:
        flag = '[ok]' if r['position_error'] < 0.05 else ('[~]' if r['position_error'] < 0.15 else '[NO]')
        print(f'  {flag} {r["file"]:15s} '
              f'type={r["label_a"]}+{r["label_b"]:5s} '
              f'true={r["true_boundary_pos"]:.3f} '
              f'est={r["estimated_pos"]:.3f} '
              f'err={r["position_error"]:.4f} '
              f'diff={r["diff_score"]:.4f}')

    # per-type summary
    print(f'\n=== Error by Mix Type ===')
    from collections import defaultdict
    by_type = defaultdict(list)
    for r in cp_entropy:
        t = f"{r['label_a']}+{r['label_b']}"
        by_type[t].append(r['position_error'])
    for t, errs in sorted(by_type.items()):
        print(f'  {t:12s}  mean_error={sum(errs)/len(errs):.4f}  min={min(errs):.4f}  max={max(errs):.4f}')

    # false positive check on original (non-mixed) texts
    print(f'\n=== False Positive Check (unmixed originals) ===\n')
    for fd in file_data:
        features = compute_window_features(fd['text'], window_size=window_size, stride=stride)
        est_pos, score = estimate_change_position(features, feature='local_entropy')
        if features:
            fp_flag = '[FP]' if score > 0.5 else '[OK]'
            print(f'  {fp_flag} {fd["file"]:30s} max_diff={score:.4f}  windows={len(features)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Style change probe')
    parser.add_argument('--pattern', '-p', default='data/hc3_*.md')
    parser.add_argument('--data', default='data')
    parser.add_argument('--results', default='results')
    parser.add_argument('--reports', default='reports')
    parser.add_argument('--window-size', type=int, default=300)
    parser.add_argument('--stride', type=int, default=150)
    parser.add_argument('--max-per-type', type=int, default=10)
    args = parser.parse_args()
    main(pattern=args.pattern, data_dir=args.data,
         results_dir=args.results, reports_dir=args.reports,
         window_size=args.window_size, stride=args.stride,
         max_per_type=args.max_per_type)
