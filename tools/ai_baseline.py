#!/usr/bin/env python3
"""
0A-006: AI Index Minimal Baseline
Train simple logistic regression on entropy + compression features
with leave-one-out cross-validation and permutation test.

Usage:
    python tools/ai_baseline.py
"""

import os
import glob
import argparse
import csv
import math
import random
import json
from collections import Counter, defaultdict

import numpy as np

random.seed(42)
np.random.seed(42)


# ---- Feature extraction ----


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


def extract_features(path):
    """Extract a feature vector from one text file."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    L = len(text)
    words = text.split()
    lines = text.split('\n')
    non_empty_lines = [l for l in lines if l.strip()]
    paras = [p for p in text.split('\n\n') if p.strip()]

    # 1. final cumulative entropy
    final_entropy = shannon_entropy(text)

    # 2. local entropy mean/std (quick slice-based estimate)
    window_size = min(600, L)
    stride = max(1, window_size // 2)
    local_ents = []
    start = 0
    while start < L:
        end = min(start + window_size, L)
        local_ents.append(shannon_entropy(text[start:end]))
        if end >= L:
            break
        start += stride

    local_mean = float(np.mean(local_ents)) if local_ents else 0
    local_std = float(np.std(local_ents)) if local_ents else 0

    # 3. derivative energy (sum of abs diffs of local entropy)
    deriv = [abs(local_ents[i] - local_ents[i-1]) for i in range(1, len(local_ents))]
    deriv_energy = float(np.sum(deriv)) if deriv else 0

    # 4. compression ratio (zlib)
    import zlib
    raw_bytes = text.encode('utf-8')
    comp_ratio = len(zlib.compress(raw_bytes, level=9)) / max(len(raw_bytes), 1)

    # 5. punctuation ratio
    punc = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    punc_ratio = punc / L if L else 0

    # 6. average line length
    avg_ll = sum(len(l) for l in non_empty_lines) / max(len(non_empty_lines), 1)

    # 7. paragraph length entropy
    para_lens = [len(p) for p in paras]
    if para_lens:
        para_ent = shannon_entropy(' '.join(str(x) for x in para_lens))
    else:
        para_ent = 0

    # 8. unique char ratio
    unique_ratio = len(set(text)) / max(L, 1)

    return {
        'file': os.path.splitext(os.path.basename(path))[0],
        'label': classify_label(path),
        'final_entropy': final_entropy,
        'local_entropy_mean': local_mean,
        'local_entropy_std': local_std,
        'derivative_energy': deriv_energy,
        'compression_ratio_zlib': comp_ratio,
        'punctuation_ratio': punc_ratio,
        'avg_line_length': avg_ll,
        'para_entropy': para_ent,
        'unique_ratio': unique_ratio,
        'char_count': L,
    }


# ---- Model ----


def sigmoid(x):
    x = np.clip(x, -100, 100)
    return 1.0 / (1.0 + np.exp(-x))


def logistic_regression_fit(X, y):
    """Fit logistic regression via scipy-less gradient descent."""
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    lr = 1.0
    for epoch in range(1000):
        z = X @ w + b
        p = sigmoid(z)
        grad_w = (X.T @ (p - y)) / n
        grad_b = np.mean(p - y)
        w -= lr * grad_w
        b -= lr * grad_b
        lr *= 0.99  # decay
    return w, b


def logistic_predict(X, w, b):
    return sigmoid(X @ w + b)


def leave_one_out(X, y, file_names):
    """LOOCV: train on N-1, predict the held-out sample."""
    n = len(y)
    predictions = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_train = X[mask]
        y_train = y[mask]
        w, b = logistic_regression_fit(X_train, y_train)
        score = logistic_predict(X[i:i+1], w, b)[0]
        pred_label = 'aigc' if score >= 0.5 else 'real'
        predictions.append({
            'file': file_names[i],
            'true_label': 'aigc' if y[i] == 1 else 'real',
            'pred_score': round(float(score), 6),
            'pred_label': pred_label,
            'fold': i,
        })
    return predictions


def evaluate(predictions):
    """Compute accuracy, AUC (approx) and return metrics."""
    n = len(predictions)
    correct = sum(1 for p in predictions if p['true_label'] == p['pred_label'])
    accuracy = correct / n if n else 0

    scores = [(p['pred_score'], 1 if p['true_label'] == 'aigc' else 0) for p in predictions]
    scores.sort(key=lambda x: x[0], reverse=True)

    # simple AUC via trapezoidal rule
    tpr_list, fpr_list = [0], [0]
    pos = sum(s[1] for s in scores)
    neg = n - pos
    tp, fp = 0, 0
    for score, true_label in scores:
        if true_label == 1:
            tp += 1
        else:
            fp += 1
        tpr_list.append(tp / pos if pos else 0)
        fpr_list.append(fp / neg if neg else 0)
    auc = np.trapz(tpr_list, fpr_list)

    return {
        'accuracy': round(accuracy, 4),
        'auc': round(auc, 4),
        'n_samples': n,
        'n_pos': pos,
        'n_neg': neg,
    }


def permutation_test(X, y, file_names, n_perm=1000):
    """Permutation test: shuffle labels and re-run LOOCV."""
    accuracies = []
    for seed in range(n_perm):
        rng = np.random.RandomState(seed)
        y_perm = y.copy()
        rng.shuffle(y_perm)
        preds = leave_one_out(X, y_perm, file_names)
        acc = sum(1 for p in preds if p['true_label'] == p['pred_label']) / len(preds)
        accuracies.append(acc)
    return np.array(accuracies)


# ---- Main ----


def main(pattern='test_doc_*.md', results_dir='results', reports_dir='reports',
         n_perm=1000):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    files = sorted(glob.glob(pattern))
    if not files:
        print('No files found:', pattern)
        return

    # extract features
    feature_list = []
    for path in files:
        feats = extract_features(path)
        feature_list.append(feats)
        print(f'  Extracted: {feats["file"]:30s}  label={feats["label"]:5s}  '
              f'H_final={feats["final_entropy"]:.3f}  zlib_ratio={feats["compression_ratio_zlib"]:.4f}')

    # Build X, y
    # Feature sets to test
    feature_sets = {
        'final_entropy': ['final_entropy'],
        'local_entropy': ['local_entropy_mean', 'local_entropy_std', 'derivative_energy'],
        'compression': ['compression_ratio_zlib'],
        'stylometry': ['punctuation_ratio', 'avg_line_length', 'para_entropy', 'unique_ratio'],
        'all': ['final_entropy', 'local_entropy_mean', 'local_entropy_std', 'derivative_energy',
                'compression_ratio_zlib', 'punctuation_ratio', 'avg_line_length',
                'para_entropy', 'unique_ratio'],
    }

    file_names = [f['file'] for f in feature_list]
    y = np.array([1 if f['label'] == 'aigc' else 0 for f in feature_list], dtype=float)

    all_predictions = []
    metric_rows = []

    for fs_name, fs_cols in feature_sets.items():
        X = np.array([[f[c] for c in fs_cols] for f in feature_list], dtype=float)
        # standardize
        X_mean = X.mean(axis=0, keepdims=True)
        X_std = X.std(axis=0, keepdims=True)
        X_std[X_std == 0] = 1
        X = (X - X_mean) / X_std

        # LOOCV
        preds = leave_one_out(X, y, file_names)
        for p in preds:
            p['feature_set'] = fs_name
        all_predictions.extend(preds)

        # evaluate
        metrics = evaluate(preds)
        metrics['feature_set'] = fs_name
        metric_rows.append(metrics)

        print(f'\n  [{fs_name:15s}]  acc={metrics["accuracy"]:.4f}  auc={metrics["auc"]:.4f}  '
              f'n={metrics["n_samples"]}')

    # permutation test (on 'all' features only)
    print(f'\n  Permutation test ({n_perm} shuffles, feature_set=all)...')
    perm_acc = permutation_test(X, y, file_names, n_perm=n_perm)
    observed_acc = [m for m in metric_rows if m['feature_set'] == 'all'][0]['accuracy']
    p_value = float(np.mean(perm_acc >= observed_acc))
    print(f'  Observed acc={observed_acc:.4f}, permuted acc mean={perm_acc.mean():.4f}, '
          f'p={p_value:.4f}')

    # add permutation result to metrics
    metric_rows.append({
        'feature_set': 'permutation_test_all',
        'metric': 'p_value',
        'value': p_value,
        'n_samples': len(files),
        'notes': f'{n_perm} permutations, observed acc={observed_acc}'
    })

    # ---- save results ----

    pred_csv = os.path.join(results_dir, '0A-006-ai-baseline-predictions.csv')
    pred_fields = ['file', 'true_label', 'pred_score', 'pred_label', 'fold', 'feature_set']
    with open(pred_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=pred_fields)
        w.writeheader()
        w.writerows(all_predictions)
    print('Saved:', pred_csv)

    metrics_csv = os.path.join(results_dir, '0A-006-ai-baseline-metrics.csv')
    met_fields = ['feature_set', 'accuracy', 'auc', 'n_samples', 'n_pos', 'n_neg']
    with open(metrics_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=met_fields)
        w.writeheader()
        for r in metric_rows:
            if 'metric' not in r:
                w.writerow({k: r.get(k, '') for k in met_fields})
    print('Saved:', metrics_csv)

    # final verdict
    print(f'\n=== Verdict ===')
    print(f'LOOCV accuracy (all features): {observed_acc:.4f}')
    print(f'Permutation p-value: {p_value:.4f}')
    if p_value < 0.05:
        print('-> Result is statistically significant at p<0.05')
    else:
        print('-> Result is NOT statistically significant at p<0.05')
    print(f'\nIMPORTANT: With only {len(files)} samples, LOOCV is highly unstable.')
    print('These results cannot be generalized as "AI detection works."')
    print('See report for proper caveats.')

    # print prediction details
    print(f'\n=== Predictions (all features) ===')
    all_preds = [p for p in all_predictions if p['feature_set'] == 'all']
    for p in all_preds:
        mark = '[ok]' if p['true_label'] == p['pred_label'] else '[NO]'
        print(f'  {mark} {p["file"]:30s} true={p["true_label"]:5s}  '
              f'pred={p["pred_label"]:5s}  score={p["pred_score"]:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AI index minimal baseline')
    parser.add_argument('--pattern', '-p', default='test_doc_*.md')
    parser.add_argument('--results', default='results')
    parser.add_argument('--reports', default='reports')
    parser.add_argument('--n-perm', type=int, default=1000,
                        help='Number of permutations for significance test')
    args = parser.parse_args()
    main(pattern=args.pattern, results_dir=args.results,
         reports_dir=args.reports, n_perm=args.n_perm)
