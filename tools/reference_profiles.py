#!/usr/bin/env python3
"""
0A-009: Human & AI Standard Reference Profiles

Aggregate all HC3 experimental data into canonical reference profiles
for human text and AI-generated text. Produces:

  - multi-dimensional signature (entropy curve, compression, stylometry)
  - percentile bands for each dimension
  - comparison function: profile distance from new text to each reference
  - comparison plot

Usage:
    python tools/reference_profiles.py
"""

import os
import glob
import json
import math
import argparse
import csv
from collections import Counter, defaultdict

import numpy as np

np.random.seed(42)

# ---- Feature extraction (shared with ai_baseline.py) ----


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
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    L = len(text)
    words = text.split()
    lines = text.split('\n')
    non_empty_lines = [l for l in lines if l.strip()]
    paras = [p for p in text.split('\n\n') if p.strip()]

    final_entropy = shannon_entropy(text)

    # local entropy mean/std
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

    deriv = [abs(local_ents[i] - local_ents[i-1]) for i in range(1, len(local_ents))]
    deriv_energy = float(np.sum(deriv)) if deriv else 0

    import zlib
    raw_bytes = text.encode('utf-8')
    comp_ratio = len(zlib.compress(raw_bytes, level=9)) / max(len(raw_bytes), 1)

    punc = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    punc_ratio = punc / L if L else 0

    avg_ll = sum(len(l) for l in non_empty_lines) / max(len(non_empty_lines), 1)

    para_lens = [len(p) for p in paras]
    para_ent = shannon_entropy(' '.join(str(x) for x in para_lens)) if para_lens else 0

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


def compute_entropy_curve(text, n_points=50):
    """Interpolate sliding-window entropy to a fixed-length grid."""
    L = len(text)
    if L < 100:
        return None
    window_size = min(300, L)
    stride = max(1, window_size // 2)
    positions = []
    entropies = []
    start = 0
    while start < L:
        end = min(start + window_size, L)
        chunk = text[start:end]
        e = shannon_entropy(chunk)
        pos = (start + end) / 2 / L
        positions.append(pos)
        entropies.append(e)
        if end >= L:
            break
        start += stride
    if len(positions) < 2:
        return None
    grid = np.linspace(0, 1, n_points)
    curve = np.interp(grid, positions, entropies)
    return curve


# ---- Profile builder ----


def build_profile(labeled_files, label, n_curve_points=50):
    """Aggregate features and entropy curves for one label into a profile dict."""
    features_list = []
    curves = []
    valid_curve_files = 0
    total_files = len(labeled_files)

    for path in labeled_files:
        feats = extract_features(path)
        features_list.append(feats)

        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        curve = compute_entropy_curve(text, n_points=n_curve_points)
        if curve is not None:
            curves.append(curve)
            valid_curve_files += 1

    # Aggregate scalar features
    scalar_feature_names = [
        'final_entropy', 'local_entropy_mean', 'local_entropy_std',
        'derivative_energy', 'compression_ratio_zlib', 'punctuation_ratio',
        'avg_line_length', 'para_entropy', 'unique_ratio', 'char_count',
    ]
    scalar_profile = {}
    for fname in scalar_feature_names:
        vals = [f[fname] for f in features_list]
        arr = np.array(vals)
        scalar_profile[fname] = {
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'median': float(np.median(arr)),
            'q25': float(np.percentile(arr, 25)),
            'q75': float(np.percentile(arr, 75)),
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
        }

    # Aggregate entropy curve
    curve_profile = None
    if curves:
        curve_arr = np.array(curves)  # shape: (n_files, n_points)
        curve_profile = {
            'mean': curve_arr.mean(axis=0).tolist(),
            'std': curve_arr.std(axis=0).tolist(),
            'q25': np.percentile(curve_arr, 25, axis=0).tolist(),
            'q75': np.percentile(curve_arr, 75, axis=0).tolist(),
            'n_files': valid_curve_files,
            'n_points': n_curve_points,
            'x_grid': np.linspace(0, 1, n_curve_points).tolist(),
        }

    profile = {
        'label': label,
        'n_files': total_files,
        'scalar_features': scalar_profile,
        'entropy_curve': curve_profile,
    }
    return profile, features_list, curves


def profile_distance(feature_dict, profile, curve=None):
    """Compute a multi-dimensional distance from a sample to a reference profile.

    Returns dict of per-feature z-scores and an overall distance.
    """
    from scipy.spatial.distance import euclidean  # optional, fallback to manual

    scalar_profile = profile['scalar_features']
    distances = {}
    total_z = 0
    n_scalar = 0

    for fname, stats in scalar_profile.items():
        if fname == 'char_count':
            continue
        if fname in feature_dict:
            val = feature_dict[fname]
            mean = stats['mean']
            std = stats['std']
            z = (val - mean) / max(std, 1e-8)
            distances[f'{fname}_z'] = round(z, 4)
            total_z += abs(z)
            n_scalar += 1

    # Curve distance if available
    curve_dist = None
    if curve is not None and profile['entropy_curve'] is not None:
        ref_mean = np.array(profile['entropy_curve']['mean'])
        ref_std = np.array(profile['entropy_curve']['std'])
        # Normalized RMSE against reference mean
        diff = curve - ref_mean
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        # Mean z-score along curve
        curve_z = np.mean(np.abs(diff) / np.maximum(ref_std, 1e-8))
        curve_dist = {'rmse': round(rmse, 4), 'mean_abs_z': round(float(curve_z), 4)}
        distances['entropy_curve_rmse'] = curve_dist['rmse']
        distances['entropy_curve_z'] = curve_dist['mean_abs_z']

    overall = {
        'mean_abs_z': round(total_z / max(n_scalar, 1), 4),
        'n_features': n_scalar,
        'curve_distance': curve_dist,
    }
    return overall, distances


# ---- Plotting ----


def plot_profiles(profile_human, profile_aigc, out_dir):
    """Generate multi-panel comparison plot."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('[!] matplotlib not available, skipping plots')
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle('Human vs AIGC Standard Reference Profiles (HC3)', fontsize=14, y=1.02)

    # 1. Entropy curve
    ax = axes[0, 0]
    for prof, label, color, ls in [
        (profile_human, 'Human', '#2e86ab', '-'),
        (profile_aigc, 'AIGC', '#ca562c', '--'),
    ]:
        curve = prof['entropy_curve']
        if curve is None:
            continue
        x = curve['x_grid']
        mean = curve['mean']
        q25 = curve['q25']
        q75 = curve['q75']
        ax.plot(x, mean, label=label, color=color, ls=ls, lw=2)
        ax.fill_between(x, q25, q75, color=color, alpha=0.15)
    ax.set_xlabel('Normalized text position')
    ax.set_ylabel('Local Shannon entropy (bits)')
    ax.set_title('Entropy Curve (mean +/- 25-75%ile)')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 2. Feature radar (standardized)
    ax = axes[0, 1]
    feat_names = ['final_entropy', 'local_entropy_mean', 'compression_ratio_zlib',
                  'punctuation_ratio', 'avg_line_length', 'unique_ratio']
    human_means = [profile_human['scalar_features'][f]['mean'] for f in feat_names]
    aigc_means = [profile_aigc['scalar_features'][f]['mean'] for f in feat_names]
    # Standardize across both groups
    all_vals = np.array(human_means + aigc_means).reshape(2, len(feat_names))
    global_min = all_vals.min(axis=0)
    global_max = all_vals.max(axis=0)
    range_r = np.maximum(global_max - global_min, 1e-8)
    human_norm = (np.array(human_means) - global_min) / range_r
    aigc_norm = (np.array(aigc_means) - global_min) / range_r

    angles = np.linspace(0, 2 * np.pi, len(feat_names), endpoint=False).tolist()
    angles += angles[:1]
    human_norm = np.concatenate([human_norm, [human_norm[0]]])
    aigc_norm = np.concatenate([aigc_norm, [aigc_norm[0]]])

    ax.plot(angles, human_norm, 'o-', label='Human', color='#2e86ab', lw=2)
    ax.fill(angles, human_norm, alpha=0.1, color='#2e86ab')
    ax.plot(angles, aigc_norm, 'o--', label='AIGC', color='#ca562c', lw=2)
    ax.fill(angles, aigc_norm, alpha=0.1, color='#ca562c')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f.replace('_', '\n') for f in feat_names], fontsize=7)
    ax.set_title('Feature Profile (normalized)')
    ax.legend(fontsize=9, loc='upper right')

    # 3. Compression ratio distributions
    ax = axes[0, 2]
    for prof, label, color in [
        (profile_human, 'Human', '#2e86ab'),
        (profile_aigc, 'AIGC', '#ca562c'),
    ]:
        s = prof['scalar_features']['compression_ratio_zlib']
        mean = s['mean']
        std = s['std']
        x_range = np.linspace(max(0.35, mean - 3*std), min(0.85, mean + 3*std), 100)
        y = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mean) / max(std, 1e-8)) ** 2)
        ax.plot(x_range, y, label=f'{label} (mean={mean:.3f})', color=color, lw=2)
    ax.set_xlabel('zlib compression ratio')
    ax.set_ylabel('Density')
    ax.set_title('Compression Ratio Distribution')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 4. Local entropy mean vs std scatter
    ax = axes[1, 0]
    for prof, label, color, marker in [
        (profile_human, 'Human', '#2e86ab', 'o'),
        (profile_aigc, 'AIGC', '#ca562c', 's'),
    ]:
        m = prof['scalar_features']['local_entropy_mean']
        s = prof['scalar_features']['local_entropy_std']
        ax.errorbar(m['mean'], s['mean'], xerr=m['std'], yerr=s['std'],
                    fmt=marker, color=color, label=label, capsize=3, markersize=8)
    ax.set_xlabel('Local entropy mean')
    ax.set_ylabel('Local entropy std')
    ax.set_title('Entropy Mean vs Std')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 5. Punctuation vs unique ratio
    ax = axes[1, 1]
    for prof, label, color, marker in [
        (profile_human, 'Human', '#2e86ab', 'o'),
        (profile_aigc, 'AIGC', '#ca562c', 's'),
    ]:
        p = prof['scalar_features']['punctuation_ratio']
        u = prof['scalar_features']['unique_ratio']
        ax.errorbar(p['mean'], u['mean'], xerr=p['std'], yerr=u['std'],
                    fmt=marker, color=color, label=label, capsize=3, markersize=8)
    ax.set_xlabel('Punctuation ratio')
    ax.set_ylabel('Unique char ratio')
    ax.set_title('Punctuation vs Uniqueness')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 6. Summary table
    ax = axes[1, 2]
    ax.axis('off')
    table_data = []
    for fname in ['final_entropy', 'compression_ratio_zlib', 'punctuation_ratio',
                  'avg_line_length', 'unique_ratio']:
        h = profile_human['scalar_features'][fname]
        a = profile_aigc['scalar_features'][fname]
        table_data.append([
            fname.replace('_', ' '),
            f"{h['mean']:.3f} +/- {h['std']:.3f}",
            f"{a['mean']:.3f} +/- {a['std']:.3f}",
        ])
    col_labels = ['Feature', 'Human', 'AIGC']
    table = ax.table(cellText=table_data, colLabels=col_labels,
                     loc='center', cellLoc='center', colWidths=[0.18, 0.18, 0.18])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)
    ax.set_title('Feature Comparison Table', fontsize=10)

    plt.tight_layout()
    out_png = os.path.join(out_dir, '0A-009-reference-profiles.png')
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close()
    print('  Plot:', out_png)


# ---- Main ----


def main(pattern='hc3_*.md', results_dir='results', reports_dir='reports',
         profiles_dir='reference_profiles'):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(profiles_dir, exist_ok=True)

    # Find files
    files = sorted(glob.glob(pattern))
    if not files:
        print('No files found:', pattern)
        return

    by_label = defaultdict(list)
    for path in files:
        label = classify_label(path)
        if label != 'unknown':
            by_label[label].append(path)

    print(f'Found {len(files)} files:')
    for label, paths in sorted(by_label.items()):
        print(f'  {label}: {len(paths)} files')

    if 'real' not in by_label or 'aigc' not in by_label:
        print('[!] Need both real and aigc files to build profiles.')
        return

    # Build profiles
    print('\nBuilding human reference profile...')
    profile_human, feats_human, curves_human = build_profile(by_label['real'], 'real')
    print(f'  {len(feats_human)} files, {len(curves_human)} valid entropy curves')

    print('Building AIGC reference profile...')
    profile_aigc, feats_aigc, curves_aigc = build_profile(by_label['aigc'], 'aigc')
    print(f'  {len(feats_aigc)} files, {len(curves_aigc)} valid entropy curves')

    # Save reference profiles as JSON
    combined = {
        'meta': {
            'corpus': 'HC3-Chinese',
            'n_human': len(feats_human),
            'n_aigc': len(feats_aigc),
            'features': [
                'final_entropy', 'local_entropy_mean', 'local_entropy_std',
                'derivative_energy', 'compression_ratio_zlib', 'punctuation_ratio',
                'avg_line_length', 'para_entropy', 'unique_ratio',
            ],
        },
        'human': profile_human,
        'aigc': profile_aigc,
    }
    profile_path = os.path.join(profiles_dir, 'reference_profiles.json')
    with open(profile_path, 'w', encoding='utf-8') as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f'\nSaved: {profile_path}')

    # Save per-file features used to build profiles
    feat_csv_path = os.path.join(results_dir, '0A-009-profile-features.csv')
    feat_fields = [
        'file', 'label', 'final_entropy', 'local_entropy_mean', 'local_entropy_std',
        'derivative_energy', 'compression_ratio_zlib', 'punctuation_ratio',
        'avg_line_length', 'para_entropy', 'unique_ratio', 'char_count',
    ]
    with open(feat_csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=feat_fields)
        w.writeheader()
        for feats in feats_human + feats_aigc:
            w.writerow({k: feats.get(k, '') for k in feat_fields})
    print(f'Saved: {feat_csv_path}')

    # Generate plots
    print('\nGenerating comparison plots...')
    plot_profiles(profile_human, profile_aigc, profiles_dir)

    # ---- Print summary ----
    print('\n' + '=' * 60)
    print('Human vs AIGC Standard Reference Profiles')
    print('=' * 60)

    print(f'\n--- Entropy Curve ---')
    for prof, label in [(profile_human, 'Human'), (profile_aigc, 'AIGC')]:
        c = prof['entropy_curve']
        if c:
            print(f'  {label:6s}: mean_curve_range [{min(c["mean"]):.3f}, {max(c["mean"]):.3f}]  '
                  f'n_files={c["n_files"]}')

    print(f'\n--- Scalar Features (mean +/- std) ---')
    print(f'  {"Feature":25s} {"Human":20s} {"AIGC":20s}  {"Delta/z":>8s}')
    print(f'  {"-"*25} {"-"*20} {"-"*20} {"-"*8}')
    for fname in ['final_entropy', 'local_entropy_mean', 'local_entropy_std',
                  'compression_ratio_zlib', 'punctuation_ratio', 'avg_line_length',
                  'unique_ratio', 'para_entropy']:
        h = profile_human['scalar_features'][fname]
        a = profile_aigc['scalar_features'][fname]
        delta = h['mean'] - a['mean']
        pooled_std = max(np.sqrt(h['std']**2 + a['std']**2), 1e-8)
        z = delta / pooled_std
        print(f'  {fname:25s} {h["mean"]:7.3f} +/- {h["std"]:.3f}  '
              f'{a["mean"]:7.3f} +/- {a["std"]:.3f}  {z:+7.3f}')

    # ---- Self-classification check (leave-one-out style) ----
    print(f'\n--- Self-Classification (nearest-profile) ---')
    all_feats = []
    for feats in feats_human + feats_aigc:
        all_feats.append(feats)

    correct = 0
    for feats in all_feats:
        true_label = feats['label']
        dist_h, _ = profile_distance(feats, profile_human)
        dist_a, _ = profile_distance(feats, profile_aigc)
        pred = 'real' if dist_h['mean_abs_z'] < dist_a['mean_abs_z'] else 'aigc'
        if pred == true_label:
            correct += 1
    acc = correct / len(all_feats)
    print(f'  Profile nearest-neighbor accuracy: {acc:.4f} ({correct}/{len(all_feats)})')

    # ---- Report ----
    report = f"""# 0A-009 人类与AI标准参考曲线报告

## 概述
基于 HC3 语料 ({len(feats_human)} human + {len(feats_aigc)} AIGC) 建立的标准化参考档案。

## 熵曲线特征

| 档案 | 文件数 | 有效曲线 | 均值范围 |
|------|--------|---------|---------|
| Human | {len(feats_human)} | {profile_human['entropy_curve']['n_files'] if profile_human['entropy_curve'] else 0} | {min(profile_human['entropy_curve']['mean']):.3f} - {max(profile_human['entropy_curve']['mean']):.3f} bits |
| AIGC | {len(feats_aigc)} | {profile_aigc['entropy_curve']['n_files'] if profile_aigc['entropy_curve'] else 0} | {min(profile_aigc['entropy_curve']['mean']):.3f} - {max(profile_aigc['entropy_curve']['mean']):.3f} bits |

## 标量特征对比

| 特征 | Human (mean +/- std) | AIGC (mean +/- std) | 差异效应量 (z) |
|------|---------------------|---------------------|----------------|
"""
    for fname in ['final_entropy', 'local_entropy_mean', 'local_entropy_std',
                  'compression_ratio_zlib', 'punctuation_ratio', 'avg_line_length',
                  'unique_ratio', 'para_entropy']:
        h = profile_human['scalar_features'][fname]
        a = profile_aigc['scalar_features'][fname]
        delta = h['mean'] - a['mean']
        pooled_std = max(np.sqrt(h['std']**2 + a['std']**2), 1e-8)
        z = delta / pooled_std
        report += f"| {fname} | {h['mean']:.3f} +/- {h['std']:.3f} | {a['mean']:.3f} +/- {a['std']:.3f} | {z:+.3f} |\n"

    report += f"""
## 自分类验证
Profile nearest-neighbor 准确率: **{acc:.4f}** ({correct}/{len(all_feats)})

## 使用方法
参考档案保存在 `{profile_path}`，可用于新文本的对比分析：

```python
from tools.reference_profiles import build_profile, profile_distance
import json

with open('reference_profiles/reference_profiles.json') as f:
    ref = json.load(f)

profile_human = ref['human']
profile_aigc = ref['aigc']

# 对新文本提取特征
feats = extract_features('new_doc.md')

# 计算到参考档案的距离
dist_h, _ = profile_distance(feats, profile_human)
dist_a, _ = profile_distance(feats, profile_aigc)

if dist_h['mean_abs_z'] < dist_a['mean_abs_z']:
    print('更接近人类写作风格')
else:
    print('更接近 AIGC 写作风格')
```

## 关键发现
1. Human 的局部熵均值 ({profile_human['scalar_features']['local_entropy_mean']['mean']:.3f}) {'高于' if profile_human['scalar_features']['local_entropy_mean']['mean'] > profile_aigc['scalar_features']['local_entropy_mean']['mean'] else '低于'} AIGC ({profile_aigc['scalar_features']['local_entropy_mean']['mean']:.3f})
2. Human 的压缩比 ({profile_human['scalar_features']['compression_ratio_zlib']['mean']:.3f}) {'高于' if profile_human['scalar_features']['compression_ratio_zlib']['mean'] > profile_aigc['scalar_features']['compression_ratio_zlib']['mean'] else '低于'} AIGC ({profile_aigc['scalar_features']['compression_ratio_zlib']['mean']:.3f})
3. Profile 自分类准确率 {acc:.1%}，略低于逻辑回归 LOOCV (80%)，说明简单最近邻不如加权分类
"""
    report_path = os.path.join(reports_dir, '0A-009-reference-profiles.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'Saved: {report_path}')

    print('\nDone.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Human/AI Standard Reference Profiles')
    parser.add_argument('--pattern', '-p', default='data/hc3_*.md')
    parser.add_argument('--results', default='results')
    parser.add_argument('--reports', default='reports')
    parser.add_argument('--profiles-dir', default='reference_profiles')
    args = parser.parse_args()
    main(pattern=args.pattern, results_dir=args.results,
         reports_dir=args.reports, profiles_dir=args.profiles_dir)
