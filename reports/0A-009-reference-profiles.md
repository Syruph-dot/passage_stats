# 0A-009 人类与AI标准参考曲线报告

## 概述
基于 HC3 语料 (20 human + 20 AIGC) 建立的标准化参考档案。

## 熵曲线特征

| 档案 | 文件数 | 有效曲线 | 均值范围 |
|------|--------|---------|---------|
| Human | 20 | 20 | 6.469 - 6.763 bits |
| AIGC | 20 | 20 | 6.159 - 6.556 bits |

## 标量特征对比

| 特征 | Human (mean +/- std) | AIGC (mean +/- std) | 差异效应量 (z) |
|------|---------------------|---------------------|----------------|
| final_entropy | 7.120 +/- 0.288 | 6.633 +/- 0.724 | +0.625 |
| local_entropy_mean | 7.011 +/- 0.206 | 6.605 +/- 0.776 | +0.505 |
| local_entropy_std | 0.041 +/- 0.080 | 0.032 +/- 0.076 | +0.079 |
| compression_ratio_zlib | 0.594 +/- 0.065 | 0.568 +/- 0.045 | +0.330 |
| punctuation_ratio | 0.094 +/- 0.024 | 0.083 +/- 0.023 | +0.309 |
| avg_line_length | 205.767 +/- 115.660 | 175.533 +/- 126.341 | +0.177 |
| unique_ratio | 0.405 +/- 0.083 | 0.379 +/- 0.122 | +0.176 |
| para_entropy | 2.587 +/- 0.214 | 2.351 +/- 0.272 | +0.681 |

## 自分类验证
Profile nearest-neighbor 准确率: **0.6750** (27/40)

## 使用方法
参考档案保存在 `reference_profiles\reference_profiles.json`，可用于新文本的对比分析：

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
1. Human 的局部熵均值 (7.011) 高于 AIGC (6.605)
2. Human 的压缩比 (0.594) 高于 AIGC (0.568)
3. Profile 自分类准确率 67.5%，略低于逻辑回归 LOOCV (80%)，说明简单最近邻不如加权分类
