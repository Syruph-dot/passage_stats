# 0A 阶段实验索引

## 概述
使用 HC3-Chinese 语料 (20 human + 20 chatgpt 答案) 完成 8 项基准实验。

## 实验清单

| ID | 实验 | 关键结论 |
|----|------|---------|
| [0A-001](0A-001-data-and-encoding-audit.md) | 数据与编码审计 | 40 文件无编码异常；平均 582 字符；AIGC ASCII 占比 (20.5%) 高于 Human (12.8%) |
| [0A-002](0A-002-local-entropy-report.md) | 局部与多尺度熵 | Human 窗口熵 (6.0-7.2) 整体高于 AIGC (4.1-7.1)；短文本 (< 1000 字符) 限制滑窗分析 |
| [0A-003](0A-003-curve-similarity-report.md) | 熵曲线相似度 | human-human 最相似 (L2=0.31)；L2/Shape/DTW 几乎完全线性相关 (r > 0.99) |
| [0A-004](0A-004-compression-baselines-report.md) | 压缩基线 | NCD 值 0.79-0.89，标签区分力弱 (cross-same 差仅 0.02-0.03) |
| [0A-005](0A-005-writer-fingerprint.md) | 写手指纹 | 需人工填充 author_id 元数据方可执行 |
| [0A-006](0A-006-ai-baseline-report.md) | AI 指数基线 | **LOOCV acc=0.80, AUC=0.845, p=0.001** — 统计显著但样本量不足 |
| [0A-007](0A-007-style-change-probe-report.md) | 风格变化探测 | real+AIGC 变化点定位最佳 (mean err=0.164)；短文本限制窗口数量 |
| [0A-009](0A-009-reference-profiles.md) | 参考曲线档案 | Human 熵曲线 (6.47-6.76) > AIGC (6.16-6.56)；profile NN 准确率 67.5% |

## 核心发现

### 1. 统计上可区分
使用 9 维特征 (熵+压缩+文体) 的逻辑回归在 LOOCV 上达到 80% 准确率，置换检验 p=0.001，说明在此数据集上 human/AIGC 存在可检测差异。

### 2. 差异来源仍不明确
CHuman 和 AIGC 的 CJK/ASCII 比例系统性差异 (human 更倾向纯中文，AIGC 更多混入英文/数字) 可能是分类的主要信息源。

### 3. 单维度特征不够
- 压缩率无法区分 (acc=0.525)
- 局部熵均值虽有用 (acc=0.65) 但不够
- 需要多维融合才能达到实用水平

### 4. 短文本瓶颈
HC3 问答平均仅 582 字符，严重限制了所有基于窗口的分析方法。建议未来使用更长的连续文本 (5000+ 字符)。

## 方法论局限
- 40 样本的 LOOCV 方差极大
- HC3 众包人类答案可能并非"纯人类写作"
- 未控制主题/领域变量
- 无独立测试集
