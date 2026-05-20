# 0A-006 工单：AI 指数最小 baseline

## 类型

AFK，但结论需要人工审阅表述。

## 目标

构造一个最小 AI 文本分类 baseline，用于检验熵/压缩特征在当前数据上是否有任何可泛化信号。该工单不产出最终“AI 指数”，只产出校准前的 baseline。

## 输入

- `0A-001` 白名单。
- `0A-002` 局部熵特征。
- `0A-003` 曲线距离或聚合特征。
- `0A-004` 压缩特征。

## 特征集合

最小特征：

- final cumulative entropy。
- local entropy mean。
- local entropy std。
- local entropy derivative energy。
- compression_ratio_zlib。
- compression_ratio_lzma。
- punctuation_ratio。
- average_line_length。
- paragraph_length_entropy。

## 模型

由于样本极少，第一版只允许简单模型：

- Logistic regression。
- Leave-one-out cross validation。
- Permutation test。

禁止在当前 7 个样本上训练复杂模型并宣称有效。

## 输出

```csv
file,label,pred_score,pred_label,fold,feature_set
```

```csv
feature_set,metric,value,n_samples,notes
```

## 验收标准

- 生成 `results/0A-006-ai-baseline-predictions.csv`。
- 生成 `results/0A-006-ai-baseline-metrics.csv`。
- 生成 `reports/0A-006-minimal-ai-index-baseline.md`。
- 报告必须包含随机标签 permutation baseline。
- 报告必须包含“当前结果不能作为真实 AI 检测器”的限制声明，除非样本规模和外部验证已经补齐。

## 可并行性

依赖 `0A-002` 和 `0A-004` 的特征输出。可以先用旧累计熵和压缩特征做冒烟测试。

## 主要风险

- 当前样本量太小，leave-one-out 也高度不稳定。
- AI 与真人文本主题/长度不同会造成伪分类。
- 训练集内表现没有研究价值，必须有样本外或至少交叉验证。

