# 0A-005 工单：写手指纹最小验证

## 类型

HITL + AFK。需要人工补充作者 ID 或确认现有样本来源。

## 目标

验证“同一写手的熵/压缩/stylometry 特征是否比不同写手更相似”。这是 AI 指数之前更稳健的中间目标。

## 背景

当前文件名只有 `real` / `aigc`，没有作者 ID。如果不知道作者，无法验证写手指纹。该工单第一步是建立元数据。

## 输入

- `test_doc_*.md`
- 人工维护的 `metadata/corpus_manifest.csv`
- `0A-002` 局部熵特征。
- `0A-003` 曲线距离。
- `0A-004` 压缩特征。

## 元数据格式

建议创建：

```csv
file,label,author_id,topic,genre,source,created_at,notes
```

`author_id` 可以先使用匿名编号，例如 `human_a`、`human_b`、`ai_qwen_1`。

## 实验任务

构造 pairwise verification：

```text
输入：两篇文本
输出：same_author / different_author
```

特征：

- 熵曲线距离。
- JS 窗口分布距离。
- NCD。
- 压缩率差。
- 句长/段长/标点比例差。

评估：

- accuracy。
- AUC。
- EER。
- 同作者距离分布 vs 不同作者距离分布。

## 验收标准

- 生成 `metadata/corpus_manifest.csv`。
- 生成 `results/0A-005-author-verification-pairs.csv`。
- 生成 `reports/0A-005-minimal-writer-fingerprint.md`。
- 报告必须明确当前样本是否足够支持作者验证。
- 如果样本不足，报告要给出最小补数方案，例如每个作者至少 5 篇、每篇至少 1000 字。

## 可并行性

算法部分可在无作者 ID 时先开发；正式结论必须等待元数据补齐。

## 主要风险

- 主题差异可能伪装成作者差异。
- AI 样本的 `author_id` 应区分模型、提示词、温度和后处理方式。
- 同一作者不同体裁可能比不同作者同体裁更远。

