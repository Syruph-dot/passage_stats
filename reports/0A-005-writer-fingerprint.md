# 0A-005 写手指纹验证报告

## 状态: 需要人工干预 (HITL)

## 问题
验证同一作者的文本文档是否比不同作者的文档更相似，使用熵/压缩/文体特征。

## 所需数据
本实验需要 `metadata/corpus_manifest.csv` 中包含 `author_id` 字段。当前 HC3 语料的 `author_id` 全部为 "unknown"，无法执行。

## 前置条件
- [ ] 填写 `metadata/corpus_manifest.csv` 中的 `author_id` 字段
- [ ] 至少需要 2 位不同作者的文档方可执行

## 预期分析流程
```
python tools/writer_fingerprint.py
```

## 特征集
- entropy_only: 最终熵 + 局部熵均值/标准差 + 导数能量
- compression_only: zlib 压缩比
- stylometry: 标点比 + 平均行宽 + 段落熵 + 唯一字符比
- all: 以上全部 9 维

## 说明
同作者文本间的特征距离应小于不同作者间的特征距离。如果 HC3 数据中同一人工作者有多个答案，则可配对验证。
