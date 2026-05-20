# 0A-004 工单：压缩距离 baseline

## 类型

AFK，可独立执行。

## 目标

建立压缩率、LZ complexity 和 Normalized Compression Distance baseline，检验熵曲线方法是否真的提供额外信息。

## 背景

压缩方法天然接近信息论文本相似度。相关文献中，压缩器曾用于语言树、作者归因和通用聚类。若简单压缩距离已经优于熵曲线，则后续研究应把熵曲线定位为可解释补充，而不是主判别器。

## 输入

- `test_doc_*.md`
- `0A-001` 白名单。

## 建议实现

创建：

- `compression_baselines.py`

压缩器至少包含：

- `zlib`
- `bz2`
- `lzma`

单文件特征：

```text
compressed_size
raw_size
compression_ratio = compressed_size / raw_size
```

成对距离：

```text
NCD(x,y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))
```

其中 `xy` 应使用明确分隔符连接，避免边界粘连。

## 输出

```csv
file,label,compressor,raw_size,compressed_size,compression_ratio
```

```csv
file_a,file_b,label_a,label_b,compressor,ncd
```

## 验收标准

- 生成 `results/0A-004-compression-features.csv`。
- 生成 `results/0A-004-ncd-pairwise.csv`。
- 生成 `reports/0A-004-compression-baselines.md`。
- 报告必须比较不同压缩器的排序一致性。
- 报告必须和 `0A-003` 的熵曲线距离做初步对比。

## 可并行性

该工单不依赖 `0A-002`。完成后可作为 `0A-005`、`0A-006` 的 baseline 特征。

## 主要风险

- NCD 对文本长度敏感，短文本和长文本混合比较要谨慎。
- 压缩器可能捕捉格式模板，而不是作者风格。
- Markdown 标题、列表、引用格式可能成为伪信号。

