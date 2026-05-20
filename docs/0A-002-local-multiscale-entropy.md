# 0A-002 工单：局部窗口与多尺度熵曲线

## 类型

AFK，可与 `0A-001`、`0A-004` 并行。

## 目标

把当前前缀累计熵曲线扩展为局部窗口熵和多尺度熵曲线，使曲线能观察局部风格变化，而不是被前文累计分布稀释。

## 背景

当前 `compute_cumulative_entropies(text)` 计算的是：

```text
H(1:n)
```

这适合看“随文本长度增长，字符分布估计如何收敛”，但不适合看文章中段落之间的风格差异。后续写手指纹和 AI 插入检测更需要：

```text
H(window_i)
```

## 输入

- `test_doc_*.md`
- `0A-001` 的白名单文件，若尚未完成则先支持现有 glob。

## 建议实现

创建或改造脚本：

- `entropy_windows.py` 保留当前累计模式。
- 新增 `local_entropy_windows.py` 或在 CLI 中加入 `--mode cumulative|local|multiscale`。

局部窗口参数：

- `--window-size`：默认 600 字符。
- `--stride`：默认 300 字符。
- `--unit`：先支持 `char`，后续扩展 `token`、`char_ngram`。
- `--normalize`：是否把窗口位置归一化到 `[0,1]`。

多尺度窗口：

- 300 字符。
- 600 字符。
- 1200 字符。

输出格式：

```csv
file,label,mode,unit,window_size,stride,window_index,start,end,position,entropy,unique_count,total_count
```

## 验收标准

- 生成 `results/0A-002-local-entropy.csv`。
- 生成每个文件的局部熵图和多尺度对照图。
- 报告 `reports/0A-002-local-multiscale-entropy.md` 必须比较累计熵与局部熵的差异。
- 必须说明短文本窗口不足时如何处理。

## 可并行性

该工单输出的 CSV 是 `0A-003`、`0A-005`、`0A-006` 的主要输入。算法开发可独立进行，但最终应接入 `0A-001` 的数据白名单。

## 主要风险

- 窗口太小会导致熵估计方差过大。
- 窗口太大会抹平段落级变化。
- 字符级窗口对主题词和专名敏感，后续需要 token/ngram 对照。

