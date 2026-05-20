# 0A-007 工单：混合写作与风格突变探针

## 类型

AFK，可在 `0A-002` 完成后启动。

## 目标

验证局部熵、压缩率和 stylometry 特征能否发现文本内部的风格突变，为后续“AI 插入段落”“多作者混写”“人工润色边界”研究做准备。

## 输入

- `0A-002` 局部窗口曲线。
- 现有 `real` 和 `aigc` 文本。

## 人工构造数据

构造拼接文本：

```text
real_prefix + aigc_suffix
aigc_prefix + real_suffix
real_a + real_b
aigc_a + aigc_b
```

记录真实切换点：

```csv
file,source_a,source_b,boundary_char,label_a,label_b
```

## 方法

对每个窗口计算特征向量：

- local entropy。
- local compression ratio。
- punctuation ratio。
- average sentence/line length。

再使用简单 change-point 方法：

- 相邻窗口差分峰值。
- rolling mean 差异。
- 可选 CUSUM。

## 输出

- `data/0A-007-synthetic-mixed/`
- `results/0A-007-change-points.csv`
- `reports/0A-007-style-change-probe.md`

## 验收标准

- 至少构造 12 个混合样本。
- 报告切换点定位误差，单位为字符或窗口数。
- 报告误报率：对未拼接原文检测出多少伪切换点。
- 至少画出 3 个成功案例和 3 个失败案例。

## 可并行性

依赖 `0A-002` 的局部窗口特征。无需等待 `0A-005` 或 `0A-006`。

## 主要风险

- 人工拼接边界太明显，容易高估方法效果。
- 真实 AI 润色可能是渐变，不是清晰切换点。
- 主题切换也会造成统计突变。

