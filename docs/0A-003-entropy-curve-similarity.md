# 0A-003 工单：熵曲线相似度函数

## 类型

AFK，依赖 `0A-002` 的曲线格式。

## 目标

实现并比较多个数学上合理的熵曲线相似度函数，为“写手指纹”和“AI 指数”提供可解释距离基础。

## 候选距离

### 1. L2 曲线距离

对归一化位置插值后的曲线 `h` 和 `g`：

```text
D_level = sqrt(mean_i (h_i - g_i)^2)
S_level = exp(-D_level^2 / tau)
```

### 2. 导数增强距离

```text
D_shape^2 =
  alpha * mean_i (h_i - g_i)^2
+ beta  * mean_i (Delta h_i - Delta g_i)^2
+ gamma * mean_i (Delta^2 h_i - Delta^2 g_i)^2
```

推荐初始参数：

```text
alpha = 1.0
beta = 0.5
gamma = 0.25
```

### 3. DTW 距离

用于段落结构不同步的文本：

```text
D_dtw = DTW(h, g)
S_dtw = exp(-D_dtw / tau)
```

### 4. JS 窗口分布距离

不只比较熵值，还比较每个窗口的符号分布：

```text
D_js = mean_i sqrt(JS(p_i, q_i))
```

## 输入

- `results/0A-002-local-entropy.csv`
- 可选：每个窗口的字符分布 JSONL。

## 建议实现

创建：

- `curve_similarity.py`

输出 pairwise 距离表：

```csv
file_a,file_b,label_a,label_b,relation,metric,distance,similarity,window_size,unit
```

`relation` 至少包含：

- `same_label`
- `different_label`
- 若后续有作者信息，扩展为 `same_author` / `different_author`

## 验收标准

- 生成 `results/0A-003-pairwise-distances.csv`。
- 生成 `reports/0A-003-entropy-curve-similarity.md`。
- 报告必须包含不同距离函数的排序一致性。
- 报告必须说明“熵相同但分布不同”的不可辨识问题。
- 至少输出一个距离矩阵热力图。

## 可并行性

该工单依赖 `0A-002` 的输出格式，但可以先用现有 `entropy_plots/*.csv` 做累计曲线原型。

## 主要风险

- 当前样本没有作者 ID，不能直接验证写手指纹。
- pairwise 样本很少，只能作为方法冒烟测试。
- 距离函数参数可能过拟合小样本，必须保留默认参数和固定随机种子。

