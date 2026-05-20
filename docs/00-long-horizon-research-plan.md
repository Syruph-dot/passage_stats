# 00 长线研究规划：熵曲线、写手指纹与 AI 指数

## 0. 项目定位

本项目当前已经实现了一个最小可运行的文本信息统计实验：对 Markdown 文档逐字符计算前缀累计 Shannon entropy，生成曲线、CSV、固定拟合曲线残差，以及一阶导数图。现有样本以 `test_doc_*_real.md` 和 `test_doc_*_aigc.md` 标注真人/AI 文本，脚本集中在：

- `entropy_windows.py`：逐字符前缀累计熵曲线。
- `segment_entropy_compare.py`：按若干累计端点比较实测熵和经验拟合式 `9.6*tanh(ln(x)/6)`。
- `plot_derivatives.py`：计算熵曲线导数并画图。

长线方向不是把当前曲线直接包装成检测器，而是把它发展为一组可验证的信息论风格特征，用于回答三个层级问题：

1. 两篇文本的熵轮廓是否存在数学上合理、稳定、可解释的相似度函数？
2. 这种相似度是否能区分同一作者、不同作者、同一作者不同主题、不同作者同主题？
3. 在严格控制数据偏差后，这些特征能否作为 AI 文本概率证据的一部分，而不是单独给出绝对判决？

## 1. 当前方法的限制

当前前缀累计熵曲线定义为：

```text
H(1:n) = - sum_x p_n(x) log2 p_n(x)
```

其中 `p_n(x)` 是文本前 `n` 个字符内字符 `x` 的经验频率。该曲线有直观性，但有几个硬限制：

- 前缀累计会稀释局部变化，越到后文越难观察突然的风格切换。
- 字符级熵强烈受编码、乱码、标点规范、换行、样本长度和字符集规模影响。
- 单一熵值不是文本分布的充分统计量，不同文本可以有相同熵曲线。
- 现有样本量过小，不足以判断真人/AI 差异。
- 当前拟合式 `9.6*tanh(ln(x)/6)` 是经验参照，不能直接当作自然语言或 AI 文本的理论基线。

因此，后续所有结论必须经过样本外验证，并和压缩距离、stylometry、困惑度/LLM 检测基线比较。

## 2. 理论主线

### 2.1 熵轮廓相似度

将文本切成局部窗口或多尺度窗口，对每个窗口计算分布和熵：

```text
p_i(x) = count_i(x) / window_size
H_i = - sum_x p_i(x) log2 p_i(x)
h = [H_1, H_2, ..., H_m]
```

候选相似度函数：

```text
D_curve(h,g)^2 =
  alpha * mean_i (h_i - g_i)^2
+ beta  * mean_i (Delta h_i - Delta g_i)^2
+ gamma * mean_i (Delta^2 h_i - Delta^2 g_i)^2

S_curve(h,g) = exp(-D_curve(h,g)^2 / tau)
```

该函数可解释为同时比较熵水平、风格变化速度、局部粗糙度。它适合长度已归一化、窗口已对齐的文本。

当文本结构不完全对齐时，可使用 DTW：

```text
S_dtw(h,g) = exp(-DTW(h,g) / tau)
```

当希望保留完整分布信息时，不只比较熵，而比较窗口分布：

```text
D_js(P,Q) = mean_i sqrt(JS(p_i, q_i))
```

这比只比较 `H_i` 更强，因为两个分布可能有相同熵但具体符号分布不同。

### 2.2 写手指纹

写手指纹不应定义为一条熵曲线，而应定义为多尺度、多通道的统计画像：

- 字符熵、词熵、char n-gram 熵、word n-gram 熵。
- 标点分布熵、句长分布熵、段落长度分布熵。
- 局部窗口熵的均值、方差、导数能量、粗糙度、change-point 数量。
- 压缩率、LZ complexity、Normalized Compression Distance。
- 与作者历史文本原型之间的距离分布。

给定作者 `a` 的训练文本集合，可建立指纹：

```text
mu_a = mean(feature_vectors)
Sigma_a = covariance(feature_vectors)
d_a(x) = sqrt((f(x)-mu_a)^T Sigma_a^-1 (f(x)-mu_a))
```

`d_a(x)` 可作为作者一致性评分，而不是直接做身份判决。后续可与传统 stylometry 特征、压缩分类器、现代嵌入模型比较。

### 2.3 AI 指数

AI 指数应定义为校准后的概率性证据：

```text
AI_index(x) = 100 * P(y = AI | calibrated_features(x))
```

可用特征包括：

- 熵轮廓特征。
- 压缩特征。
- stylometry 特征。
- LLM 困惑度或双模型困惑度差异。
- DetectGPT/扰动曲率类特征。

必须避免把它称为“AI 百分比”。更准确的表述是：在当前训练分布和威胁模型下，文本更接近 AI 生成分布的统计证据强度。

## 3. 文献锚点

### 3.1 压缩与作者归因

- Benedetto, Caglioti, Loreto, "Language Trees and Zipping", 2002. 该路线说明通用压缩器能捕捉语言和作者风格差异，可作为本项目压缩距离 baseline。
- Cilibrasi, Vitanyi, "Clustering by Compression", IEEE Transactions on Information Theory, 2005. 该工作提出 Normalized Compression Distance，可为文本相似度提供信息距离近似。

### 3.2 AI 文本检测

- Mitchell et al., "DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature", 2023. 该工作说明模型概率曲率可用于零样本 AI 文本检测。
- Hans et al., "Binoculars: Zero-Shot Detection of LLM-Generated Text", 2024. 该工作使用双模型困惑度关系检测 LLM 文本，可作为强 baseline。
- Sadasivan et al., "Can AI-Generated Text be Reliably Detected?", 2023. 该工作强调改写攻击会破坏许多检测器，因此本项目必须保守表述检测结论。

### 3.3 文本取证与风格切换

- PAN/CLEF 的 Multi-Author Writing Style Analysis 和 Generative AI Detection/Voight-Kampff 任务提供了作者切换、AI 插入和文本取证的评测背景。后续应优先对齐这类公开任务格式，而不是只使用自建小样本。

## 4. 阶段路线

### 0A：度量校准与可证伪验证

目标：证明当前熵曲线是否有稳定信号，或证明它不够。该阶段必须优先处理编码、窗口、长度、数据切分和 baseline。

交付物：

- 数据清单和编码审计报告。
- 局部窗口/多尺度熵曲线实现。
- 曲线距离、JS 分布距离、NCD baseline。
- 小样本 holdout 报告。
- 当前样本上真人/AI 不可分或可分的证据。

成功标准：

- 至少完成 intra-author/inter-author 或 real/AIGC 的可复现实验。
- 指标表同时报告样本数、长度、窗口大小、候选距离、AUC/F1/accuracy 或 verification EER。
- 明确哪些信号来自长度/编码偏差，哪些在控制后仍保留。

### 0B：写手指纹验证

目标：从“AI 检测”退一步，先验证“同一写手统计一致性”是否成立。

交付物：

- 多作者、多主题语料构建脚本。
- 作者一致性任务：same-author vs different-author。
- 作者原型建模：均值协方差、nearest prototype、one-class classifier。
- 消融：只用熵、熵+压缩、熵+stylometry、全量特征。

成功标准：

- 同一作者相似度显著高于不同作者，并在跨主题测试中保持。
- 报告置信区间和随机种子稳定性。
- 证明该方法比简单长度/词频 baseline 有增益。

### 0C：AI 指数原型

目标：在可解释统计特征基础上构造校准分数，并与现代检测器比较。

交付物：

- Human / AI / Human-edited-AI / AI-edited-Human 四类数据。
- 训练、验证、测试严格分离。
- 概率校准：Platt scaling 或 isotonic regression。
- 与 DetectGPT/Binoculars/困惑度 baseline 比较。

成功标准：

- 不只报告 accuracy，还报告 calibration error、AUC、FPR@固定TPR、跨模型泛化。
- 明确模型、主题、语言和改写攻击下的失败边界。
- 输出“AI 指数”的解释模板，避免误用为法证定论。

### 0D：混合写作与风格突变

目标：定位文本内部的作者切换、AI 插入、后期润色段落。

交付物：

- change-point detection 管线。
- 人工拼接和真实混合写作样本。
- 段落级热力图和可解释报告。

成功标准：

- 在人工注入的混合文本上能定位切换区间。
- 对自然文本保持低误报。

### 0E：论文化与公开评测

目标：将项目从脚本实验推进到可投稿/可复现实验。

交付物：

- 统一 CLI。
- 固定数据划分。
- 可复现实验配置。
- 主报告、消融报告、失败案例报告。

成功标准：

- 每个主要表格都可由命令重新生成。
- 项目能回答：方法贡献是什么、不是什麽、比 baseline 强在哪里、在哪些地方失败。

## 5. 编号约定

- `00-*`：长线总纲、总路线、术语和评测约定。
- `0A-*`：第一阶段，度量校准与可证伪实验。
- `0B-*`：第二阶段，写手指纹。
- `0C-*`：第三阶段，AI 指数。
- `0D-*`：第四阶段，混合写作和风格突变。
- `0E-*`：第五阶段，论文化和公开评测。

实验报告建议使用三位编号，例如 `0A-001`。同一编号下可有：

- `docs/0A-001-*.md`：工单或设计。
- `reports/0A-001-*.md`：实验报告。
- `results/0A-001-*`：机器可读结果。

## 6. 风险与边界

- 熵曲线不能唯一识别作者，也不能单独证明文本由 AI 生成。
- AI 文本检测具有强对抗性；改写、翻译、人工润色都会改变信号。
- 中文文本必须先处理编码和分词，否则字符级结果可能主要反映编码噪声。
- 数据来源、主题、长度和写作体裁可能比作者/AI 标签更强。
- 所有指数化输出必须带适用范围、置信度和失败模式。

