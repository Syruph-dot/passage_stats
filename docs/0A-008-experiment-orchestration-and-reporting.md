# 0A-008 工单：实验编排、报告模板和结果表

## 类型

AFK，可与所有工单并行。

## 目标

把分散脚本整理为可重复运行的实验入口，统一结果目录、报告模板、随机种子和指标表，避免后续研究变成手工截图和临时 CSV。

## 建议目录

```text
docs/
reports/
results/
data/
metadata/
tools/
```

## 建议入口

创建：

- `run_experiment.py`

支持：

```text
python run_experiment.py 0A-001
python run_experiment.py 0A-002
python run_experiment.py 0A-004
python run_experiment.py 0A-all
```

## 报告模板

每份报告至少包含：

```text
# 编号 标题

## 问题
## 数据
## 方法
## 命令
## 结果
## 失败案例
## 结论边界
## 下一步
```

## 结果索引

维护：

- `reports/INDEX.md`

记录每个实验：

```csv
id,title,status,command,main_report,main_results,updated_at
```

## 验收标准

- 创建 `reports/`、`results/`、`data/`、`metadata/`、`tools/`。
- 创建 `reports/INDEX.md`。
- 至少把现有三个脚本纳入索引。
- 给出 `0A` 阶段统一复现实验命令。
- 报告模板不含空泛占位语，必须明确每节应填写的证据类型。

## 可并行性

该工单可立即执行。它不改变算法，但能降低后续实验的复现成本。

## 主要风险

- 过早抽象复杂框架会拖慢实验。第一版只需要轻量 CLI 和目录规范。
- 不应在没有稳定指标前引入数据库或重型工作流系统。

