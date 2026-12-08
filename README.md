# A 股短期价格偏离：何时修复，何时延续？

一项独立的股票研究项目。它比较股票自身的跌幅、相对行业的跌幅和相对动态同类股的跌幅，再检验换手冲击、市场压力和盈利预测修正能否帮助区分短期修复与延续。

**六组统一对照**　2024-01-08 至 2026-09-21，给三种偏离指标分别加入换手和市场压力后，净相对收益的点估计均提高。动态同类股条件模型相对等权基准年化 **+0.91%**，相对原始偏离条件模型仅 **+0.07%**，两项区间均跨零。见 [六组对照、归因与稳健性报告](docs/experiment.md) 和 [首版回测](docs/market-backtest.md)。

## 快速运行

使用 Python 3.11 或更新版本。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m reversal --demo --out runs/demo
```

使用公开 DuckDB 快照复现实证跑法：

```bash
python -m pip install -r requirements-data.txt
python -m reversal.snapshot --snapshot data/ashare_pit.duckdb --out data/free-data-v0.csv.gz --events-out data/delist-events.csv
python -m reversal --panel data/free-data-v0.csv.gz --delist-events data/delist-events.csv --source-note "FREE_DATA_v0 publisher SHA256 verified; sector ASOF strictly prior; float-cap estimate; 4.8% open filter; zero terminal recovery; no revision coverage" --test-start 2024-01-01 --out runs/market
python -m reversal.experiment --panel data/free-data-v0.csv.gz --delist-events data/delist-events.csv --out runs/matched-market
```

盈利预测修正的字段、覆盖规则和复现实验入口见 [数据说明](docs/data.md#研报级预测修正)。

## 研究协议

1. **构造相对偏离。** 每周最后一个交易日收盘后生成信号。五日形成窗开始前，在同一行业内用 60 日收益相关性、流通市值和典型换手率确定最接近的至多五只股票。比较原始五日收益、行业内其他股票等权收益和同类股加权收益。形成窗内对照价格不足时保留缺失。价格偏离用横截面秩转换，高分表示相对跌得更多。
2. **估计反转条件。** 用岭回归预测下一交易日开盘起五个交易日的行业相对收益。使用同类股偏离、典型换手率、换手冲击、大盘波动状态，以及各条件与偏离的交互项。若有完整的点时盈利修正历史，再纳入负面修正和覆盖状态。所有预测期共用同一个预设正则参数。模型每周扩窗重估，只取标签截止日在信号日之前的至少 52 个历史信号周。
3. **形成多头仓位。** 用当时股票池等权组合作交易基准。分数在行业内做相对倾斜，使调仓目标的行业权重与基准一致。它可比官方指数增强少一项数据依赖，基准是自建股票池等权组合。次日按开盘估值和可成交标志模拟交易，先卖后买，限制换手，计入双边成本和额外卖出成本。目标行业权重与实际成交后权重会因限额、阻塞和价格变化而不同。
4. **同口径比较。** 等权基准、原始反转、行业反转、动态同类股反转、条件反转共用股票池、交易日程、仓位规则和成本。在信号层比较 Rank IC、最高和最低五分组收益，在组合层比较净相对收益、回撤、换手和交易成本敏感性。

机构方法参考的是公开的流程分工。Two Sigma 披露了先形成预测、再结合风险和交易成本决定配置的做法。本项目采用行业约束和换手上限实现透明的配置规则。 [Two Sigma 公开投资流程](https://www.twosigma.com/businesses/investment-management/)

## 文献与变量

| 本项目变量 | 研究依据与实现差异 |
|---|---|
| 动态同类股偏离 | Jiao 与 Zheng 用聚类测试 A 股组内反转，样本中的改进主要来自空头。我们用按股票变化的同业近邻，并分别报告高低分组，评估多头倾斜的增量。 [Jiao & Zheng，2026](https://doi.org/10.1016/j.pacfin.2025.102996) |
| 典型换手与换手冲击 | Dai 等研究不同流动性维度与反转持续时间的关系。我们的变量为形成窗之前的 20 日中位换手率，以及形成窗平均换手率相对常态的比例。 [Dai et al.](https://doi.org/10.1080/0015198X.2023.2292534) |
| 盈利修正 | Da 等用分析师盈利预测修正衡量现金流消息。我们将已公开的负面修正作为条件变量，并记录数据覆盖。 [Da et al.](https://doi.org/10.1287/mnsc.2013.1766) |
| 市场压力 | Nagel 用 VIX 研究美国股票反转。我们用 A 股可观测股票池的 20 日实现波动率在过去最多 252 日的分位作为替代变量。其 A 股效果是研究假设。 [Nagel](https://doi.org/10.1093/rfs/hhs066) |

较新的潜在因子残差模型和时序神经网络是后续可比较的方法。当前近邻加岭回归版本保留了每个变量和交互系数的可追溯性。 [Deep Learning Statistical Arbitrage](https://doi.org/10.1287/mnsc.2022.03132)

## 输入与输出

数据字段、时点要求、公开数据线索和成交假设见 [数据说明](docs/data.md)。

| 文件 | 内容 |
|---|---|
| `manifest.json` | 数据类型、来源说明、输入哈希、预测区间与成本参数 |
| `weekly_signals.csv` | 信号、执行日期、标签截止日期、条件变量和预测值 |
| `model_coefficients.csv` | 每周系数和训练标签的最晚截止日 |
| `signal_diagnostics.csv` | 逐周 Rank IC 及高、低分组收益 |
| `condition_diagnostics.csv` | 明显相对偏弱股票在不同条件下的平均收益和样本数 |
| `portfolio_daily.csv` | 逐日净值、成交成本、换手与受阻金额 |
| `performance.csv` / `cost_sensitivity.csv` | 组合摘要及 0、1、2 倍交易成本测试 |
| `report.md` | 带数据类型标注的人读摘要 |

组合成本为参数化情景，每个成交方向按成交金额计固定基点。项目暂未估计规模相关市场冲击，也未建模逐笔撮合。小组内分组和交互结果属于描述性研究，需结合样本量和真正前瞻的检验解释。
