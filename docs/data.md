# 输入数据与时点口径

输入是 UTF-8 CSV，每个 `(date,ticker)` 唯一，覆盖完整交易日历。字段含义如下。

| 字段 | 口径 |
|---|---|
| `date`, `ticker` | 交易日期 YYYY-MM-DD 和字符串证券代码 |
| `sector` | 当时已知的行业分类。无法核验的股票用独立未知类别并令 `eligible=0` |
| `open`, `close` | 同一复权或总回报口径下的开盘及收盘估值。停牌日需提供可解释的持仓估值，成交标志设为 0 |
| `turnover` | 每日换手率，小数 |
| `float_cap` | 正的流通市值，使用统一币种与单位 |
| `eligible` | 信号日收盘可知的投资资格，0 或 1 |
| `can_buy`, `can_sell` | 当日开盘可买、可卖标志，0 或 1。涨停、跌停和停牌按方向处理 |
| `earnings_revision` | 可选，截止当日收盘的新信息。负数代表负面修正。已知无修正用 0，覆盖不明留空。收盘后消息归下一交易日 |

历史股票池要保留退市股和证券状态变化。`eligible=0` 不代表可以删除该证券的后续记录。已有持仓可能因为无法成交而继续存在。模型遇到仍持有但缺少估值的股票默认报错。传入有确证日期的 `--delist-events` 后，持仓在退市日或之后首个无场内报价的交易日按零回收情景核销，核销金额和证券代码单列。这是缺少后续回收金额时的保守估值假设。退市日前缺失报价仍报错。

信号以当期行业为固定标签，未来收益从信号后首个交易日开盘计至五个交易日之后的开盘。行业相对收益使用同一信号日确立的其他同行成分。缺少终点估值的观测不进入模型训练或 IC，保留在预测覆盖统计中。正式研究应同时披露缺失样本集中在哪些行业和退出原因。

## 已接入的公开快照

[FREE_DATA_v0](https://github.com/noblechang/a-share-data/releases/tag/FREE_DATA_v0) 的 DuckDB 快照包含沪深历史日线、证券主表、复权因子、停牌状态及月度行业快照。本文使用的数据库校验值为 `95601e2f1f5b62595a80e735a52da3a64c7446ebe7f8c984e3394b96f90e4778`，与发布页一致。该库没有分析师盈利修正列，实证运行省略该条件。

### 快照转换

```bash
python -m pip install -r requirements-data.txt
python -m reversal.snapshot --snapshot data/ashare_pit.duckdb --out data/free-data-v0.csv.gz --events-out data/delist-events.csv
```

- **行业**每个交易日只用日期严格早于当天的最新快照。行业未知的证券保留行情，但当天不进入候选池。
- **价格**将不复权日线乘以截至交易日已生效的累计后复权因子。截止当日未查到因子时使用 1。复权后的开盘和收盘价格仅对应收益单位。
- **股票池**在沪深非 ST 且上市至少 180 个自然日的合格证券中，按近 20 条日线的成交额中位数选 350 只，要求至少 16 条有正常成交。历史曾入池证券保留可用原始行情，市值和流动性以当时数据计算。
- **规模代理**用过去 20 条日线中 `收盘价 × 成交量 ÷ 换手率（小数）` 的中位数估计。它受换手率分母口径、舍入和股本事件影响。无有效估值时保留记录便于持仓记账，不能入选当日候选池。
- **开盘约束**要求正常交易。开盘相对昨收上涨至少 4.8% 时拒绝模拟买入，下跌至少 4.8% 时拒绝模拟卖出。这是研究用的保守开盘过滤。它也会拦截部分可以交易的订单，不能还原各板块历史限价、排队或可成交量。

数据库和完整派生面板不随项目分发。

## 研报级预测修正

公开报告中的六组结果使用量价条件。盈利预测修正需要有权限的研报级历史导出，代码可以在本地生成其独立对照结果。

可用来源为 CSMAR 的「中国上市公司分析师预测研究数据库 → 预测数据 → 分析师预测指标文件」，或 Tushare `report_rc`。按报告公布日获取 **2017-01-01 至 2026-09-24** 的沪深 A 股。必需字段为证券代码、报告公布日、机构代码或名称、预测财期、预测 EPS。若有可信的首次可用日期，可另提供 `available_date`。可直接传入 Tushare 的 `ts_code, report_date, org_name, quarter, eps`，CSMAR 可保留对应的中文列名或使用 `ticker, report_date, institution, fiscal_period, eps`。采用 UTF-8 CSV，仅保留一行字段表头。 [CSMAR 数据表使用指南](https://www.ckgsb.com/uploads/report/file/201411/28/1417161298247596.pdf#page=7) · [Tushare 接口说明](https://tushare.pro/document/2?doc_id=292)

转换时按同一股票、机构与年度财期比较最近 180 天内的前后两次 EPS。只有日期时，从报告日之后的首个交易日开始使用。若有较晚的首次可用日期，以较晚日期为准。一个机构同日多条数据取中位数，再合并机构方向。已观测期间的无新修正记零，覆盖未知保留缺失。实跑前应核查供数覆盖、机构标识一致性和送转股前后的 EPS 口径。

CSMAR 的原始列名 `Stkcd, Rptdt, Fenddt, Brokern, Feps, DeclareDate` 可直接导入。有 `DeclareDate` 时必须有有效的平台发布日期，并取报告日期、平台发布日期和已提供首次可用日期中的最晚日期。拆分导出可将多个文件一起传给 `--reports`，清洗后统一去重，再做机构内匹配。

```bash
python -m reversal.revisions --reports data/analyst-reports.csv --calendar data/free-data-v0.csv.gz --out data/eps-revisions.csv
python -m reversal.experiment --panel data/free-data-v0.csv.gz --delist-events data/delist-events.csv --revision-daily data/eps-revisions.csv --out runs/market-with-eps
```

可选运行会在同一面板比较同类股条件模型及加入 EPS 修正的版本，并输出逐周覆盖率、Rank IC、配对区间、分期归因和训练时点审计。机构订阅的研报及其独立回测产物保留在获准使用的本地环境。
