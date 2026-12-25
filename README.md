# Base Agent：门店销售问数 Demo

用合成数据演示「问定义、问实绩、问原因」，以及「先展示计划、再自动执行」的秋奶外卖实绩。数据不是实际公司的营业数据，不接入企业数仓。内置 **2021-07 到 2026-06 共 60 个自然月文件、17 个 SKU、5 个品类**，另有独立的秋奶外卖日数据；自然语言里的相对年月按本机日期理解，独立于数据范围。

## 运行与体验

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --offline
```

可直接粘贴以下命令，每行一条。不需要代理或模型：

```text
/catalog
/knowledge
/define 秋奶
/campaign 秋奶 2026
/sales 奶茶 2024-07 地区=华东 指标=净销量 对比=同比
/sales A01 2026-06 对比=环比 分析=原因
/sales 晨光拿铁 2026-06 门店=E1 指标=净销量
/alias 早餐 A01
/sales 早餐 2026-06
/aliases
```

`/sales 对象 YYYY-MM` 可附 `地区=…`、`门店=…`、`指标=…`、`对比=…` 或 `分析=原因`。`/catalog` 列出已登记门店；指定门店时只查该店，同时指定地区时两者必须一致。未指定地区或门店时查全部演示区域，省略指标时显示净销量和净销售额，省略对比时只看实绩。对象、别名或参数值如含空格须加引号。未知或重复的参数会拒绝执行。用 `/help` 查看命令，`/quit` 退出。

要使用自然语言，先确认本机 `127.0.0.1:8082` 的代理已运行：

```bash
curl -fsS http://127.0.0.1:8082/v1/models
.venv/bin/python main.py --model '代理返回的完整模型 ID'
```

可用 `BASE_AGENT_MODEL` 代替 `--model`；`--offline` 强制不调用模型。自然语言示例：「你好，你能做什么？」「晨光拿铁 6 月卖了多少？」→「和去年同期比」，或「秋奶活动期间，外卖卖了多少？」。相对年月按本机日期解释，不因数据缺失改查其他年份。

在线模式采用 ReAct：一般问题可以由模型直接回答；需要查证时，程序按工具调用 ID 回传实际结果，模型可以补查或基于证据 ID 组织报告。程序验证证据并渲染其中的业务事实和来源，不把未经校验的模型文字当作业务报告。秋奶外卖的工具组仍按固定依赖执行；程序先显示计划，无需用户确认。

SDK 用本机代理的客户端 key（可设 `BASE_AGENT_PROXY_KEY`）。除原问题、上一轮结构化条件和合成目录外，在线模式也会回传**汇总数字、查询范围和证据来源**；不发送原始销售 CSV 或整份个人词典。**代理可能转发上游并消耗额度，请只使用合成或公开信息。**

## 活动外卖：秋奶示例

自然语言问「秋奶活动期间，外卖卖了多少？」或使用离线命令 `/campaign 秋奶`。不写年份或说「今年」都由程序默认本机当前年；也可明确指定年份，例如 `/campaign 秋奶 2026`。当前合成场次为 **2026-08-07 至 2026-08-09**，结果是 **净销量 42 件、净销售额 1,060.00 元**。

模型分别提交 `get_campaign_window`（查活动日历）、`get_delivery_products`（查外卖商品，可保留指定商品）、`query_delivery_sales`（查日实绩）三个工具调用。CLI 先列出经校验的计划，再直接按依赖顺序执行，不需要确认。仅在明确要求跨年份比较时安排 `compare_campaign_delivery`；比较数据不足时说明缺口，不把当前实绩当成已完成的对比。

活动日期来自 [`data/campaign_windows.csv`](data/campaign_windows.csv)，外卖商品范围来自 [`data/delivery_products.csv`](data/delivery_products.csv)。[`data/delivery_sales/`](data/delivery_sales/) 按日期保存 `sku,units,cents`，金额单位为分；读取成功的日文件未记录某商品时按零计，整日文件没找到则不报告完整实绩。该规则不改变月度数据的缺记录处理。活动外卖以活动全期和外卖目录为范围，不支持地区拆分或其他渠道。指定外卖商品时按该商品汇总；跨年比较的两期都需要有对应场次和完整日文件。

## 数据与知识资产

| 资产 | 文件与作用 |
| --- | --- |
| 业务知识 | [`data/business_terms.csv`](data/business_terms.csv) 管正式术语、别名和适用边界；[`data/definitions.csv`](data/definitions.csv) 补充同比、环比等术语。秋奶是立秋消费节点，不是 SKU；只有月数据时不报告活动表现。 |
| 指标库 | [`data/metrics.csv`](data/metrics.csv) 管指标 ID、名称、别名、对应的可加度量、单位和解释。定义和报告共用这份目录；新增非可加指标仍需实现计算及验证，不能只加一行文字。 |
| 表指南 | [`data/table_guide.csv`](data/table_guide.csv) 管粒度、主键、覆盖与限制；[`data/products.csv`](data/products.csv)、[`data/categories.csv`](data/categories.csv)、[`data/stores.csv`](data/stores.csv) 和 [`data/regions.csv`](data/regions.csv) 提供查询对象与关联。 |
| 分析框架 | [`data/analysis_frameworks.csv`](data/analysis_frameworks.csv) 管解释、实绩、变化归因的步骤与边界；Python 执行固定分析，不把文本当作可执行指令。 |
| 本次会话的个人词典 | `/alias 别名 SKU或品类`、`/aliases`、`/unalias 别名` 显式管理个人别名；不能覆盖公共口径、时间、地区或对象。会话结束不落盘。 |

[`data/sales/`](data/sales/) 每个 `YYYY-MM.csv` 使用 `sku,store_id,listed,units,cents`，主键为 SKU × 门店 × 自然月。新增数据是确定性构造的演示值，带有简单季节变化；原有四个月的原始记录、缺行和零销量样例保留。**有月份文件不代表所有查询都具备完整覆盖。** `listed=0` 表示未铺货，数量与金额均为 `0`；`listed=1,units=0,cents=0` 表示已铺货但零销量；已上市 SKU 在预期门店没有一行才是缺记录。金额用人民币分保存。

补数据时先登记 SKU、品类和门店，再改月份文件。SKU 唯一，商品名可重名；公开别名或品类成员用 `|` 分隔。文件用 UTF-8 保存，重启后自动加载到内存 SQLite。品类按成员 SKU 汇总，未上市和明确未铺货的不计入，缺记录时不输出部分和冒充总数；两期在售 SKU × 门店范围不一致时不报增长率。新增文件只改变数据覆盖范围，不影响对自然语言年份和月份的理解。

## 确认、恢复与边界

- 模型理解原话并规范化查询条件；Python 校验条件和词典匹配，再执行固定 SQL 或 CSV 汇总。月报只沿用模型明确指定的历史字段。比较基期不明时先显示本期实绩再追问，不自动选择基期。不支持的条件或无效基期不执行销售查询。**程序无法保证模型没漏提条件**，可核对实际范围，或用 `/sales` 精确指定。区域差额只是贡献拆解，不是因果结论。
- 月报和术语仍通过 `query_demo_data` 提交结构化条件；活动外卖通过独立工具组成计划。在线单次请求最多 6 轮，模型等待共用 30 秒预算；相同查询在同一请求中复用结果。模型未完成报告时，只回退到已核验结果，不展示未经核验的数字。临时限流或连接异常最多自动重试两次；已明确的额度、鉴权问题和无法分类的 429 不自动重试，也不切换模型。`/retry` 可重跑待处理的自然语言请求，`Ctrl+C` 可打断等待；模型不可用仍可执行本地命令。
- 查询条件、待重试问题和个人别名仅保存在当前进程，重启即清空。修改词典会清除待重试问题，避免按新词义重跑旧问题；`/reset` 清除会话但保留当前进程的词典。
- 通用月报支持按单门店查询，不支持多门店筛选、活动日、渠道、跨月合计、财务日历或真实数据权限控制。秋奶外卖走独立的活动日级路径，不支持按门店拆分。

## 验证

```bash
BASE_AGENT_LIVE_EVAL=0 .venv/bin/python -m unittest -v
```

离线套件包含原有 `golden.jsonl` 的 30 个用例，并覆盖 60 个月、品类可比性、模型返回的条件校验、本地词典、活动工具编排、故障注入和本机模拟 Messages 服务。离线通过不等于测量了真实模型的意图准确率。联网复验仅在测试中固定日期，以匹配黄金集的相对月份预期。显式启用时才会使用上游额度：

```bash
BASE_AGENT_MODEL='代理返回的完整模型 ID' BASE_AGENT_LIVE_EVAL=1 \
  .venv/bin/python -m unittest -v test_agent.GoldenTests.test_live_model_on_same_questions
```
