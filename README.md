# Base Agent：门店销售问数 Demo

用合成数据演示「问定义、问实绩、问原因」。这不是实际公司的营业数据，不接入企业数仓。内置 **2021-07 到 2026-06 共 60 个自然月文件、17 个 SKU、5 个品类**；自然语言里的相对月份按本机日期理解，独立于数据范围。

## 运行与体验

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --offline --profile demo
```

可直接粘贴以下命令，每行一条。不需要代理或模型：

```text
/catalog
/knowledge
/define 秋奶
/sales 奶茶 2024-07 地区=华东 指标=净销量 对比=同比
/sales A01 2026-06 对比=环比 分析=原因
/alias 早餐 A01
/sales 早餐 2026-06
/aliases
```

`/sales 对象 YYYY-MM` 可附 `地区=…`、`指标=…`、`对比=…` 或 `分析=原因`。省略地区时查全部演示区域，省略指标时显示净销量和净销售额，省略对比时只看实绩。对象、别名、参数值如含空格须加引号。未知或重复的参数会拒绝执行。用 `/help` 查看命令，`/quit` 退出。

要使用自然语言，先确认本机 `127.0.0.1:8082` 的代理已运行：

```bash
curl -fsS http://127.0.0.1:8082/v1/models
.venv/bin/python main.py --model '代理返回的完整模型 ID' --profile demo
```

可用 `BASE_AGENT_MODEL` 代替 `--model`；`--offline` 强制不调用模型。自然语言示例：「晨光拿铁 6 月卖了多少？」→「和去年同期比」，或「今年秋奶卖得怎么样？」。每次自然语言请求都从本机日期取得当前年份和月份。若当前是 2026 年且未指定其他年份，「6 月」「六月」「今年 6 月」都指 `2026-06`；没有对应月份的数据就明确提示，不自动改查其他年份。SDK 用本机代理的客户端 key（可设 `BASE_AGENT_PROXY_KEY`）发送原问题、上一轮结构化条件和公开的合成目录（商品别名、指标口径、可用月份等），不发送销售明细、报告数字或整份个人词典；**代理仍会将输入转发上游并消耗额度，请只输入合成或公开信息。**

## 数据与知识资产

| 资产 | 文件与作用 |
| --- | --- |
| 业务知识 | [`data/business_terms.csv`](data/business_terms.csv) 管正式术语、别名和适用边界；[`data/definitions.csv`](data/definitions.csv) 补充同比、环比等术语。秋奶是立秋消费节点，不是 SKU；只有月数据时不报告活动表现。 |
| 指标库 | [`data/metrics.csv`](data/metrics.csv) 管指标 ID、名称、别名、对应的可加度量、单位和解释。定义和报告共用这份目录；新增非可加指标仍需实现计算及验证，不能只加一行文字。 |
| 表指南 | [`data/table_guide.csv`](data/table_guide.csv) 管粒度、主键、覆盖与限制；[`data/products.csv`](data/products.csv)、[`data/categories.csv`](data/categories.csv)、[`data/stores.csv`](data/stores.csv) 和 [`data/regions.csv`](data/regions.csv) 提供查询对象与关联。 |
| 分析框架 | [`data/analysis_frameworks.csv`](data/analysis_frameworks.csv) 管解释、实绩、变化归因的步骤与边界；Python 执行固定分析，不把文本当作可执行指令。 |
| 个人词典与记忆 | `/alias 别名 SKU或品类`、`/aliases`、`/unalias 别名` 显式管理个人别名；不能覆盖公共口径、时间、地区或对象。`--profile` 另保存当前查询条件和单条待重试问题，不保存完整对话，不自动沉淀成企业知识。 |

[`data/sales/`](data/sales/) 每个 `YYYY-MM.csv` 使用 `sku,store_id,listed,units,cents`，主键为 SKU × 门店 × 自然月。新增数据是确定性构造的演示值，带有简单季节变化；原有四个月的原始记录、缺行和零销量样例保留。**有月份文件不代表所有查询都具备完整覆盖。** `listed=0` 表示未铺货，数量与金额均为 `0`；`listed=1,units=0,cents=0` 表示已铺货但零销量；已上市 SKU 在预期门店没有一行才是缺记录。金额用人民币分保存。

补数据时先登记 SKU、品类和门店，再改月份文件。SKU 唯一，商品名可重名；公开别名或品类成员用 `|` 分隔。文件用 UTF-8 保存，重启后自动加载到内存 SQLite。品类按成员 SKU 汇总，未上市和明确未铺货的不计入，缺记录时不输出部分和冒充总数；两期在售 SKU × 门店范围不一致时不报增长率。新增文件只改变数据覆盖范围，不影响对自然语言年份和月份的理解。

## 确认、恢复与边界

- 模型理解原话并规范化查询条件；Python 不扫描原话里的问法，只验证返回字段、做精确词典匹配并执行固定参数化 SQL。追问只沿用模型明确指定的历史字段，有效的本轮值优先。只有比较基期不确定时，先显示本期实绩再追问，不自动选择基期。模型提取出不支持的条件，或比较基期无效时，不执行销售查询。**程序无法判定模型是否漏提条件**，可核对报告中的实际范围，或用 `/sales` 精确指定。区域差额只是贡献拆解，不是因果结论。
- 模型调用只读工具 `query_demo_data` 提交结构化参数，不写 SQL，也不生成报表数字。应用只执行完整且通过校验的工具调用，直接渲染结果，不把查询结果送回模型。临时限流或连接异常最多自动重试两次；已明确的额度、鉴权问题和无法分类的 429 不自动重试，也不切换模型。`/retry` 重试未完成的意图提取，`Ctrl+C` 可打断等待；模型不可用仍可执行本地命令。
- 默认不写会话文件。选 `--profile` 后，状态原子写入 Git 忽略的 `.demo-state/`。重启用同一档案可继续；数据或查询规则变更时不沿用旧会话和待重试问题，个人别名重新校验。修改词典会清除待重试问题，避免按新词义重跑旧问题；`/reset` 清除会话但保留词典。档案只支持单进程写入，不是身份认证或业务授权。
- 尚不支持活动日、渠道、门店筛选、跨月合计、财务日历或真实数据权限控制。活动分析需另外接入经核验的活动日历、日级数据和比较口径；年月文件不能替代这些证据。

## 验证

```bash
BASE_AGENT_LIVE_EVAL=0 .venv/bin/python -m unittest -v
```

离线套件包含原有 `golden.jsonl` 的 30 个用例，并覆盖 60 个月、品类可比性、模型返回的条件校验、本地词典与重启恢复、故障注入和本机模拟 Messages 服务。离线通过不等于测量了真实模型的意图准确率。联网复验仅在测试中固定日期，以匹配黄金集的相对月份预期。显式启用时才会使用上游额度：

```bash
BASE_AGENT_MODEL='代理返回的完整模型 ID' BASE_AGENT_LIVE_EVAL=1 \
  .venv/bin/python -m unittest -v test_agent.GoldenTests.test_live_model_on_same_questions
```
