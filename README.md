# Base Agent：门店销售问数 Demo

用合成数据演示「问定义、问实绩、问原因」。这是独立的 Python 应用，不启动 Claude Code，也不接入企业数仓。首次使用请确保现有 `claude-proxy` 在本机 `127.0.0.1:8082` 运行。

## 运行

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
curl -fsS http://127.0.0.1:8082/v1/models
.venv/bin/python main.py --model '复制上一步返回的完整模型 ID'
```

也可设 `BASE_AGENT_MODEL` 代替参数。SDK 向本机代理发送 Messages 请求，使用本地占位 key，不读取或传入上游账号凭据；如本地代理另配了客户端 key，可设 `BASE_AGENT_PROXY_KEY`。**请求会由代理发到上游并消耗所选模型的额度；请只输入合成或可公开的数据。**

可以依次试问：

- `净销量是什么意思？`
- `晨光拿铁上个月卖得怎么样？` → `和去年同期比`
- `晨光拿铁 2026-06 为什么环比下滑？`

`/retry` 重试未完成的模型请求，`/reset` 清空会话，`/quit` 退出。支持完整自然月、单个已登记区域或全部演示区域、净销量和净销售额；不是任何实际公司的经营结果。

## 查看和新增合成数据

- [`data/products.csv`](data/products.csv)：SKU、商品名、别名和上市月份。SKU 唯一，商品名可重名；`aliases` 可留空，多个别名用 `|` 分隔；`launch_month` 使用 `YYYY-MM`。
- [`data/regions.csv`](data/regions.csv)：可查询的地区名。
- [`data/stores.csv`](data/stores.csv)：门店编号 `store_id` 和已在 `regions.csv` 登记的地区 `region`。
- [`data/definitions.csv`](data/definitions.csv)：术语和定义，供「问定义」使用。编辑文字不会改变 Python 的计算逻辑，也不会自动新增可查询指标。
- [`data/sales/`](data/sales/)：每个 `YYYY-MM.csv` 存一个完整自然月的销售数据，初始提供 `2025-06`、`2026-04`、`2026-05`、`2026-06`。报表会标注用到的月度文件。

新增月份时可复制现有文件，例如另存为 `data/sales/2026-07.csv`。保持表头 `sku,store_id,listed,units,cents`，每个 SKU 和门店每月最多一行。`listed=0` 表示未铺货，此时数量和金额都填 `0`；`listed=1,units=0,cents=0` 表示已铺货但零销量；**没有这一行**表示缺记录。`units` 是净销量（件），`cents` 是净销售额（人民币分，如 `10000` 表示 100 元）。新增商品和门店先登记到各自的 CSV，再添加相应的月度销售记录。

用 UTF-8 保存后重启 Demo，文件会自动加载到内存 SQLite。演示日期仍固定为 **2026-07-01**，新增历史或后续月份时可直接用 `YYYY-MM` 提问。

## 处理边界

- 模型提取问题类别和用户原话里的条件。Python 解析日期、匹配 SKU、处理歧义，再用固定的参数化 SQL 查询内存 SQLite。没确认比较期时，先给实绩，再问和上月、去年同期还是指定月份比。
- Python 计算差额和百分比，并直接渲染数字、币种、期间与来源。模型可以选择报告里要突出的已核验事实，不能提供新数字或编造解释。两期门店范围不同、不在上市期或数据缺失时不报增长率；真实零销量和缺记录不同。原因分析只报告区域贡献，没有因果证据就说无法确认。
- 临时限流或连接故障最多自动重试两次；已明确耗尽额度、鉴权失败、不能分类的 429 不自动重试。不会自动换模型或账号。模型返回不完整不当作完成；生成环节失败时保留已核验的报告材料，`/retry` 只重跑该环节。检查点仅在内存，退出或重启不会恢复。

## 验证

```bash
.venv/bin/python -m unittest -v
```

离线套件运行 `golden.jsonl` 的 30 个用例（三类各 10 个），用人工标注的意图验证业务处理，再以本机模拟 Messages 服务验证 SDK 往返。故障测试覆盖限流、硬额度耗尽、断流与重试时不重新查数。**这不代表已测量真实模型的意图提取准确率。**

需要验证真实模型时，显式指定模型，并启用同一黄金集的联网测试（会使用代理上游额度）：

```bash
BASE_AGENT_MODEL='代理返回的完整模型 ID' BASE_AGENT_LIVE_EVAL=1 \
  .venv/bin/python -m unittest -v test_agent.GoldenTests.test_live_model_on_same_questions
```
