from contextlib import redirect_stdout
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import anthropic

from agent import Agent, Intent, ModelError
from data import DEFAULT_DATA, DemoData
from gateway import Gateway
from main import command, main
from profiles import Profile

CASES = [json.loads(line) for line in Path(__file__).with_name("golden.jsonl").read_text(encoding="utf-8").splitlines()]


def check_case(test, model, case):
    data = DemoData()
    try:
        reply = Agent(model, data).ask(case["question"])
    finally:
        data.db.close()
    test.assertEqual(reply.status, case["status"], reply.text)
    for text in case["contains"]:
        test.assertIn(text, reply.text)
    for text in case.get("excludes", []):
        test.assertNotIn(text, reply.text)


class GoldenTests(unittest.TestCase):
    def test_all_30_cases(self):
        self.assertEqual(len(CASES), 30)
        for case in CASES:
            with self.subTest(question=case["question"]):
                model = Mock()
                model.interpret.side_effect = lambda q, _: Intent.parse(case["intent"], q)
                check_case(self, model, case)

    @unittest.skipUnless(os.environ.get("BASE_AGENT_LIVE_EVAL") == "1", "requires explicit opt-in to model usage")
    def test_live_model_on_same_questions(self):
        # The golden expectations are tied to the June 2026 sample and its comparisons.
        data = DemoData()
        self.addCleanup(data.db.close)
        model = Gateway(os.environ["BASE_AGENT_MODEL"], catalog=data.intent_catalog(), today=lambda: date(2026, 7, 1))
        for case in CASES:
            with self.subTest(question=case["question"]):
                check_case(self, model, case)


class DemoCLITest(unittest.TestCase):
    def test_event_question_shows_progress_and_allows_next_question(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        output = StringIO()
        model = Mock()

        def interpret(question, _):
            self.assertTrue(output.getvalue().endswith("正在处理，可按 Ctrl+C 中断。\n"))
            if question == "今年秋奶卖得怎么样？":
                return Intent("actuals", product="秋奶", unsupported="今年")
            self.assertEqual(question, "净销量是什么意思？")
            return Intent("definition", term="净销量")

        model.interpret.side_effect = interpret
        with (patch("sys.argv", ["main.py", "--model", "test-model"]),
              patch("main.Gateway", return_value=model),
              patch("main.DemoData", return_value=data),
              patch("builtins.input", side_effect=["今年秋奶卖得怎么样？", "净销量是什么意思？", "/quit"]),
              redirect_stdout(output)):
            main()

        text = output.getvalue()
        self.assertIn("[insufficient_data]\n立秋第一杯奶茶：", text)
        self.assertIn("日级销售", text)
        self.assertIn("[complete]\n净销量：", text)
        self.assertEqual(model.interpret.call_count, 2)


class MonthlyDataTests(unittest.TestCase):
    def test_new_month_loads_and_keeps_zero_unlisted_and_missing_distinct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "stores.csv").write_text("store_id,region\nE1,华东\nS1,华北\n", encoding="utf-8-sig")
            (root / "regions.csv").write_text("region\n华东\n华北\n", encoding="utf-8")
            (root / "definitions.csv").write_text("term,definition\n新品,商品目录中的上市商品。\n", encoding="utf-8")
            (root / "products.csv").write_text(
                "sku,name,aliases,launch_month\nA01,晨光拿铁,晨光,2025-06\nB01,薄荷冷萃,,2026-06\n"
                "TEST01,夏日美式,夏日|夏美,2026-07\n", encoding="utf-8-sig")
            (root / "sales").mkdir()
            month_file = root / "sales" / "2026-07.csv"
            month_file.write_text("sku,store_id,listed,units,cents\nA01,E1,1,0,0\nB01,E1,0,0,0\nTEST01,S1,1,9,18000\n", encoding="utf-8")
            data = DemoData(root)
            self.addCleanup(data.db.close)
            zero = data.sales("A01", "2026-07", "华东")
            self.assertEqual((zero.status, zero.units), ("ok", 0))
            self.assertEqual(data.sales("B01", "2026-07", "华东").status, "not_listed")
            self.assertEqual(data.sales("A01", "2026-07", None).missing, ("S1",))
            model = Mock()
            model.interpret.return_value = Intent("actuals", product="A01", period="2026-07", region="华东")
            reply = Agent(model, data).ask("A01 2026-07 华东卖了多少？")
            self.assertIn("data/sales/2026-07.csv", reply.text)
            self.assertEqual(data.sales("TEST01", "2026-06", "华东").status, "not_launched")
            model.interpret.return_value = Intent("actuals", product="夏美", period="2026-07", region="华北")
            reply = Agent(model, data).ask("夏美 2026-07 华北卖了多少？")
            self.assertIn("夏日美式（TEST01）｜华北", reply.text)
            self.assertIn("净销量 9 件；净销售额 180.00 元", reply.text)
            model.interpret.return_value = Intent("definition", term="新品")
            reply = Agent(model, data).ask("新品是什么意思？")
            self.assertIn("新品：商品目录中的上市商品。", reply.text)
            self.assertIn("data/definitions.csv", reply.text)
            month_file.write_text("sku,store_id,listed,units,cents\nA01,E1,1,0,0\nA01,E1,1,1,1000\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"2026-07\.csv:3: .*重复"):
                DemoData(root)


class CatalogAndOfflineTests(unittest.TestCase):
    def setUp(self):
        self.data = DemoData()
        self.addCleanup(self.data.db.close)
        self.agent = Agent(None, self.data)

    def test_sixty_months_and_all_catalog_products_are_classified(self):
        expected = {f"{year:04}-{month:02}" for year in range(2021, 2027) for month in range(1, 13)
                    if "2021-07" <= f"{year:04}-{month:02}" <= "2026-06"}
        self.assertEqual(self.data.periods, expected)
        self.assertEqual(set(self.data.products), {sku for members in self.data.categories.values() for sku in members})
        self.assertEqual(len(self.data.categories), 5)
        for period in ("2021-07", "2026-06"):
            scan = command(self.agent, f"/sales 奶茶 {period}")
            self.assertEqual(scan.status, "complete", scan.text)
            self.assertIn(f"data/sales/{period}.csv", scan.text)

    def test_offline_metric_lookup_uses_catalog_and_rejects_extra_conditions(self):
        report = command(self.agent, "/sales A01 2026-06 地区=华东 指标=销售额 对比=环比")
        self.assertIn("净销售额 120.00 元", report.text)
        self.assertIn("比较基准：2026-05", report.text)
        self.assertNotIn("净销量", report.text)
        self.assertIn("data/metrics.csv", command(self.agent, "/define 销售额").text)
        self.assertIn("不是 SKU", command(self.agent, "/define 秋奶").text)
        for extra in ("外卖", "地区=华东 地区=华南", "原因=促销"):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "未执行查询"):
                command(self.agent, f"/sales 奶茶 2026-06 {extra}")

    def test_category_sum_excludes_prelaunch_and_unlisted_but_never_missing(self):
        early = self.data.sales_for(self.data.categories["奶茶"], "2021-07", None)
        self.assertEqual(early, self.data.sales("MT01", "2021-07", None))
        baking = self.data.categories["烘焙"]
        total = self.data.sales_for(baking, "2026-06", None)
        self.assertEqual(total.units, sum(self.data.sales(sku, "2026-06", None).units for sku in baking))
        self.assertNotIn(("BK03", "S1"), total.footprint)
        self.data.db.execute("DELETE FROM sales WHERE sku='BK03' AND store_id='S1' AND period IN ('2026-05', '2026-06')")
        for period in ("2026-05", "2026-06"):
            self.assertEqual(self.data.sales_for(baking, period, None).missing, ("BK03/S1",))
        report = command(self.agent, "/sales 烘焙 2026-06 对比=环比")
        self.assertEqual(report.status, "insufficient_data")
        self.assertNotIn("增长", report.text)

    def test_category_comparison_requires_same_active_sku_store_pairs(self):
        report = command(self.agent, "/sales 咖啡 2026-06 对比=环比")
        self.assertEqual(report.status, "partial", report.text)
        self.assertIn("两期在售 SKU × 门店范围不同", report.text)
        self.assertNotIn("相比", report.text)


class ProfileTests(unittest.TestCase):
    def test_profile_persists_pending_query_and_scoped_aliases_without_overwriting_the_catalog(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            model = Mock()
            agent = Agent(model, data)
            profile = Profile(path, "first", agent)
            agent.on_change = profile.save
            agent.set_alias("早餐", "A01")
            with self.assertRaises(ValueError):
                agent.set_alias("晨光", "B01")
            report = command(agent, "/sales 早餐 2026-06")
            self.assertIn("晨光拿铁（A01）", report.text)
            self.assertEqual(agent.previous.product, "A01")
            model.interpret.side_effect = ModelError("连接中断", True)
            self.assertEqual(agent.ask("和去年同期比").status, "model_unavailable")
            self.assertIsNone(Agent(None, data).previous)

            restored_model = Mock()
            restored_model.interpret.return_value = Intent("actuals", inherit=("product", "period"), comparison="yoy")
            restored = Agent(restored_model, data)
            same = Profile(path, "first", restored)
            self.assertTrue(same.load())
            restored.on_change = same.save
            self.assertEqual(restored.aliases, {"早餐": "A01"})
            self.assertIn("+60.00%", restored.retry().text)
            self.assertIsNone(restored.pending)
            self.assertTrue(restored.remove_alias("早餐"))
            restored.reset()

            other = Agent(None, data)
            Profile(path, "second", other).load()
            self.assertEqual(other.aliases, {})
            same.load()
            self.assertEqual(restored.aliases, {})
            self.assertIsNone(restored.previous)

    def test_changed_assets_invalidate_context_and_revalidate_retained_aliases(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            root = path / "data"
            copytree(DEFAULT_DATA, root)
            data = DemoData(root)
            self.addCleanup(data.db.close)
            agent = Agent(None, data)
            agent.set_alias("早餐", "A01")
            # Simulate an alias from an older catalog and a pending model request.
            agent.aliases["旧对象"] = "RETIRED"
            agent.pending = "晨光拿铁 2026-06"
            agent.previous = Intent("actuals", product="A01", period="2026-05")
            Profile(path, "demo", agent).save()
            asset = root / "definitions.csv"
            asset.write_text(asset.read_text(encoding="utf-8") + "新品,新上市商品。\n", encoding="utf-8")
            changed = DemoData(root)
            self.addCleanup(changed.db.close)
            restored = Agent(None, changed)
            notes = Profile(path, "demo", restored).load()
            self.assertTrue(any("未恢复旧会话" in note for note in notes))
            self.assertTrue(any("旧对象" in note for note in notes))
            self.assertIsNone(restored.pending)
            self.assertIsNone(restored.previous)
            self.assertEqual(restored.aliases, {"早餐": "A01"})


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.data = DemoData()
        self.addCleanup(self.data.db.close)
        self.agent = Agent(self.model, self.data)

    def test_actuals_then_comparison(self):
        self.model.interpret.side_effect = [
            Intent("actuals", product="晨光拿铁", period="2026-06"),
            Intent("actuals", inherit=("product", "period"), comparison="yoy"),
        ]
        self.assertEqual(self.agent.ask("晨光拿铁上月卖得怎么样？").status, "needs_input")
        result = self.agent.ask("和去年同期比")
        self.assertEqual(result.status, "complete")
        self.assertIn("2025-06", result.text)
        self.assertIn("+60.00%", result.text)

    def test_new_period_does_not_inherit_comparison(self):
        self.model.interpret.side_effect = [
            Intent("actuals", product="A01", period="2026-06", comparison="mom"),
            Intent("actuals", inherit=("product",), period="2026-05"),
        ]
        self.assertEqual(self.agent.ask("A01 2026-06 环比情况").status, "complete")
        self.assertEqual(self.agent.ask("换成 2026-05").status, "needs_input")

    def test_explicit_relative_comparison_is_recomputed_for_a_new_month(self):
        self.model.interpret.side_effect = [
            Intent("actuals", product="A01", period="2026-06", region="华东", comparison="mom"),
            Intent("actuals", inherit=("product", "region", "comparison"), period="2026-05"),
        ]
        self.assertIn("基期 2026-05", self.agent.ask("A01 华东六月环比").text)
        self.assertIn("基期 2026-04", self.agent.ask("月份改五月，其他照旧").text)

    def test_why_uses_one_interpretation_and_delivers_verified_report(self):
        self.data.sales = Mock(wraps=self.data.sales)
        self.model.interpret.return_value = Intent("why", product="A01", period="2026-06", comparison="mom")
        report = self.agent.ask("A01 2026-06 环比为什么变化？")
        self.assertEqual(report.status, "partial")
        self.assertIn("下降2 件", report.text)
        self.assertIn("无法确认变化原因", report.text)
        self.assertEqual(self.data.sales.call_count, 2)
        self.assertEqual(self.model.mock_calls, [call.interpret("A01 2026-06 环比为什么变化？", None)])
        self.assertEqual(self.agent.retry().status, "needs_input")

    def test_retry_interpretation_has_not_queried(self):
        self.data.sales = Mock(wraps=self.data.sales)
        self.model.interpret.side_effect = [ModelError("余额不足"), Intent("actuals", product="A01", period="2026-06")]
        self.assertEqual(self.agent.ask("A01 2026-06").status, "model_unavailable")
        self.data.sales.assert_not_called()
        self.assertEqual(self.agent.retry().status, "needs_input")
        self.data.sales.assert_called_once()

    def test_missing_requested_month_does_not_fall_back_to_a_different_year(self):
        self.model.interpret.return_value = Intent("actuals", product="A01", period="2027-06")
        self.data.sales = Mock(wraps=self.data.sales)
        reply = self.agent.ask("A01 六月卖得怎么样？")
        self.assertEqual(reply.status, "insufficient_data")
        self.assertIn("2027-06", reply.text)
        self.assertIn("没有该月份的文件", reply.text)
        self.data.sales.assert_not_called()

    def test_unsupported_scope_from_model_never_queries_sales(self):
        self.data.sales = Mock(wraps=self.data.sales)
        self.model.interpret.return_value = Intent("actuals", product="A01", period="2026-06", unsupported="只算送到家的单")
        question = "A01 六月只算送到家的单"
        reply = self.agent.ask(question)
        self.assertEqual(reply.status, "unsupported")
        self.assertIn("只算送到家的单", reply.text)
        self.model.interpret.assert_called_once_with(question, None)
        self.data.sales.assert_not_called()

    def test_invalid_baseline_and_clarification_never_query_sales(self):
        self.data.sales = Mock(wraps=self.data.sales)
        for intent in (Intent("actuals", product="A01", period="2026-05", comparison="2026-06"),
                       Intent("actuals", product="A01", period="2026-05", comparison="2026-05"),
                       Intent("actuals", product="A01", period="2026-05", region="华北"),
                       Intent("clarify")):
            with self.subTest(intent=intent):
                self.model.interpret.return_value = intent
                self.assertEqual(self.agent.ask("A01 还需要确认的查询").status, "needs_input")
        self.data.sales.assert_not_called()

    def test_explicit_metrics_replace_a_prior_single_metric(self):
        self.model.interpret.side_effect = [Intent("actuals", product="A01", period="2026-06", metrics=("净销量",)),
                                            Intent("actuals", inherit=("product", "period"), metrics=("净销量", "净销售额"))]
        first = self.agent.ask("A01 2026-06 销量")
        self.assertNotIn("净销售额", first.text)
        follow_up = self.agent.ask("销量和销售额都看")
        self.assertIn("净销量 16 件；净销售额 160.00 元", follow_up.text)

    def test_personal_alias_resolves_from_the_model_field(self):
        self.agent.set_alias("早餐", "A01")
        self.model.interpret.return_value = Intent("actuals", product="早餐", period="2026-06")
        self.assertIn("晨光拿铁（A01）", self.agent.ask("早餐六月卖得怎么样？").text)
        self.assertEqual(self.agent.previous.product, "A01")

    def test_unspecified_scope_is_not_inherited(self):
        self.model.interpret.side_effect = [Intent("actuals", product="A01", period="2026-06", region="华东"),
                                            Intent("actuals", period="2026-05")]
        self.assertIn("华东", self.agent.ask("A01 2026-06 华东").text)
        self.data.sales = Mock(wraps=self.data.sales)
        self.assertEqual(self.agent.ask("换到五月").status, "needs_input")
        self.data.sales.assert_not_called()

    def test_model_output_rejects_invalid_month_or_unknown_inheritance(self):
        for fields in ({"period": "今年6月"}, {"period": "2026-13"}, {"period": "0000-01"}, {"comparison": "环比"},
                       {"metrics": "净销量"}, {"inherit": ["term"]}):
            with self.subTest(fields=fields), self.assertRaises(ModelError):
                Intent.parse({"kind": "actuals", **fields}, "A01 今年六月")

    def test_intent_cannot_inject_a_product_not_in_query(self):
        with self.assertRaises(ModelError):
            Intent.parse({"kind": "actuals", "product": "晨光拿铁"}, "某个新品卖得如何？")


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.send = self.client.with_options.return_value.messages.create
        self.delays = []
        self.gateway = Gateway("test-model", self.client, clock=lambda: 0, sleep=self.delays.append, jitter=lambda: 0)

    @staticmethod
    def message(params=None, stop="tool_use"):
        call = SimpleNamespace(type="tool_use", name="query_demo_data",
                               input={"kind": "actuals"} if params is None else params)
        return SimpleNamespace(stop_reason=stop, content=[call])

    @staticmethod
    def rate_limit(code=None, delay=None):
        body = {"error": {"code": code}}
        response = SimpleNamespace(status_code=429, headers={"retry-after": delay}, request=None)
        return anthropic.RateLimitError("fixture", response=response, body=body)

    def test_redundant_inheritance_uses_current_query_without_inventing_a_baseline(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        self.send.return_value = self.message({
            "kind": "actuals", "product": "晨光", "period": "2026-06",
            "inherit": ["product", "period", "period"],
        })
        question = "6 月的晨光销售和之前月份比怎么样?"
        for previous in (None, Intent("actuals", product="CF01", period="2025-06", comparison="yoy")):
            with self.subTest(previous=previous):
                agent.previous = previous
                report = agent.ask(question)
                self.assertEqual(report.status, "needs_input", report.text)
                self.assertIn("晨光拿铁（A01）｜全部演示区域｜2026-06", report.text)
                self.assertIn("净销量 16 件；净销售额 160.00 元", report.text)
                self.assertIn("比较基准：待确认", report.text)
                self.assertNotIn("基期 ", report.text)
        self.send.return_value = self.message({"kind": "actuals", "inherit": ["product", "period"], "comparison": "yoy"})
        report = agent.ask("和去年同期比")
        self.assertEqual(report.status, "complete", report.text)
        self.assertIn("比较基准：2025-06", report.text)
        self.assertIn("+60.00%", report.text)

    def test_unknown_inheritance_asks_for_input_without_querying_or_claiming_an_outage(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        data.sales = Mock(wraps=data.sales)
        agent = Agent(self.gateway, data)
        self.send.return_value = self.message({"kind": "actuals", "product": "A01", "period": "2026-06", "inherit": ["area"]})
        reply = agent.ask("A01 六月还是之前的范围")
        self.assertEqual(reply.status, "needs_input", reply.text)
        data.sales.assert_not_called()

    def test_soft_429_retries_once_with_same_model(self):
        self.send.side_effect = [self.rate_limit(delay="2"), self.message()]
        self.gateway.interpret("新品卖得怎么样？", None)
        self.assertEqual(self.delays, [2])
        self.assertEqual(self.send.call_count, 2)
        self.assertTrue(all(c.kwargs["model"] == "test-model" for c in self.send.call_args_list))
        self.assertTrue(all(c.kwargs["max_retries"] == 0 for c in self.client.with_options.call_args_list))

    def test_hard_quota_unknown_429_and_long_delay_do_not_replay(self):
        for code, delay in [("insufficient_quota", "1"), (None, None), (None, "120")]:
            with self.subTest(code=code, delay=delay):
                self.send.reset_mock()
                self.send.side_effect = self.rate_limit(code, delay)
                with self.assertRaises(ModelError):
                    self.gateway.interpret("新品卖得怎么样？", None)
                self.send.assert_called_once()
                self.assertEqual(self.delays, [])

    def test_date_context_refreshes_on_each_question_in_the_same_gateway(self):
        self.gateway.today = Mock(side_effect=[date(2026, 12, 31), date(2027, 1, 1)])
        self.send.return_value = self.message()
        self.gateway.interpret("六月", None)
        self.gateway.interpret("六月", None)
        prompts = [request.kwargs["system"] for request in self.send.call_args_list]
        self.assertIn("今年是 2026 年，当前月份是 2026-12", prompts[0])
        self.assertIn("今年是 2027 年，当前月份是 2027-01", prompts[1])
        self.assertIn("「6 月」「六月」都转为 2027-06", prompts[1])

    def test_connection_drop_is_retried_only_up_to_budget(self):
        self.send.side_effect = anthropic.APIConnectionError(request=None)
        with self.assertRaises(ModelError):
            self.gateway.interpret("新品卖得怎么样？", None)
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(self.delays, [1, 2])

    def test_incomplete_or_wrong_tool_calls_never_query(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        data.sales = Mock(wraps=data.sales)
        agent = Agent(self.gateway, data)
        params = {"kind": "actuals", "product": "A01", "period": "2026-06"}
        block = self.message(params).content[0]
        cases = (
            self.message(params, stop="max_tokens"),
            self.message(params, stop="refusal"),
            SimpleNamespace(stop_reason="tool_use", content=None),
            SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(params))]),
            SimpleNamespace(stop_reason="tool_use", content=[block, block]),
            SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(type="tool_use", name="other", input=params)]),
            self.message(params=[]),
        )
        for message in cases:
            with self.subTest(message=message):
                self.send.return_value = message
                self.assertIn(agent.ask("A01 6 月卖得怎么样？").status, ("needs_input", "model_unavailable"))
        data.sales.assert_not_called()


class MessagesProtocolTest(unittest.TestCase):
    def test_sdk_and_agent_exchange_messages_over_loopback(self):
        requests = []
        question = "A01 6 月卖了几杯？和前一个月比"
        answer = {"kind": "actuals", "product": "A01", "period": "2026-06", "comparison": "mom", "metrics": ["净销量"]}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body, self.headers.get("Authorization"), self.headers.get("X-Api-Key")))
                wire = json.dumps({
                    "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
                    "content": [{"type": "tool_use", "id": "toolu_test", "name": "query_demo_data", "input": answer}],
                    "stop_reason": "tool_use",
                    "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(wire)))
                self.end_headers()
                self.wfile.write(wire)

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            data = DemoData()
            try:
                with (patch("gateway.PROXY_URL", f"http://127.0.0.1:{server.server_port}"),
                      patch.dict(os.environ, {"BASE_AGENT_PROXY_KEY": "test-only",
                                              "ANTHROPIC_AUTH_TOKEN": "must-not-forward"})):
                    model = Gateway("test-model", catalog=data.intent_catalog(), today=lambda: date(2026, 12, 24))
                    agent = Agent(model, data)
                    agent.set_alias("个人测试别名", "A01")
                    with model.client:
                        reply = agent.ask(question)
            finally:
                data.db.close()
                server.shutdown()
                thread.join()
        self.assertEqual([(path, auth, key) for path, _, auth, key in requests],
                         [("/v1/messages", "Bearer test-only", "test-only")])
        body = requests[0][1]
        self.assertEqual([tool["name"] for tool in body["tools"]], ["query_demo_data"])
        self.assertFalse(body["tools"][0]["input_schema"]["additionalProperties"])
        content = body["messages"][0]["content"]
        payload = json.loads(content)
        self.assertEqual(payload["question"], question)
        self.assertIsNone(payload["previous"])
        self.assertEqual(payload["catalog"]["subjects"]["晨光"], ["A01"])
        self.assertIn("2026-06", payload["catalog"]["monthly_files"])
        self.assertIn("净销量", payload["catalog"]["definitions"])
        self.assertNotIn("个人测试别名", content)
        self.assertNotIn("sales", payload["catalog"])
        self.assertIn("今年是 2026 年，当前月份是 2026-12", requests[0][1]["system"])
        self.assertIn("「今年 6 月」「6 月」「六月」都转为 2026-06", requests[0][1]["system"])
        self.assertIn("与 2026-05 相比", reply.text)
        self.assertIn("净销量 16 件", reply.text)
        self.assertNotIn("净销售额", reply.text)
        self.assertEqual(reply.status, "complete")


if __name__ == "__main__":
    unittest.main()
