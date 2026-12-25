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
from unittest.mock import Mock, patch

import anthropic

from agent import Agent, Intent, ModelError, Reply
from campaign import COMPARE, PRODUCTS, SALES, WINDOW, CampaignPlan
from data import DEFAULT_DATA, DemoData
from gateway import FINISH, MAX_ROUNDS, Gateway
from main import command, main

CASES = [json.loads(line) for line in Path(__file__).with_name("golden.jsonl").read_text(encoding="utf-8").splitlines()]


def stub_model():
    """Test business execution without involving the Messages protocol."""
    model = Mock()

    def run(question, previous, execute):
        report = execute(model.interpret(question, previous)).report
        return Reply(report.status, report.render())

    model.run.side_effect = run
    return model


def tool_message(*calls):
    return SimpleNamespace(stop_reason="tool_use", content=[
        SimpleNamespace(type="tool_use", id=f"call_{name}_{index}", name=name, input=params)
        for index, (name, params) in enumerate(calls)
    ])


def finish(*ids):
    return tool_message((FINISH, {"evidence_ids": list(ids)}))


def text_message(text):
    return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])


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
                model = stub_model()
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
        model = stub_model()

        def interpret(question, _):
            self.assertTrue(output.getvalue().endswith("正在处理，可按 Ctrl+C 中断。\n"))
            if question == "今年秋奶卖得怎么样？":
                return Intent("actuals", product="秋奶")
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


class CampaignDeliveryTests(unittest.TestCase):
    def test_natural_language_displays_plan_before_running_without_confirmation(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        question = "秋奶活动期间，外卖卖了多少？"
        client = Mock()
        send = client.with_options.return_value.messages.create
        send.side_effect = [tool_message((SALES, {}), (WINDOW, {"event": "秋奶"}), (PRODUCTS, {})), finish("e1")]
        gateway = Gateway("test-model", client, catalog=data.intent_catalog(), today=lambda: date(2026, 12, 24))
        output = StringIO()
        read_window = data.campaign_window

        def checked_window(event, year):
            self.assertIn("执行计划（自动执行）", output.getvalue())
            self.assertIn(f"3. [{SALES}] 读取活动期间的外卖日销售 CSV", output.getvalue())
            self.assertNotIn("42 件", output.getvalue())
            return read_window(event, year)

        with (patch("sys.argv", ["main.py", "--model", "test-model"]),
              patch("main.Gateway", return_value=gateway), patch("main.DemoData", return_value=data),
              patch.object(data, "campaign_window", side_effect=checked_window) as window,
              patch.object(data, "sales_for") as monthly,
              patch("builtins.input", side_effect=[question, "/quit"]), redirect_stdout(output)):
            main()
        window.assert_called_once_with("立秋第一杯奶茶", 2026)
        monthly.assert_not_called()
        messages = send.call_args.kwargs["messages"]
        self.assertEqual(json.loads(messages[0]["content"])["question"], question)
        self.assertEqual([message["role"] for message in messages], ["user", "assistant", "user"])
        results = messages[-1]["content"]
        self.assertEqual([result["tool_use_id"] for result in results], [call.id for call in messages[1]["content"]])
        sales, calendar, products = [json.loads(result["content"]) for result in results]
        self.assertEqual(sales["evidence_id"], "e1")
        self.assertIn("42 件", sales["values"])
        self.assertEqual(calendar["start_date"], "2026-08-07")
        self.assertEqual(products["skus"], ["MT01", "MT02"])
        self.assertIn("[complete]\n立秋第一杯奶茶｜外卖｜2026-08-07 至 2026-08-09", output.getvalue())
        self.assertIn("净销量 42 件；净销售额 1,060.00 元", output.getvalue())
        self.assertIn("data/delivery_sales/2026-08-09.csv", output.getvalue())

    def test_partial_model_plan_is_completed_before_any_asset_lookup(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        agent = Agent(Gateway("test-model", client, today=lambda: date(2026, 12, 24)), data)
        agent.on_plan = Mock()
        first = tool_message((WINDOW, {"event": "秋奶"}))
        second = tool_message((WINDOW, {"event": "秋奶"}), (PRODUCTS, {"products": ["芋泥奶茶"]}),
                              (SALES, {"metrics": ["净销量"]}))
        with patch.object(data, "campaign_window", wraps=data.campaign_window) as window:
            def next_plan(**request):
                if send.call_count < 3:
                    window.assert_not_called()
                    agent.on_plan.assert_not_called()
                if send.call_count == 1:
                    return first
                if send.call_count == 2:
                    failed = request["messages"][-1]["content"][0]
                    self.assertEqual(failed["tool_use_id"], first.content[0].id)
                    self.assertTrue(failed["is_error"])
                    self.assertEqual(json.loads(failed["content"])["status"], "not_executed")
                    return second
                window.assert_called_once()
                return finish("e1")

            send.side_effect = next_plan
            reply = agent.ask("秋奶活动期间，外卖的芋泥奶茶净销量多少？")
            window.assert_called_once()
        agent.on_plan.assert_called_once()
        self.assertEqual(send.call_count, 3)
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertIn("净销量 13 件", reply.text)
        self.assertNotIn("净销售额", reply.text)

    def test_summary_uses_registered_window_and_delivery_catalog(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            data = DemoData(root)
            self.addCleanup(data.db.close)
            agent = Agent(None, data)
            campaign = "/campaign 秋奶 2026"
            self.assertIn("净销量 42 件", command(agent, campaign).text)
            window = root / "campaign_windows.csv"
            window.write_text("event,year,start_date,end_date\n立秋第一杯奶茶,2026,2026-08-07,2026-08-08\n",
                              encoding="utf-8")
            self.assertIn("净销量 35 件；净销售额 892.00 元", command(agent, campaign).text)
            (root / "delivery_products.csv").write_text("sku\nMT02\n", encoding="utf-8")
            self.assertIn("净销量 13 件；净销售额 364.00 元", command(agent, campaign).text)
            absent = command(agent, "/campaign 秋奶 2027")
            self.assertEqual(absent.status, "insufficient_data")
            self.assertNotIn("净销量", absent.text)

    def test_present_empty_day_counts_as_zero_but_missing_file_blocks_total(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            data = DemoData(root)
            self.addCleanup(data.db.close)
            agent = Agent(None, data)
            daily = root / "delivery_sales" / "2026-08-09.csv"
            daily.write_text("sku,units,cents\n", encoding="utf-8")
            self.assertIn("净销量 35 件", command(agent, "/campaign 秋奶 2026").text)
            daily.unlink()
            blocked = command(agent, "/campaign 秋奶 2026")
            self.assertEqual(blocked.status, "insufficient_data")
            self.assertIn("缺少 data/delivery_sales/2026-08-09.csv", blocked.text)
            self.assertNotIn("净销量", blocked.text)

    def test_invalid_tools_or_year_conflict_do_not_run(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        agent = Agent(Gateway("test-model", client, today=lambda: date(2026, 12, 24)), data)
        agent.on_plan = Mock()
        window = (WINDOW, {"event": "秋奶"})
        products, sales = (PRODUCTS, {}), (SALES, {})
        cases = ((window, products), (window, products, sales, sales),
                 (window, products, sales, ("query_demo_data", {"kind": "actuals"})),
                 (window, (PRODUCTS, {"products": []}), sales),
                 ((WINDOW, {"event": "秋奶", "year_ref": "今年"}), products, sales))
        with patch.object(data, "campaign_window") as calendar:
            for calls in cases:
                with self.subTest(calls=calls):
                    send.return_value = tool_message(*calls)
                    result = agent.ask("2025 年秋奶活动期间，外卖卖了多少？")
                    self.assertEqual(result.status, "needs_input", result.text)
            agent.on_plan.assert_not_called()
            calendar.assert_not_called()
        send.side_effect = [tool_message(window, products, sales), finish("e1")]
        missing = agent.ask("2025 年秋奶活动期间，外卖卖了多少？")
        self.assertEqual(missing.status, "insufficient_data")
        self.assertIn("未登记 2025 年", missing.text)
        self.assertNotIn("42 件", missing.text)

    def test_requested_product_and_comparison_are_separate_tool_steps(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            calendar = root / "campaign_windows.csv"
            with calendar.open("a", encoding="utf-8") as handle:
                handle.write("立秋第一杯奶茶,2025,2025-08-07,2025-08-07\n")
            (root / "delivery_sales" / "2025-08-07.csv").write_text("sku,units,cents\nMT01,99,9900\nMT02,10,28000\n",
                                                                   encoding="utf-8")
            data = DemoData(root)
            self.addCleanup(data.db.close)
            agent = Agent(None, data)
            agent.on_plan = Mock()
            question = "今年秋奶外卖的芋泥奶茶净销量多少，和去年比？"
            plan = CampaignPlan.parse({WINDOW: {"event": "秋奶", "year_ref": "今年"},
                                       PRODUCTS: {"products": ["芋泥奶茶"]}, SALES: {"metrics": ["净销量"]},
                                       COMPARE: {"year_ref": "去年"}}, question, 2026)
            with patch.object(data, "delivery_sales", wraps=data.delivery_sales) as daily:
                result = agent.submit_campaign(plan)
            self.assertEqual(result.status, "complete", result.text)
            self.assertIn("净销量 13 件", result.text)
            self.assertIn("基期 2025-08-07 至 2025-08-07（含首尾）：净销量 10 件", result.text)
            self.assertNotIn("净销售额", result.text)
            self.assertEqual([args.args[-1] for args in daily.call_args_list], [("MT02",), ("MT02",)])
            self.assertIn(f"4. [{COMPARE}] 查 2025 年", agent.on_plan.call_args.args[0].render())

    def test_case_insensitive_event_alias_rejects_two_different_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            asset = root / "business_terms.csv"
            original = asset.read_text(encoding="utf-8").replace("秋奶|", "秋奶|AUTUMN|", 1)
            asset.write_text(original, encoding="utf-8")
            data = DemoData(root)
            self.addCleanup(data.db.close)
            self.assertEqual(command(Agent(None, data), "/campaign autumn 2026").status, "complete")
            asset.write_text(original + "另一场活动,autumn,event,另一场活动。\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不区分大小写"):
                DemoData(root)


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
            model = stub_model()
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

    def test_store_filter_applies_to_both_periods_and_only_checks_selected_coverage(self):
        result = command(self.agent, "/sales 晨光拿铁 2026-06 门店=e1 指标=净销量 对比=环比")
        self.assertEqual(result.status, "complete", result.text)
        self.assertIn("门店 E1（华东）｜2026-06", result.text)
        self.assertIn("净销量 10 件", result.text)
        self.assertIn("基期 2026-05：净销量 8 件", result.text)
        self.assertIn("+25.00%", result.text)
        self.data.db.execute("DELETE FROM sales WHERE sku='A01' AND store_id='E2' AND period='2026-06'")
        self.assertEqual(command(self.agent, "/sales A01 2026-06 门店=E1").status, "complete")
        self.assertEqual(command(self.agent, "/sales A01 2026-06 地区=华东").status, "insufficient_data")

    def test_unknown_or_conflicting_store_never_widens_scope(self):
        with patch.object(self.data, "sales_for", wraps=self.data.sales_for) as sales:
            for option, expected in (("门店=E9", "未登记"), ("门店=E1 地区=华南", "冲突")):
                with self.subTest(option=option):
                    reply = command(self.agent, f"/sales A01 2026-06 {option}")
                    self.assertEqual(reply.status, "needs_input")
                    self.assertIn(expected, reply.text)
            sales.assert_not_called()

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


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.model = stub_model()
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

    def test_why_reports_measured_change_without_claiming_causation(self):
        self.data.sales = Mock(wraps=self.data.sales)
        self.model.interpret.return_value = Intent("why", product="A01", period="2026-06", comparison="mom")
        report = self.agent.ask("A01 2026-06 环比为什么变化？")
        self.assertEqual(report.status, "partial")
        self.assertIn("下降2 件", report.text)
        self.assertIn("无法确认变化原因", report.text)
        self.assertEqual(self.data.sales.call_count, 2)
        self.model.interpret.assert_called_once_with("A01 2026-06 环比为什么变化？", None)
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
        turn = tool_message(("query_demo_data", {"kind": "actuals"} if params is None else params))
        turn.stop_reason = stop
        return turn

    @staticmethod
    def rate_limit(code=None, delay=None):
        body = {"error": {"code": code}}
        response = SimpleNamespace(status_code=429, headers={"retry-after": delay}, request=None)
        return anthropic.RateLimitError("fixture", response=response, body=body)

    def test_redundant_inheritance_uses_current_query_without_inventing_a_baseline(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        proposal = self.message({"kind": "actuals", "product": "晨光", "period": "2026-06",
                                 "inherit": ["product", "period", "period"]})
        question = "6 月的晨光销售和之前月份比怎么样?"
        for previous in (None, Intent("actuals", product="CF01", period="2025-06", comparison="yoy")):
            with self.subTest(previous=previous):
                self.send.side_effect = [proposal, finish("e1")]
                agent.previous = previous
                report = agent.ask(question)
                self.assertEqual(report.status, "needs_input", report.text)
                self.assertIn("晨光拿铁（A01）｜全部演示区域｜2026-06", report.text)
                self.assertIn("净销量 16 件；净销售额 160.00 元", report.text)
                self.assertIn("比较基准：待确认", report.text)
                self.assertNotIn("基期 ", report.text)
        self.send.side_effect = [self.message({"kind": "actuals", "inherit": ["product", "period"],
                                              "comparison": "yoy"}), finish("e1")]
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
        self.send.side_effect = [self.rate_limit(delay="2"), text_message("你好！")]
        self.gateway.run("你好", None, Mock())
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
                    self.gateway.run("新品卖得怎么样？", None, Mock())
                self.send.assert_called_once()
                self.assertEqual(self.delays, [])

    def test_date_context_refreshes_on_each_question_in_the_same_gateway(self):
        self.gateway.today = Mock(side_effect=[date(2026, 12, 31), date(2027, 1, 1)])
        self.send.return_value = text_message("六月。")
        self.gateway.run("六月", None, Mock())
        self.gateway.run("六月", None, Mock())
        prompts = [request.kwargs["system"] for request in self.send.call_args_list]
        self.assertIn("今年是 2026 年，当前月份是 2026-12", prompts[0])
        self.assertIn("今年是 2027 年，当前月份是 2027-01", prompts[1])
        self.assertIn("「6 月」「六月」都转为 2027-06", prompts[1])

    def test_connection_drop_is_retried_only_up_to_budget(self):
        self.send.side_effect = anthropic.APIConnectionError(request=None)
        with self.assertRaises(ModelError):
            self.gateway.run("新品卖得怎么样？", None, Mock())
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(self.delays, [1, 2])

    def test_model_must_preserve_explicit_store_before_query(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        self.gateway.catalog = data.intent_catalog()
        agent = Agent(self.gateway, data)
        proposal = {"kind": "actuals", "product": "晨光拿铁", "period": "2026-06",
                    "comparison": "none", "metrics": ["净销量"]}
        self.send.side_effect = [self.message(proposal), self.message({**proposal, "store": "E1"}), finish("e1")]
        with patch.object(data, "sales", wraps=data.sales) as sales:
            result = agent.ask("2026 年六月 e1 店的晨光拿铁销量如何？")
            sales.assert_called_once_with("A01", "2026-06", None, store="E1")
        failed = self.send.call_args_list[1].kwargs["messages"][-1]["content"][0]
        self.assertTrue(failed["is_error"])
        self.assertIn("没有保留原话的单店范围", failed["content"])
        self.assertEqual(result.status, "complete", result.text)
        self.assertIn("净销量 10 件", result.text)

    def test_direct_answer_ends_without_tools(self):
        execute = Mock()
        text = "你好！我可以帮你查询净销量。"
        self.send.return_value = text_message(text)
        self.assertEqual(self.gateway.run("你好，你能做什么？", None, execute), Reply("complete", text))
        self.send.assert_called_once()
        execute.assert_not_called()

    def test_model_can_choose_a_second_tool_after_seeing_evidence(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        definition = self.message({"kind": "definition", "term": "净销量"})
        actuals = self.message({"kind": "actuals", "product": "A01", "period": "2026-06",
                                "comparison": "none", "metrics": ["净销量"]})

        def respond(**request):
            if self.send.call_count == 1:
                return definition
            feedback = json.loads(request["messages"][-1]["content"][0]["content"])
            if self.send.call_count == 2:
                self.assertEqual(feedback["evidence_id"], "e1")
                self.assertIn("减退货件数", feedback["report"]["facts"][0])
                return actuals
            self.assertEqual(feedback["evidence_id"], "e2")
            self.assertIn("16 件", "".join(feedback["report"]["facts"]))
            return finish("e2", "e1")

        self.send.side_effect = respond
        result = agent.ask("A01 六月的净销量是多少？也解释一下净销量。")
        self.assertEqual(result.status, "complete")
        self.assertIn("净销量 16 件", result.text)
        self.assertIn("减退货件数", result.text)
        self.assertLess(result.text.index("16 件"), result.text.index("减退货件数"))
        self.assertEqual(self.send.call_count, 3)

    def test_unverified_sales_prose_is_not_delivered_before_or_after_lookup(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        false_answer = text_message("A01 的净销量是 999 件。")
        self.send.side_effect = [false_answer,
                                 self.message({"kind": "actuals", "product": "A01", "period": "2026-06",
                                               "comparison": "none"}),
                                 false_answer, finish("not-real"), finish("e1")]
        result = agent.ask("A01 六月卖了多少？")
        self.assertEqual(result.status, "complete", result.text)
        self.assertIn("16 件", result.text)
        self.assertNotIn("999", result.text)
        corrected = self.send.call_args.kwargs["messages"][-1]["content"][0]
        self.assertTrue(corrected["is_error"])
        self.assertIn("证据 ID", corrected["content"])

    def test_repeated_queries_stop_at_round_limit_and_reuse_verified_data(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        self.send.return_value = self.message({"kind": "actuals", "product": "A01", "period": "2026-06",
                                               "comparison": "none"})
        with patch.object(data, "sales", wraps=data.sales) as sales:
            result = agent.ask("A01 六月卖了多少？")
        sales.assert_called_once()
        self.assertEqual(self.send.call_count, MAX_ROUNDS)
        self.assertEqual(result.status, "partial")
        self.assertIn("模型未完成报告", result.text)
        self.assertIn("净销量 16 件", result.text)

    def test_malformed_follow_up_keeps_already_verified_results(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        self.send.side_effect = [self.message({"kind": "actuals", "product": "A01", "period": "2026-06",
                                              "comparison": "none"}), tool_message(("unknown", {}))]
        result = agent.ask("A01 六月卖了多少？")
        self.assertEqual(result.status, "partial")
        self.assertIn("净销量 16 件", result.text)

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
                block = ({"type": "tool_use", "id": "toolu_test", "name": "query_demo_data", "input": answer}
                         if len(requests) == 1 else
                         {"type": "tool_use", "id": "toolu_report", "name": FINISH, "input": {"evidence_ids": ["e1"]}})
                wire = json.dumps({
                    "id": f"msg_test_{len(requests)}", "type": "message", "role": "assistant", "model": body["model"],
                    "content": [block],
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
                         [("/v1/messages", "Bearer test-only", "test-only")] * 2)
        messages = requests[1][1]["messages"]
        self.assertEqual([message["role"] for message in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[1]["content"][0]["id"], "toolu_test")
        observation, = messages[2]["content"]
        self.assertEqual(observation["tool_use_id"], "toolu_test")
        self.assertIn("净销量 16 件", observation["content"])
        body = requests[0][1]
        self.assertEqual([tool["name"] for tool in body["tools"]],
                         ["query_demo_data", WINDOW, PRODUCTS, SALES, COMPARE, FINISH])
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
