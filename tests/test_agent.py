from contextlib import contextmanager, redirect_stdout
import csv
from dataclasses import replace
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copyfile, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import anthropic

from agent import Agent, Intent, ModelBudgetExceeded, ModelError, Reply, build_report
from agent_tools import (CASE_CHECK, FINISH, GET_ASSET, MONTHLY, MY_WAYBILLS, PLAN, PRODUCTS, ROUTE, SALES, SUPPORT_SEARCH,
                         WAYBILL, WINDOW, WIKI_INDEX, WIKI_LOOKUP, BUSINESS_RULE, ReportReview, RequestTools, ToolState)
from campaign import CampaignPlan
from data_tool.layout import DEFAULT_FACTS_ROOT, DEFAULT_POLICY_ROOT
from data_tool.sales import DAILY_COLUMNS, DEFAULT_DATA, BusinessData, SourceCapabilityError
from gateway import MAX_ROUNDS, Gateway
from main import command, main, session_command
from rag_tool.chunks import parse_sections
from rag_tool.knowledge import ROOT as SUPPORT_ROOT, SupportKnowledge, chunks
from rag_tool.models import MODEL_TOKEN_LIMIT, NeuralSearch
from react_agent import MeteredReview
from session import SessionStore
from tokenizers import Tokenizer, models, pre_tokenizers
from tool_results import ToolResultError
from data_tool.waybills import WAYBILLS_FILENAME
from wiki_tool import PolicyWiki
from wiki_tool.compiler import compile_release

CASES = [json.loads(line) for line in Path(__file__).with_name("golden.jsonl").read_text(encoding="utf-8").splitlines()]


def stub_model():
    """Test business execution without involving the Messages protocol."""
    model = Mock()

    def run(question, previous, execute, *, data, trace_tools, show_model_plan, aliases=None, on_continuation=None):
        report = execute(model.interpret(question, previous))
        if on_continuation is not None:
            on_continuation(report.continuation)
        return Reply(report.status, report.render())

    model.run.side_effect = run
    return model


def tool_message(*calls):
    return SimpleNamespace(stop_reason="tool_use", usage=SimpleNamespace(input_tokens=1, output_tokens=1), content=[
        SimpleNamespace(type="tool_use", id=f"call_{name}_{index}", name=name, input=params)
        for index, (name, params) in enumerate(calls)
    ])


NARRATIVE = "以下是此次查询的结果和依据。"


def finish(*ids, narrative=NARRATIVE):
    return tool_message((FINISH, {"evidence_ids": list(ids), "narrative": narrative}))


def latest_receipt(messages):
    return json.loads(messages[-1]["content"][0]["content"])


def copy_waybill_fixture(root):
    root.mkdir()
    copyfile(DEFAULT_FACTS_ROOT / WAYBILLS_FILENAME, root / WAYBILLS_FILENAME)
    return root


@contextmanager
def edit_waybill_fixture(root):
    path = root / WAYBILLS_FILENAME
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    yield rows
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class FixtureGateway(Gateway):
    """Use a fixed reviewer in tests of other agent-loop branches."""

    def _review_report(self, question, today, draft, deadline):
        return MeteredReview(ReportReview(approved=True, scope_matches=True, answer_complete=True, issue="",
                                          policy_coverage_complete=True), tokens=2)


def plan_call():
    return PLAN, {"steps": [
        {"tools": [WINDOW, PRODUCTS], "action": "先对齐日期和外卖范围。"},
        {"tools": [SALES], "action": "按核对过的范围查实绩。"},
        {"tools": [FINISH], "action": "附上口径并报告结果。"},
    ]}


def add_campaign_baseline(data):
    with (data.root / "facts" / "campaign_windows.csv").open("a", encoding="utf-8") as handle:
        handle.write("立秋第一杯奶茶,2025,2025-08-07,2025-08-07\n")
    rows = [",".join(DAILY_COLUMNS)]
    for sku, product in data.products.items():
        if product.launch_month <= "2025-08":
            for region in data.regions:
                net_sales_qty, cents = ({"MT01": (99, 9900), "MT02": (10, 28000)}.get(sku, (0, 0))
                                if region == "华东" else (0, 0))
                rows.extend([f"{sku},{product.name},{region},false,0,0", f"{sku},{product.name},{region},true,{net_sales_qty},{cents}"])
    (data.root / "facts" / "daily_sales" / "2025-08-07.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def copy_iso_week_sales(root):
    copytree(DEFAULT_DATA, root)
    sales = root / "facts" / "daily_sales"
    # Keep the synthetic two-week totals but align the copies to Monday–Sunday.
    for offset in range(14):
        day = date(2026, 12, 10) + timedelta(days=offset)
        (sales / f"{day}.csv").rename(sales / f"{day - timedelta(days=3)}.csv")


def text_message(text):
    return SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                           content=[SimpleNamespace(type="text", text=text)])


def check_case(test, model, case, *, live=False):
    data = BusinessData()
    try:
        reply = Agent(model, data).ask(case["question"])
    finally:
        data.db.close()
    expected_status = case.get("live_status", case["status"]) if live else case["status"]
    test.assertEqual(reply.status, expected_status, reply.text)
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
                model.interpret.return_value = Intent.parse(case["intent"])
                check_case(self, model, case)

    @unittest.skipUnless(os.environ.get("BASE_AGENT_LIVE_EVAL") == "1", "requires explicit opt-in to model usage")
    def test_live_model_on_same_questions(self):
        # The golden expectations are tied to the June 2026 sample and its comparisons.
        data = BusinessData()
        self.addCleanup(data.db.close)
        model = Gateway(os.environ["BASE_AGENT_MODEL"], catalog=data.intent_catalog(), today=lambda: date(2026, 7, 1))
        for case in CASES:
            with self.subTest(question=case["question"]):
                check_case(self, model, case, live=True)


class BusinessCLITest(unittest.TestCase):
    def test_startup_without_arguments_uses_defaults_without_building_a_missing_help_index(self):
        missing = Path(self.enterContext(TemporaryDirectory())) / "help.sqlite3"
        open_prebuilt = SupportKnowledge.open_prebuilt
        with (patch.dict(os.environ, {"BASE_AGENT_MODEL": ""}),
              patch("sys.argv", ["main.py"]),
              patch("main.DEFAULT_SESSION_DB", missing.with_name("sessions.sqlite3")),
              patch.object(SupportKnowledge, "open_prebuilt", side_effect=lambda config, **kw:
                           open_prebuilt(config, index_path=missing, **kw)) as opener,
              patch("main.Gateway", return_value=stub_model()) as gateway,
              patch("builtins.input", return_value="/quit"), redirect_stdout(StringIO())):
            main()
        gateway.assert_called_once()
        opener.assert_called_once_with(None, allow_unavailable=True)
        self.assertEqual(gateway.call_args.args[0], "anthropic/openai/gpt-6.2-sol")
        self.assertEqual(gateway.call_args.kwargs["customer"], "customer-alice")
        self.assertIsInstance(gateway.call_args.kwargs["policy_wiki"], PolicyWiki)
        self.assertFalse(missing.exists())

    def test_offline_does_not_load_knowledge_or_a_model(self):
        with (patch("sys.argv", ["main.py", "--offline"]),
              patch("main.Gateway") as gateway, patch("main.SupportKnowledge") as support, patch("main.PolicyWiki") as wiki,
              patch("builtins.input", return_value="/quit"), redirect_stdout(StringIO())):
            main()
        gateway.assert_not_called()
        support.assert_not_called()
        wiki.assert_not_called()

    def test_event_question_shows_progress_and_allows_next_question(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        output = StringIO()
        model = stub_model()

        def interpret(question, _):
            self.assertTrue(output.getvalue().endswith("正在处理，可按 Ctrl+C 中断。\n"))
            if question == "2026 年秋奶卖得怎么样？":
                return Intent("actuals", event="秋奶", event_year="2026")
            self.assertEqual(question, "净销量是什么意思？")
            return Intent("definition", term="净销量")

        model.interpret.side_effect = interpret
        with (patch("sys.argv", ["main.py", "--model", "test-model"]),
              patch("main.Gateway", return_value=model),
              patch("main.BusinessData", return_value=data),
              patch("builtins.input", side_effect=["2026 年秋奶卖得怎么样？", "净销量是什么意思？", "/quit"]),
              redirect_stdout(output)):
            main()

        text = output.getvalue()
        self.assertIn("[complete]\n全部商品｜立秋第一杯奶茶｜2026-08-07 至 2026-08-09｜全渠道", text)
        self.assertIn("data/facts/daily_sales/2026-08-09.csv", text)
        self.assertIn("[complete]\n净销量：", text)
        self.assertEqual(model.interpret.call_count, 2)


class CampaignDeliveryTests(unittest.TestCase):
    def test_fatal_tool_displays_error_and_ends_the_batch(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        send.side_effect = [tool_message(plan_call()),
                            tool_message((WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026}), (PRODUCTS, {}))]
        gateway = FixtureGateway("test-model", client, today=lambda: date(2026, 12, 24))
        data = BusinessData()
        output = StringIO()
        with TemporaryDirectory() as directory:
            db = Path(directory) / "sessions.sqlite3"
            with (patch.object(data, "campaign_window", side_effect=PermissionError("mock disk error")) as calendar,
                  patch.object(data, "delivery_products", side_effect=PermissionError("mock disk error")) as products,
                  patch.object(data, "daily_by_channel") as sales,
                  patch("main.Gateway", return_value=gateway), patch("main.BusinessData", return_value=data),
                  patch("sys.argv", ["main.py", "--model", "test-model", "--session-db", str(db)]),
                  patch("builtins.input", side_effect=["秋奶活动期间，外卖卖了多少？", "/quit"]),
                  redirect_stdout(output)):
                main()
            self.assertEqual(calendar.call_count + products.call_count, 1)
            sales.assert_not_called()
            self.assertEqual(send.call_count, 2)
            store = SessionStore(db)
            try:
                state = store.latest().checkpoint["channel_values"]
                self.assertEqual(state["reply"].status, "error")
                outcomes = [msg for msg in state["messages"] if msg.type == "tool" and msg.name in (WINDOW, PRODUCTS)]
                self.assertCountEqual([msg.name for msg in outcomes], [WINDOW, PRODUCTS])
                self.assertTrue(all(msg.status == "error" for msg in outcomes))
            finally:
                store.close()
        self.assertEqual(output.getvalue().count("[error]"), 1)
        self.assertIn("PermissionError", output.getvalue())
        self.assertNotIn("[partial]", output.getvalue())

    def test_natural_language_shows_model_plan_then_actual_tools_before_execution(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        question = "秋奶活动期间，外卖卖了多少？"
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = FixtureGateway("test-model", client, catalog=data.intent_catalog(), today=lambda: date(2026, 12, 24))
        output = StringIO()
        read_window, read_products = data.campaign_window, data.delivery_products
        cli_thread = get_ident()
        workers = set()

        def check_first_round():
            workers.add(get_ident())
            text = output.getvalue()
            plan = "[执行计划]\n1. 先对齐日期和外卖范围。\n2. 按核对过的范围查实绩。\n3. 附上口径并报告结果。"
            self.assertIn(plan + "\n[模型第 2 轮] 2 个工具请求", text)
            self.assertIn(f"  {PRODUCTS} {{}}", text)
            self.assertIn(f'  {WINDOW} {{"kind": "campaign", "event": "秋奶", "year": 2026}}', text)
            self.assertNotIn(SALES, text)
            self.assertNotIn(FINISH, text)

        def checked_window(event, year):
            check_first_round()
            return read_window(event, year)

        def checked_products():
            check_first_round()
            return read_products()

        def respond(**request):
            messages = request["messages"]
            offered = {tool["name"] for tool in request["tools"]}
            if send.call_count == 1:
                self.assertEqual(json.loads(messages[0]["content"])["question"], question)
                self.assertEqual(offered, {PLAN, GET_ASSET, MONTHLY, WINDOW, SALES})
                return tool_message(plan_call())
            calls, feedback = messages[-2]["content"], messages[-1]["content"]
            self.assertEqual({item["tool_use_id"] for item in feedback}, {call["id"] for call in calls})
            self.assertFalse(any(item["is_error"] for item in feedback))
            if send.call_count == 2:
                window.assert_not_called()
                products.assert_not_called()
                acknowledgement = json.loads(feedback[0]["content"])
                self.assertEqual(acknowledgement["status"], "plan_displayed")
                self.assertEqual(acknowledgement["steps"], plan_call()[1]["steps"])
                self.assertTrue({WINDOW, PRODUCTS} <= offered)
                product_tool = next(tool for tool in request["tools"] if tool["name"] == PRODUCTS)
                self.assertNotIn("window_id", product_tool["input_schema"]["properties"])
                return tool_message((PRODUCTS, {}), (WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026}))
            if send.call_count == 3:
                observed = {item["tool_use_id"]: json.loads(item["content"]) for item in feedback}
                products_result, window_result = (observed[call["id"]] for call in calls)
                self.assertEqual(products_result["skus"], ["MT01", "MT02"])
                self.assertEqual(window_result["current"][1], "2026-08-07")
                sales_tool = next(tool for tool in request["tools"] if tool["name"] == SALES)
                self.assertTrue({"day", "window_id", "scope_id", "channel"} <= sales_tool["input_schema"]["properties"].keys())
                self.assertNotIn("start_date", sales_tool["input_schema"]["properties"])
                return tool_message((SALES, {"window_id": window_result["window_id"],
                                             "scope_id": products_result["scope_id"], "channel": "delivery"}))
            observed = latest_receipt(messages)
            report = observed["report"]
            self.assertIn("适售商品｜外卖｜立秋第一杯奶茶（2026-08-07 至 2026-08-09）", report["facts"])
            net_sales_qty, cents = (metric["integer"] for metric in report["sales"]["current"])
            return finish(observed["evidence_id"], narrative=f"适售商品外卖净销量 {net_sales_qty} 件，净销售额 {cents / 100:,.2f} 元。")

        send.side_effect = respond
        with (TemporaryDirectory() as session_dir,
              patch("sys.argv", ["main.py", "--model", "test-model", "--session-db", str(Path(session_dir) / "test.sqlite3")]),
              patch("main.Gateway", return_value=gateway), patch("main.BusinessData", return_value=data),
              patch.object(data, "campaign_window", side_effect=checked_window) as window,
              patch.object(data, "delivery_products", side_effect=checked_products) as products,
              patch.object(data, "sales_for") as monthly,
              patch("builtins.input", side_effect=[question, "/quit"]), redirect_stdout(output)):
            main()
        window.assert_called_once_with("立秋第一杯奶茶", 2026)
        products.assert_called_once_with()
        monthly.assert_not_called()
        self.assertNotIn(cli_thread, workers)
        self.assertEqual(send.call_count, 4)
        self.assertIn(f"[模型第 3 轮] 1 个工具请求\n  {SALES}", output.getvalue())
        narrative = "适售商品外卖净销量 42 件，净销售额 1,060.00 元。"
        self.assertIn(f'[模型第 4 轮] 1 个工具请求\n  {FINISH} {{"evidence_ids": ["e1"]}}\n', output.getvalue())
        self.assertIn("[工具汇总] 3 轮提交工具，共 4 个请求。", output.getvalue())
        self.assertNotIn("执行计划（自动执行）", output.getvalue())
        self.assertIn(f"[complete]\n{narrative}", output.getvalue())
        self.assertEqual(output.getvalue().count(narrative), 1, "候选正文不能在审核前的工具请求中显示")
        self.assertIn("data/facts/daily_sales/2026-08-09.csv", output.getvalue())

    def test_delivery_question_does_not_narrow_the_next_product_question(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        first = "秋奶活动期间，外卖卖了多少？"
        second = "秋奶活动期间，晨光销售如何?"
        client = Mock()
        send = client.with_options.return_value.messages.create
        agent = Agent(FixtureGateway("test-model", client, catalog=data.intent_catalog(), today=lambda: date(2026, 12, 24)), data)
        agent.on_model_plan = Mock()

        def respond(**request):
            messages = request["messages"]
            payload = json.loads(messages[0]["content"])
            if payload["question"] == first:
                if len(messages) == 1:
                    return tool_message(plan_call())
                if len(messages) == 3:
                    return tool_message((WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026}), (PRODUCTS, {}))
                if len(messages) == 5:
                    observations = [json.loads(item["content"]) for item in messages[-1]["content"]]
                    window = next(result["window_id"] for result in observations if "window_id" in result)
                    products = next(result["scope_id"] for result in observations if "scope_id" in result)
                    return tool_message((SALES, {"window_id": window, "scope_id": products, "channel": "delivery"}))
                observed = latest_receipt(messages)
                net_sales_qty = observed["report"]["sales"]["current"][0]["integer"]
                return finish(observed["evidence_id"], narrative=f"活动期间外卖净销量 {net_sales_qty} 件。")
            self.assertEqual(payload["question"], second)
            self.assertIsNone(payload["previous"])
            if len(messages) == 1:
                return tool_message((WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026}))
            if len(messages) == 3:
                observed = latest_receipt(messages)
                return tool_message((SALES, {"window_id": observed["window_id"], "product": "晨光", "channel": "all"}))
            observed = latest_receipt(messages)
            sales = observed["report"]["sales"]
            self.assertEqual((sales["skus"], sales["channel"]), (["A01"], "all"))
            return finish(observed["evidence_id"], narrative=f"活动期间晨光拿铁全渠道净销量 {sales['current'][0]['integer']} 件。")

        send.side_effect = respond
        with (patch.object(data, "campaign_window", wraps=data.campaign_window) as window,
              patch.object(data, "delivery_products", wraps=data.delivery_products) as products,
              patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as daily,
              patch.object(data, "sales_for", wraps=data.sales_for) as monthly):
            first_reply = agent.ask(first)
            second_reply = agent.ask(second)
        self.assertEqual(first_reply.status, "complete", first_reply.text)
        self.assertIn("净销量 42 件", first_reply.text)
        self.assertEqual(second_reply.status, "complete", second_reply.text)
        self.assertIn("晨光拿铁全渠道", second_reply.text)
        self.assertIn("净销量 15 件", second_reply.text)
        self.assertNotIn("不在外卖商品目录", second_reply.text)
        agent.on_model_plan.assert_called_once()
        self.assertEqual(window.call_count, 2)  # Both questions use the calendar; only the first uses delivery data.
        products.assert_called_once()
        self.assertEqual([call.args[2] for call in daily.call_args_list], [("MT01", "MT02"), ("A01",)])
        monthly.assert_not_called()

    @unittest.skipUnless(os.environ.get("BASE_AGENT_LIVE_EVAL") == "1", "requires explicit opt-in to model usage")
    def test_live_consecutive_questions_preserve_channel_scope(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = Gateway(os.environ["BASE_AGENT_MODEL"], catalog=data.intent_catalog(), today=lambda: date(2026, 12, 25))
        self.addCleanup(gateway.client.close)
        agent = Agent(gateway, data)
        executed = set()

        def trace(turn, calls, rejected):
            if not rejected:
                executed.update(calls)

        agent.on_tool_round = trace
        first = agent.ask("秋奶活动期间，外卖卖了多少？")
        self.assertEqual(first.status, "complete", first.text)
        self.assertIn("净销量 42 件", first.text)
        self.assertIn(SALES, executed)
        executed.clear()
        second = agent.ask("秋奶活动期间，晨光销售如何?")
        self.assertEqual(second.status, "complete", second.text)
        self.assertIn("晨光拿铁（A01）｜全渠道｜立秋第一杯奶茶（2026-08-07 至 2026-08-09）", second.text)
        self.assertIn("净销量 15 件", second.text)
        self.assertIn(SALES, executed)
        self.assertNotIn(PRODUCTS, executed)

    def test_uncovered_tool_or_invalid_plan_does_not_start_lookup(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        shown = Mock()
        t = RequestTools("秋奶活动期间，外卖卖了多少？", 2026, data, Mock(), shown)
        window = {"kind": "campaign", "event": "秋奶", "year": 2026}
        with patch.object(data, "campaign_window") as read_window:
            with self.assertRaisesRegex(ValueError, "单独提交.*适售目录的计划"):
                t.prepare_batch([(WINDOW, window), (PRODUCTS, {})])
            bad_plan = plan_call()[1]
            bad_plan["steps"][0]["action"] = "无效\x1b[31m动作"
            with self.assertRaises(ValueError):
                t.invoke(PLAN, bad_plan)
            read_window.assert_not_called()
        shown.assert_not_called()

    def test_catalog_plan_does_not_require_sales_tools_or_a_literal_channel_label(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        tools = RequestTools("芋泥这款可以配送吗？", 2026, data, Mock())
        plan = {"steps": [{"tools": [PRODUCTS], "action": "核对配送可售商品。"}]}
        with (patch.object(data, "campaign_window") as calendar, patch.object(data, "daily_by_channel") as sales):
            tools.invoke(PLAN, plan)
            args = {"products": ["MT02"]}
            tools.prepare_batch([(PRODUCTS, args)])
            result = tools.invoke(PRODUCTS, args)
        self.assertEqual(tuple(result["skus"]), ("MT02",))
        calendar.assert_not_called()
        sales.assert_not_called()

    def test_scope_handles_are_request_local_and_repeated_sales_are_not_executed_twice(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        question = "秋奶活动期间，外卖的芋泥奶茶净销量多少？"
        tools = RequestTools(question, 2026, data, Mock())
        self.assertEqual([tool.name for tool in tools.tools.values()], [tool.func.__name__ for tool in tools.tools.values()])
        self.assertNotIn("_record", tools.tools)
        scope = tools.invoke(PRODUCTS, {"products": ["芋泥奶茶"]})
        self.assertIsNone(tools.state.window)
        other = RequestTools(question, 2026, data, Mock())
        with patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as daily:
            with self.assertRaisesRegex(ValueError, "句柄"):
                tools.invoke(SALES, {"window_id": "invented", "scope_id": scope["scope_id"], "channel": "delivery"})
            window = tools.invoke(WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026})
            with self.assertRaisesRegex(ValueError, "句柄"):
                tools.invoke(SALES, {"window_id": window["window_id"], "scope_id": "invented", "channel": "delivery"})
            params = {"window_id": window["window_id"], "scope_id": scope["scope_id"], "channel": "delivery", "metrics": ["净销量"]}
            with self.assertRaisesRegex(ValueError, "句柄"):
                other.invoke(SALES, params)
            daily.assert_not_called()
            first = tools.invoke(SALES, params)
            self.assertEqual(tools.invoke(SALES, params), first)
            daily.assert_called_once()
        current = first["report"]["sales"]["current"]
        self.assertEqual([(metric["name"], metric["integer"]) for metric in current], [("净销量", 13)])

    def test_campaign_delivery_includes_actual_sales_outside_eligibility_catalogue(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "data"
        copytree(DEFAULT_DATA, root)
        path = root / "facts" / "daily_sales" / "2026-08-07.csv"
        before = path.read_text(encoding="utf-8")
        recorded = "CF01,经典美式,华东,true,0,0"
        self.assertIn(recorded, before)
        path.write_text(before.replace(recorded, "CF01,经典美式,华东,true,5,8000", 1), encoding="utf-8")
        data = BusinessData(root)
        self.addCleanup(data.db.close)

        broad = RequestTools("秋奶活动期间，外卖卖了多少？", 2026, data, Mock())
        window = broad.invoke(WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026})
        query = {"window_id": window["window_id"], "channel": "delivery"}
        broad_result = broad.invoke(SALES, query)["report"]
        self.assertEqual(broad_result["status"], "complete", broad_result)
        self.assertIn("CF01", broad_result["sales"]["skus"])
        self.assertNotIn("sku", broad_result["source_selection"]["required"]["filters"])
        self.assertEqual([metric["integer"] for metric in broad_result["sales"]["current"]], [47, 114000])
        self.assertNotIn("delivery_products.csv", broad_result["source"])

        explicit = RequestTools("秋奶活动期间，仅统计外卖适售商品在外卖渠道的实际成交。", 2026, data, Mock())
        window = explicit.invoke(WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026})
        scope = explicit.invoke(PRODUCTS, {})
        filtered = explicit.invoke(SALES, {**query, "window_id": window["window_id"],
                                           "scope_id": scope["scope_id"]})["report"]
        self.assertEqual(tuple(filtered["sales"]["skus"]), ("MT01", "MT02"))
        self.assertEqual([metric["integer"] for metric in filtered["sales"]["current"]], [42, 106000])
        self.assertIn("delivery_products.csv", filtered["source"])

    def test_replacing_product_scope_invalidates_its_old_observation(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        question = "秋奶活动的芋泥奶茶和经典红茶奶茶外卖各卖了多少？"
        t = RequestTools(question, 2026, data, Mock())
        window = t.invoke(WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026})
        params = {"window_id": window["window_id"], "channel": "delivery"}
        first = t.invoke(PRODUCTS, {"products": ["芋泥奶茶"]})
        old = t.invoke(SALES, {**params, "scope_id": first["scope_id"]})
        other = t.invoke(PRODUCTS, {"products": ["经典红茶奶茶"]})
        with self.assertRaisesRegex(ValueError, "句柄"):
            t.invoke(SALES, {**params, "scope_id": first["scope_id"]})
        current = t.invoke(SALES, {**params, "scope_id": other["scope_id"]})
        with self.assertRaisesRegex(ValueError, "证据 ID"):
            t.invoke(FINISH, {"evidence_ids": [old["evidence_id"], current["evidence_id"]], "narrative": NARRATIVE})

    def test_changing_window_keeps_product_scope_but_invalidates_old_sales(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        data.event_names["另一活动"] = "另一活动"
        tools = RequestTools("秋奶和另一活动的外卖卖了多少？", 2026, data, Mock())
        with patch.object(data, "campaign_window", side_effect=[(date(2026, 8, 7),) * 2, (date(2026, 8, 8),) * 2]):
            first = tools.invoke(WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026})
            products = tools.invoke(PRODUCTS, {})
            args = {"window_id": first["window_id"], "scope_id": products["scope_id"], "channel": "delivery"}
            old = tools.invoke(SALES, args)
            other = tools.invoke(WINDOW, {"kind": "campaign", "event": "另一活动", "year": 2026})
            with self.assertRaisesRegex(ValueError, "句柄"):
                tools.invoke(SALES, args)
            fresh = tools.invoke(SALES, {**args, "window_id": other["window_id"]})
        self.assertIn("净销量 15 件", "".join(fresh["report"]["facts"]))
        with self.assertRaisesRegex(ValueError, "证据 ID"):
            tools.invoke(FINISH, {"evidence_ids": [old["evidence_id"], fresh["evidence_id"]], "narrative": NARRATIVE})

    def test_summary_uses_registered_window_and_delivery_catalog(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            data = BusinessData(root)
            self.addCleanup(data.db.close)
            agent = Agent(None, data)
            campaign = "/campaign 秋奶 2026"
            self.assertIn("净销量 42 件", command(agent, campaign).text)
            window = root / "facts" / "campaign_windows.csv"
            window.write_text("event,year,start_date,end_date\n立秋第一杯奶茶,2026,2026-08-07,2026-08-08\n",
                              encoding="utf-8")
            self.assertIn("净销量 35 件；净销售额 892.00 元", command(agent, campaign).text)
            (root / "facts" / "delivery_products.csv").write_text("sku\nMT02\n", encoding="utf-8")
            self.assertIn("净销量 13 件；净销售额 364.00 元", command(agent, campaign).text)
            absent = command(agent, "/campaign 秋奶 2027")
            self.assertEqual(absent.status, "insufficient_data")
            self.assertNotIn("净销量", absent.text)

    def test_incomplete_daily_partition_and_missing_file_both_block_total(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            data = BusinessData(root)
            self.addCleanup(data.db.close)
            agent = Agent(None, data)
            daily = root / "facts" / "daily_sales" / "2026-08-09.csv"
            daily.write_text(",".join(DAILY_COLUMNS) + "\n", encoding="utf-8")
            incomplete = command(agent, "/campaign 秋奶 2026")
            self.assertEqual(incomplete.status, "insufficient_data")
            self.assertIn("不能按零处理", incomplete.text)
            self.assertNotIn("净销量", incomplete.text)
            daily.unlink()
            blocked = command(agent, "/campaign 秋奶 2026")
            self.assertEqual(blocked.status, "insufficient_data")
            self.assertIn("缺少 data/facts/daily_sales/2026-08-09.csv", blocked.text)
            self.assertNotIn("净销量", blocked.text)

    def test_invalid_tool_batches_and_unparsed_year_do_not_run(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        agent = Agent(FixtureGateway("test-model", client, today=lambda: date(2026, 12, 24)), data)
        agent.on_tool_round = Mock()
        window = (WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2025})
        guess = (SALES, {"window_id": "invented", "scope_id": "invented", "channel": "delivery"})
        plan = plan_call()
        cases = ((window, (PRODUCTS, {"window_id": "invented"})),
                 (guess,), (window, (PRODUCTS, {}), guess),
                 (window, (PRODUCTS, {"products": []})),
                 ((WINDOW, {"kind": "campaign", "event": "秋奶"}),),
                 ((WINDOW, {"kind": "campaign", "event": "秋奶", "year": "今年"}),))
        question = "2025 年秋奶活动期间，外卖卖了多少？"
        abort = tool_message(("unknown", {}))
        agent.on_model_plan = Mock()
        with (patch.object(data, "campaign_window") as calendar,
              patch.object(data, "delivery_products") as products,
              patch.object(data, "daily_by_channel") as sales):
            mixed = tool_message(plan, window, (PRODUCTS, {}))
            send.side_effect = [mixed, abort]
            self.assertEqual(agent.ask(question).status, "error")
            feedback = send.call_args.kwargs["messages"][-1]["content"]
            self.assertEqual({item["tool_use_id"] for item in feedback}, {call.id for call in mixed.content})
            self.assertTrue(all(item["is_error"] for item in feedback))
            agent.on_model_plan.assert_not_called()
            for calls in cases:
                with self.subTest(calls=calls):
                    send.side_effect = [tool_message(plan), tool_message(*calls), abort]
                    result = agent.ask(question)
                    self.assertEqual(result.status, "error", result.text)
            self.assertTrue(agent.on_tool_round.call_args_list[0].args[2])
            calendar.assert_not_called()
            products.assert_not_called()
            sales.assert_not_called()
        # A successful product lookup in the same batch must not erase a real calendar failure.
        send.side_effect = [tool_message(plan), tool_message(window, (PRODUCTS, {})), finish("e1")]
        missing = agent.ask("2025 年秋奶活动期间，外卖卖了多少？")
        self.assertEqual(missing.status, "insufficient_data")
        receipt = latest_receipt(send.call_args.kwargs["messages"])["report"]
        self.assertIn("未登记 2025 年", "".join(receipt["notes"]))
        self.assertNotIn("42 件", missing.text)

    def test_tool_errors_report_relative_data_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            (root / "facts" / "campaign_windows.csv").write_text("wrong_header\n", encoding="utf-8")
            data = BusinessData(root)
            self.addCleanup(data.db.close)
            client = Mock()
            send = client.with_options.return_value.messages.create
            send.side_effect = [tool_message(plan_call()), tool_message((WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026})),
                                tool_message(("unknown", {}))]
            agent = Agent(FixtureGateway("test-model", client), data)
            self.assertEqual(agent.ask("秋奶外卖卖了多少？").status, "error")
            outcome = send.call_args.kwargs["messages"][-1]["content"][0]
            self.assertTrue(outcome["is_error"])
            self.assertIn("data/facts/campaign_windows.csv", outcome["content"])
            self.assertNotIn(directory, outcome["content"])

    def test_requested_product_and_comparison_use_one_sales_tool_call(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            data = BusinessData(root)
            self.addCleanup(data.db.close)
            add_campaign_baseline(data)
            question = "2026 年秋奶外卖的芋泥奶茶净销量多少，和 2025 年比？"
            t = RequestTools(question, 2026, data, Mock())
            with patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as daily:
                w = t.invoke(WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026,
                                      "comparison": "explicit", "baseline": "2025"})
                self.assertEqual(list(w["current"][1:]), ["2026-08-07", "2026-08-09"])
                self.assertEqual(list(w["baseline"][1:]), ["2025-08-07", "2025-08-07"])
                scope = t.invoke(PRODUCTS, {"products": ["芋泥奶茶"]})
                daily.assert_not_called()
                sales = t.invoke(SALES, {"window_id": w["window_id"], "scope_id": scope["scope_id"],
                                         "channel": "delivery", "metrics": ["净销量"]})
                self.assertNotIn("sales_id", sales)
                self.assertEqual(daily.call_count, 2)
                self.assertCountEqual([call.args[:3] for call in daily.call_args_list], [
                    (date(2026, 8, 7), date(2026, 8, 9), ("MT02",)),
                    (date(2025, 8, 7), date(2025, 8, 7), ("MT02",)),
                ])
            receipt = sales["report"]
            self.assertEqual(receipt["status"], "complete")
            facts = "\n".join(receipt["facts"])
            self.assertIn("净销量 13 件", facts)
            self.assertIn("基期 立秋第一杯奶茶（2025-08-07）：净销量 10 件", facts)
            self.assertIn("外卖商品：MT02（外卖渠道）", facts)
            self.assertNotIn("净销售额", facts)
            offline = Agent(None, data).submit_campaign(CampaignPlan("秋奶", 2026, ("芋泥奶茶",), ("净销量",), 2025))
            self.assertEqual(receipt["status"], offline.status)
            self.assertIn("净销量 13 件", offline.text)
            self.assertIn("基期 2025-08-07 至 2025-08-07（含首尾）：净销量 10 件", offline.text)
            self.assertNotIn("净销售额", offline.text)

    def test_previous_registered_campaign_is_not_the_same_as_previous_year(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "data"
        copytree(DEFAULT_DATA, root)
        with (root / "facts" / "campaign_windows.csv").open("a", encoding="utf-8") as handle:
            handle.write("立秋第一杯奶茶,2022,2022-08-07,2022-08-07\n"
                         "立秋第一杯奶茶,2024,2024-08-07,2024-08-08\n")
        data = BusinessData(root)
        self.addCleanup(data.db.close)
        tools = RequestTools("比较今年秋奶和前一次活动。", 2026, data, Mock())
        args = {"kind": "campaign", "event": "秋奶", "year": 2026}
        previous = tools.invoke(WINDOW, {**args, "comparison": "previous_period"})
        self.assertEqual(previous["baseline"], ["立秋第一杯奶茶", "2024-08-07", "2024-08-08"])
        self.assertIsNone(previous["baseline_note"])
        previous_year = tools.invoke(WINDOW, {**args, "comparison": "previous_year"})
        self.assertIsNone(previous_year["baseline"])
        self.assertIn("未登记 2025 年", previous_year["baseline_note"])

    def test_case_insensitive_event_alias_rejects_two_different_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            asset = root / "semantics" / "business_terms.csv"
            original = asset.read_text(encoding="utf-8").replace("秋奶|", "秋奶|AUTUMN|", 1)
            asset.write_text(original, encoding="utf-8")
            data = BusinessData(root)
            self.addCleanup(data.db.close)
            self.assertEqual(command(Agent(None, data), "/campaign autumn 2026").status, "complete")
            asset.write_text(original + "另一场活动,autumn,event,另一场活动。\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不区分大小写"):
                BusinessData(root)


class FiscalWeekTests(unittest.TestCase):
    TODAY = date(2026, 12, 26)
    QUESTION = "华东上个财务周比前一财务周为什么下滑，外卖贡献多少？"
    CURRENT = {"label": "2026-W51", "start": "2026-12-14", "end": "2026-12-20"}
    BASELINE = {"label": "2026-W50", "start": "2026-12-07", "end": "2026-12-13"}
    CURRENT_ONLY = {"kind": "fiscal_week", "current": CURRENT}
    ARGS = {**CURRENT_ONLY, "comparison": "previous_period", "baseline": BASELINE}
    SALES_ARGS = {"region": "华东", "channel": "all", "breakdown": True}
    SOURCE = "data/rules/sales.json#sales（v5）"

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "data"
        copy_iso_week_sales(root)
        self.data = BusinessData(root)
        self.addCleanup(self.data.db.close)
        self.client = Mock()
        self.gateway = Gateway("test-model", self.client, today=lambda: self.TODAY, clock=lambda: 0)
        self.send = self.client.with_options.return_value.messages.create
        self.agent = Agent(self.gateway, self.data)

    def model(self, window_args, sales_args=None):
        first_call = self.send.call_count + 1

        def respond(**request):
            names = {tool["name"] for tool in request["tools"]}
            if names == {"review_report"}:
                return tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))
            if self.send.call_count == first_call:
                self.assertTrue({WINDOW, SALES} <= names)
                return tool_message((PLAN, {"steps": [
                    {"tools": [WINDOW], "action": "核对本期财务周和比较基期。"},
                    {"tools": [SALES], "action": "按同一地区查两期销量并计算渠道贡献。"},
                    {"tools": [FINISH], "action": "说明变化和证据边界。"},
                ]}))
            observed = latest_receipt(request["messages"])
            if observed["status"] == "plan_displayed":
                return tool_message((WINDOW, window_args))
            if observed["status"] == "ok":
                return tool_message((SALES, {"window_id": observed["window_id"], **(sales_args or self.SALES_ARGS)}))
            if observed["status"] == "needs_input":
                return finish(observed["evidence_id"], narrative="本期为 2026-W51。请确认基期：前一财务周、去年同期，还是指定周编号？")
            sales = observed["report"]["sales"]
            contribution = sales["by_channel"]["delivery"]["contribution_pp"]["净销售额"]
            narrative = (f"{sales['region']}全渠道本期 {sales['period']}，基期 {sales['comparison_period']}，"
                         f"外卖对净销售额变化贡献 {contribution} 个百分点；无法确认经营原因。")
            return finish(observed["evidence_id"], narrative=narrative)

        self.send.side_effect = respond

    def sessions(self, requires_approval=False):
        directory = self.enterContext(TemporaryDirectory())
        store = SessionStore(Path(directory) / "sessions.sqlite3")
        self.addCleanup(store.close)
        self.gateway.sessions, self.gateway.session_id = store, "fiscal-session"
        self.gateway.requires_approval = requires_approval
        return store

    def test_trace_lists_fiscal_checkpoints_without_replaying_the_request(self):
        store = self.sessions()
        self.send.side_effect = [text_message("上一问的答复"), tool_message(("review_report", {
            "approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))]
        self.assertEqual(self.agent.ask("早上好").status, "complete")
        self.model(self.ARGS)
        with patch.object(self.data, "daily_by_channel", wraps=self.data.daily_by_channel) as reads:
            self.assertEqual(self.agent.ask(self.QUESTION).status, "partial")
            before = store.latest().config
            calls = self.send.call_count
            trace = session_command(self.agent, self.gateway, "/trace")
        self.assertEqual(trace.status, "complete", trace.text)
        for text in ("[执行轨迹]", "模型轮 1", "模型轮 4", "审核 1", "Token", "证据 e1", "下一步：结束",
                     "请求 resolve_sales_window", "回执 resolve_sales_window", "2026-W50", "2026-W51",
                     "请求 query_daily_sales", "回执 query_daily_sales", "-12.00 个百分点",
                     '"source_selection": {"id": "daily_sales"', '"groups": ["channel"]',
                     "report_reviewed", "本轮状态：[partial]"):
            self.assertIn(text, trace.text)
        self.assertNotIn("早上好", trace.text)
        self.assertNotIn("上一问的答复", trace.text)
        self.assertEqual(self.send.call_count, calls)
        self.assertEqual(reads.call_count, 2)
        self.assertEqual(store.latest().config, before)

    def test_trace_is_read_only_while_approval_is_pending(self):
        self.sessions(requires_approval=True)
        self.model(self.ARGS)
        with patch.object(self.data, "daily_by_channel") as reads:
            self.assertEqual(self.agent.ask(self.QUESTION).status, "awaiting_approval")
            calls = self.send.call_count
            trace = session_command(self.agent, self.gateway, "/trace")
            self.assertIn("请求 query_daily_sales", trace.text)
            self.assertNotIn("回执 query_daily_sales", trace.text)
            self.assertIn("本轮状态：[awaiting_approval]", trace.text)
            self.assertEqual(session_command(self.agent, self.gateway, "/deny").status, "cancelled")
            reads.assert_not_called()
        self.assertEqual(self.send.call_count, calls)

    def test_verified_fiscal_report_reconciles_channel_contributions_with_total(self):
        self.model(self.ARGS)
        with patch.object(self.data, "daily_by_channel", wraps=self.data.daily_by_channel) as reads:
            report = self.agent.ask(self.QUESTION)
        self.assertEqual(report.status, "partial", report.text)
        self.assertEqual(reads.call_count, 2)
        self.assertEqual({call.kwargs["region"] for call in reads.call_args_list}, {"华东"})
        self.assertIn("外卖对净销售额变化贡献 -12.00 个百分点；无法确认经营原因", report.text)
        self.assertIn(self.SOURCE, report.text)
        self.assertIn("data/facts/daily_sales/2026-12-07.csv", report.text)
        self.assertIn("data/facts/daily_sales/2026-12-20.csv", report.text)
        audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
        receipt = audit["evidence"]["e1"]
        facts = "\n".join(receipt["facts"])
        self.assertIn("净销量下降100 件（-10.00%）", facts)
        self.assertIn("净销售额差额 -1,200.00 元，贡献 -12.00 个百分点", facts)
        self.assertIn("净销售额差额 +200.00 元，贡献 +2.00 个百分点", facts)
        self.assertIn("无法确认经营原因", "\n".join(receipt["notes"]))
        evidence = receipt["sales"]
        self.assertEqual((evidence["grain"], evidence["region"], evidence["channel"]), ("fiscal_week", "华东", "all"))
        self.assertEqual(evidence["current"][1]["integer"], 900000)
        self.assertEqual(evidence["baseline"][1]["integer"], 1000000)
        self.assertEqual(evidence["by_channel"]["delivery"]["difference"][1]["integer"], -120000)
        self.assertEqual(evidence["by_channel"]["delivery"]["contribution_pp"]["净销售额"], "-12.00")

    def test_missing_baseline_carries_only_confirmed_scope_to_follow_up(self):
        store = self.sessions()
        self.agent.on_model_plan = Mock()
        original = "华东上个财务周的销售额为什么下滑，外卖贡献多少？"
        with patch.object(self.data, "daily_by_channel", wraps=self.data.daily_by_channel) as reads:
            self.model({**self.CURRENT_ONLY, "require_comparison": True})
            reply = self.agent.ask(original)
            self.assertEqual(reply.status, "needs_input", reply.text)
            self.assertIn("2026-W51", reply.text)
            self.assertIn("请确认基期", reply.text)
            self.agent.on_model_plan.assert_called_once()
            self.assertEqual(self.send.call_count, 4)
            clarification_audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
            self.assertEqual(clarification_audit["report"]["status"], "needs_input")
            self.assertIn("2026-W51", clarification_audit["evidence"]["e1"]["facts"][0])
            saved = store.get("fiscal-session").checkpoint["channel_values"]
            self.assertEqual(saved["reply"], reply)
            self.assertEqual(saved["ledger"].value.fiscal_pending, {
                "kind": "fiscal_week", "current": list(self.CURRENT.values()), "question": original,
                "date": self.TODAY.isoformat(), "source": self.SOURCE, "evidence_id": "e1",
            })
            reads.assert_not_called()
            self.gateway.today = lambda: date(2027, 1, 4)
            self.model({"kind": "fiscal_week", "comparison": "previous_period", "baseline": self.BASELINE},
                       {**self.SALES_ARGS, "metrics": ["销售额"]})
            reply = self.agent.ask("跟前一财务周比。")
            self.assertEqual(reply.status, "partial", reply.text)
            self.assertIn("华东全渠道", reply.text)
            self.assertNotIn("净销量", reply.text)
            self.assertCountEqual([call.args[:2] for call in reads.call_args_list], [
                (date(2026, 12, 14), date(2026, 12, 20)), (date(2026, 12, 7), date(2026, 12, 13)),
            ])
            audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
            self.assertEqual(audit["continued_from"], original)
            self.assertEqual(audit["continued_on"], self.TODAY.isoformat())
        saved = store.get("fiscal-session").checkpoint["channel_values"]
        receipt = saved["ledger"].value.evidence["e1"]
        self.assertIn("华东｜全部商品｜全渠道", "\n".join(receipt.facts))
        self.assertEqual(receipt.sales.by_channel["delivery"].contribution_pp, {"净销售额": "-12.00"})

    def test_fiscal_window_can_be_retried_after_model_displays_plan(self):
        prompt = "华东上个财务周为什么下滑，外卖贡献多少？"
        window = {**self.CURRENT_ONLY, "require_comparison": True}
        self.send.side_effect = [
            tool_message((WINDOW, window)),
            tool_message((PLAN, {"steps": [
                {"tools": [WINDOW], "action": "先确认财务周与基期。"},
                {"tools": [SALES], "action": "基期明确后再查销售与外卖贡献。"},
            ]})),
            tool_message((WINDOW, window)),
            finish("e1", narrative="本期为 2026-W51。请确认基期：前一财务周、去年同期，还是指定周编号？"),
            tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""})),
        ]
        self.agent.on_model_plan = Mock()

        bind = RequestTools._bind_rule_window

        def check_binding(tools, args):
            self.agent.on_model_plan.assert_called_once()
            return bind(tools, args)

        with (patch.object(RequestTools, "_bind_rule_window", autospec=True, side_effect=check_binding) as binder,
              patch.object(self.data, "daily_by_channel") as reads):
            reply = self.agent.ask(prompt)
        binder.assert_called_once()
        reads.assert_not_called()
        self.assertEqual(reply.status, "needs_input", reply.text)
        self.assertIn("请确认基期", reply.text)
        feedback = self.send.call_args_list[1].kwargs["messages"][-1]["content"][0]
        self.assertTrue(feedback["is_error"])
        self.assertIn("计划", feedback["content"])
        self.assertEqual(self.send.call_count, 5)
        audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
        self.assertIn("2026-W51", audit["evidence"]["e1"]["facts"][0])

    def test_fiscal_comparison_cannot_skip_the_plan(self):
        prompt = "华东上个财务周为什么下滑，外卖贡献多少？"
        window = {**self.CURRENT_ONLY, "require_comparison": True}
        self.send.side_effect = [tool_message((WINDOW, window)), tool_message(("unknown", {}))]
        with patch.object(RequestTools, "_bind_rule_window", autospec=True) as binder:
            reply = self.agent.ask(prompt)
        self.assertEqual(reply.status, "error", reply.text)
        binder.assert_not_called()
        feedback = self.send.call_args.kwargs["messages"][-1]["content"][0]
        self.assertTrue(feedback["is_error"])
        self.assertIn("先单独提交并展示计划", feedback["content"])

    def test_rejected_unstructured_fiscal_reply_only_gets_one_corrective_turn(self):
        reject = tool_message(("review_report", {"approved": False, "scope_matches": False, "answer_complete": False,
                                                 "issue": "尚未核实财务周范围。"}))
        first = "请确认比较基期：与前一财务周比吗？"
        second = "华东全渠道最近财务周销量下滑了三成。"
        self.send.side_effect = [text_message(first), reject, text_message(second), reject]
        with patch.object(self.data, "daily_by_channel") as reads:
            reply = self.agent.ask("华东上个财务周为什么下滑，外卖贡献多少？")
        self.assertEqual(reply.status, "needs_input", reply.text)
        self.assertNotIn(first, reply.text)
        self.assertNotIn(second, reply.text)
        self.assertEqual(self.send.call_count, 4)
        correction = self.send.call_args_list[2].kwargs["messages"]
        self.assertNotIn(first, json.dumps(correction, ensure_ascii=False))
        reads.assert_not_called()

    def test_sales_approval_binds_the_window_without_reading_sales_before_denial(self):
        self.sessions(requires_approval=True)
        self.model(self.ARGS)
        with (patch.object(RequestTools, "_bind_rule_window", autospec=True,
                           side_effect=RequestTools._bind_rule_window) as binder,
              patch.object(self.data, "daily_by_channel", wraps=self.data.daily_by_channel) as reads):
            reply = self.agent.ask(self.QUESTION)
            self.assertEqual(reply.status, "awaiting_approval", reply.text)
            self.assertIn(f'"{SALES}"', reply.text)
            self.assertNotIn(WINDOW, reply.text)
            for value in ("华东", "2026-W50", "2026-W51"):
                self.assertIn(value, reply.text)
            binder.assert_called_once()
            self.assertEqual(session_command(self.agent, self.gateway, "/deny").status, "cancelled")
            reads.assert_not_called()

    def test_inferred_previous_period_answers_without_literal_baseline_or_clarification(self):
        self.model({**self.ARGS, "comparison_inferred": True})
        with patch.object(self.data, "daily_by_channel", wraps=self.data.daily_by_channel) as reads:
            reply = self.agent.ask("华东上个财务周为什么下滑，外卖贡献多少？")
        self.assertEqual(reply.status, "partial", reply.text)
        self.assertIn("基期 2026-W50", reply.text)
        self.assertIn("外卖对净销售额变化贡献 -12.00 个百分点", reply.text)
        self.assertEqual(reads.call_count, 2)
        review = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
        receipt = review["evidence"]["e1"]
        self.assertIn("原问未明示基期，按前一个可比周期（环比）比较", "\n".join(receipt["facts"]))
        self.assertIn("净销售额差额 -1,200.00 元，贡献 -12.00 个百分点", "\n".join(receipt["facts"]))
        self.assertEqual(receipt["sales"]["comparison"], {"relation": "previous_period", "inferred": True})
        self.assertEqual(self.send.call_count, 5)

    def test_overlapping_baseline_invalidates_previous_window_without_reading_sales(self):
        tools = RequestTools("华东上个财务周和 2026-W50 比。", 2026, self.data, Mock(), today=self.TODAY)
        with patch.object(self.data, "daily_by_channel") as reads:
            specified = tools.invoke(WINDOW, {**self.ARGS, "comparison": "explicit"})
            self.assertEqual(specified["baseline"], list(self.BASELINE.values()))
            overlap = {**self.BASELINE, "end": self.CURRENT["start"]}
            invalid = tools.invoke(WINDOW, {**self.ARGS, "comparison": "explicit", "baseline": overlap})
            self.assertEqual(invalid["status"], "needs_input")
            self.assertNotIn("window_id", invalid)
            self.assertIn("比较基期必须完整早于本期", "".join(invalid["report"]["notes"]))
            with self.assertRaisesRegex(ValueError, "句柄"):
                tools.invoke(SALES, {"window_id": specified["window_id"], **self.SALES_ARGS})
            reads.assert_not_called()

    def test_single_period_has_no_baseline_and_yoy_preserves_the_model_window(self):
        tools = RequestTools("华东上个财务周营业额多少？", 2026, self.data, Mock(), today=self.TODAY)
        with patch.object(self.data, "daily_by_channel") as reads:
            period = tools.invoke(WINDOW, self.CURRENT_ONLY)
            self.assertEqual(period["status"], "ok")
            self.assertIsNone(period["baseline"])
            baseline = {"label": "2025 财务周 51", "start": "2025-12-15", "end": "2025-12-21"}
            yoy = tools.invoke(WINDOW, {**self.CURRENT_ONLY, "comparison": "previous_year", "baseline": baseline})
            self.assertEqual(yoy["status"], "ok")
            self.assertEqual(yoy["current"], list(self.CURRENT.values()))
            self.assertEqual(yoy["baseline"], list(baseline.values()))
            self.assertEqual(yoy["comparison"], {"relation": "previous_year", "inferred": False})
            reads.assert_not_called()

    def test_yoy_does_not_substitute_a_window_when_the_model_withholds_the_baseline(self):
        tools = RequestTools("2026-W53 的财务周同比如何？", 2027, self.data, Mock(), today=date(2027, 1, 4))
        current = {"label": "2026-W53", "start": "2026-12-28", "end": "2027-01-03"}
        with patch.object(self.data, "daily_by_channel") as reads:
            yoy = tools.invoke(WINDOW, {"kind": "fiscal_week", "current": current, "require_comparison": True})
        self.assertEqual(yoy["status"], "needs_input")
        self.assertNotIn("window_id", yoy)
        self.assertIn("2026-W53（2026-12-28 至 2027-01-03）", "".join(yoy["report"]["facts"]))
        self.assertIn("尚未提供可用的比较窗口", "".join(yoy["report"]["notes"]))
        reads.assert_not_called()

    def test_repeated_sales_reuse_evidence_and_metrics_do_not_change_window_identity(self):
        tools = RequestTools(self.QUESTION, 2026, self.data, Mock(), today=self.TODAY)
        with patch.object(self.data, "daily_by_channel", wraps=self.data.daily_by_channel) as reads:
            window = tools.invoke(WINDOW, self.ARGS)
            sale_args = {"window_id": window["window_id"], **self.SALES_ARGS, "metrics": ["净销售额"]}
            original = tools.invoke(SALES, sale_args)
            self.assertEqual(tools.invoke(WINDOW, self.ARGS)["window_id"], window["window_id"])
            self.assertEqual(tools.invoke(SALES, sale_args), original)
            self.assertEqual(reads.call_count, 2)
            changed = tools.invoke(SALES, {**sale_args, "metrics": ["净销量"]})
            self.assertNotEqual(changed["evidence_id"], original["evidence_id"])
            self.assertNotIn(original["evidence_id"], tools.state.evidence)
            self.assertIn("净销量", "".join(changed["report"]["facts"]))
            self.assertNotIn("净销售额", "".join(changed["report"]["facts"]))
            self.assertEqual(tools.invoke(WINDOW, self.ARGS)["window_id"], window["window_id"])

    def test_fiscal_labels_and_ranges_are_not_recomputed_from_request_date(self):
        tools = RequestTools(self.QUESTION, 2027, self.data, Mock(), today=date(2027, 1, 2))
        current = {**self.CURRENT, "label": "财务周 2026-51"}
        baseline = {**self.BASELINE, "label": "财务周 2026-50"}
        with patch.object(self.data, "daily_by_channel") as reads:
            result = tools.invoke(WINDOW, {**self.ARGS, "current": current, "baseline": baseline})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["current"], list(current.values()))
        self.assertEqual(result["baseline"], list(baseline.values()))
        self.assertEqual(result["sources"], [self.SOURCE])
        reads.assert_not_called()

    def test_real_partitions_do_not_make_the_incomplete_baseline_comparable(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        tools = RequestTools(self.QUESTION, 2026, data, Mock(), today=self.TODAY)
        scope = tools.invoke(WINDOW, self.ARGS)
        answer = tools.invoke(SALES, {"window_id": scope["window_id"], **self.SALES_ARGS})
        self.assertEqual(answer["status"], "insufficient_data")
        self.assertIsNone(answer["report"]["sales"])
        self.assertIn("data/facts/daily_sales/2026-12-07.csv", answer["report"]["notes"][0])

    def test_missing_regional_row_blocks_comparison(self):
        partition = self.data.root / "facts" / "daily_sales" / "2026-12-20.csv"
        lines = partition.read_text(encoding="utf-8").splitlines()
        partition.write_text("\n".join(lines[:1] + lines[2:]) + "\n", encoding="utf-8")
        tools = RequestTools(self.QUESTION, 2026, self.data, Mock(), today=self.TODAY)
        scope = tools.invoke(WINDOW, self.ARGS)
        answer = tools.invoke(SALES, {"window_id": scope["window_id"], **self.SALES_ARGS})
        self.assertEqual(answer["status"], "insufficient_data")
        self.assertIsNone(answer["report"]["sales"])
        self.assertIn("不能按零处理", answer["report"]["notes"][0])


class DailyDataTests(unittest.TestCase):
    def setUp(self):
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)
        self.agent = Agent(None, self.data)

    def test_month_and_day_keep_the_requested_grain(self):
        with patch.object(self.data, "daily_sales", wraps=self.data.daily_sales) as daily:
            month = self.agent.submit(Intent("actuals", product="美式", period="2026-06"))
            daily.assert_not_called()
            day = self.agent.submit(Intent("actuals", product="美式", day="2026-06-07"))
            daily.assert_called_once_with(date(2026, 6, 7), date(2026, 6, 7), ("CF01",))
        self.assertIn("净销量 249 件", month.text)
        self.assertIn("净销量 8 件", day.text)
        self.assertNotIn("净销量 249 件", day.text)
        missing = self.agent.submit(Intent("actuals", product="美式", day="2026-06-08"))
        self.assertEqual(missing.status, "insufficient_data")
        self.assertNotIn("净销量 0 件", missing.text)

    def test_june_delivery_has_nonzero_sales_and_keeps_full_channel_totals(self):
        day = date(2026, 6, 7)
        skus = tuple(self.data.products)
        channels, _ = self.data.daily_by_channel(day, day, skus)
        self.assertEqual((channels["delivery"].net_sales_qty, channels["delivery"].cents), (29, 54_100))
        all_sales, _ = self.data.daily_sales(day, day, skus)
        self.assertEqual((all_sales.net_sales_qty, all_sales.cents), (76, 138_620))
        tools = RequestTools("2026年 6月7日，外卖卖了多少？", 2026, self.data, Mock())
        result = tools.invoke(SALES, {"day": "2026-06-07", "channel": "delivery"})
        self.assertEqual(result["status"], "complete")
        self.assertIn("净销量 29 件；净销售额 541.00 元。", result["report"]["facts"])

    def test_daily_scope_uses_structured_arguments_not_mentions_in_the_question(self):
        day = "2026-06-07"
        all_skus = tuple(self.data.products)
        for question, scope, skus, net_sales_qty in (
            (f"{day} 查华南销量，华东不查。", {"region": "华南"}, all_skus, 32),
            (f"{day} 看全部商品的销量，美式只是举例。", {}, all_skus, 76),
            (f"只查 {day}，不查 2026-08-07 的美式销量。", {"product": "CF01"}, ("CF01",), 8),
        ):
            with self.subTest(question=question):
                tools = RequestTools(question, 2026, self.data, Mock())
                result = tools.invoke(SALES, {"day": day, "channel": "all", "metrics": ["净销量"], **scope})
                self.assertEqual(result["status"], "complete", result)
                report = result["report"]
                sales = report["sales"]
                self.assertEqual((sales["grain"], sales["period"], sales["region"], sales["channel"]),
                                 ("day", day, scope.get("region"), "all"))
                self.assertEqual(tuple(sales["skus"]), skus)
                self.assertEqual(sales["current"][0]["integer"], net_sales_qty)
                self.assertIn(f"data/facts/daily_sales/{day}.csv", report["source"])
                self.assertNotIn("2026-08-07", report["source"])

    def test_daily_reader_rejects_invalid_delivery_flag_or_mislabeled_sku(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            data = BusinessData(root)
            self.addCleanup(data.db.close)
            path = root / "facts" / "daily_sales" / "2026-06-07.csv"
            original = path.read_text(encoding="utf-8")
            row = "A01,晨光拿铁,华东,false"
            self.assertIn(row, original)
            for replacement, error in (("A01,其他商品,华东,false", "商品名与商品目录"),
                                       ("A01,晨光拿铁,华东,delivery", "delivery 必须为")):
                with self.subTest(replacement=replacement):
                    path.write_text(original.replace(row, replacement, 1), encoding="utf-8")
                    day = date(2026, 6, 7)
                    with self.assertRaisesRegex(ValueError, error):
                        data.daily_by_channel(day, day, ("A01",))

    def test_activity_product_all_channels_differs_from_delivery(self):
        all_channels = self.agent.submit(Intent("actuals", product="芋泥", event="秋奶", event_year="2026"))
        delivery = self.agent.submit_campaign(CampaignPlan("秋奶", 2026, ("芋泥",)))
        self.assertIn("芋泥奶茶（MT02）", all_channels.text)
        self.assertIn("全渠道", all_channels.text)
        self.assertIn("净销量 28 件；净销售额 784.00 元", all_channels.text)
        self.assertIn("净销量 13 件；净销售额 364.00 元", delivery.text)
        self.assertIn("data/facts/daily_sales/2026-08-07.csv", all_channels.text)
        self.assertIn("data/facts/daily_sales/2026-08-07.csv", delivery.text)


class ToolResultTests(unittest.TestCase):
    def setUp(self):
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)

    def test_bad_nested_metric_is_not_added_to_evidence(self):
        query = {"kind": "actuals", "product": "晨光", "period": "2026-06"}
        report = build_report(self.data, Intent.parse(query), {})
        metric = replace(report.sales.current[0], integer="16")
        broken = replace(report, sales=replace(report.sales, current=(metric,)))
        execute = Mock(side_effect=[broken, report])
        tools = RequestTools("6 月晨光卖了多少？", 2026, self.data, execute)
        with self.assertRaisesRegex(ToolResultError, r"report\.sales\.current\.0\.integer"):
            tools.invoke(MONTHLY, query)
        self.assertEqual(tools.state.evidence, {})
        self.assertEqual(tools.state.monthly_cache, {})
        self.assertEqual(tools.invoke(MONTHLY, query)["evidence_id"], "e1")

    def test_tool_receipt_schemas_reject_missing_fields_bad_dates_and_wrong_shapes(self):
        tools = RequestTools("秋奶外卖卖了多少？", 2026, self.data, Mock())
        for tool, params, output in (
            (PRODUCTS, {}, {"status": "ok", "skus": ["MT01"], "source": "data/facts/delivery_products.csv"}),
            (WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026}, {
                "status": "ok", "window_id": "window_" + "0" * 32, "kind": "campaign",
                "current": ["秋奶", "2026-08-40", "2026-08-09"], "baseline": None,
                "baseline_note": None, "sources": ["data/facts/campaign_windows.csv"], "comparison": None,
            }),
            (PLAN, {"steps": [{"tools": [WINDOW], "action": "查日期。"}]}, {
                "status": "plan_displayed", "requires_confirmation": False, "steps": ["查日期。"],
            }),
            (SALES, {"day": "2026-06-07", "channel": "all"}, {"status": "complete", "evidence_id": "e1", "report": {
                "status": "complete", "facts": [], "notes": [], "source": "", "sales": None,
            }}),
            (FINISH, {"evidence_ids": ["e1"], "narrative": NARRATIVE}, {"status": "report_reviewed"}),
        ):
            with self.subTest(tool=tool), patch.object(type(tools.tools[tool]), "invoke", return_value=output):
                with self.assertRaises(ToolResultError):
                    tools.invoke(tool, params)

    def test_invalid_tool_output_stops_graph_and_rolls_back_written_evidence(self):
        directory = self.enterContext(TemporaryDirectory())
        store = SessionStore(Path(directory) / "trace.sqlite3")
        self.addCleanup(store.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        send.return_value = tool_message((MONTHLY, {"kind": "actuals", "product": "晨光", "period": "2026-06"}))
        gateway = FixtureGateway("test-model", client)
        gateway.sessions, gateway.session_id = store, "bad-receipt"
        original = RequestTools.query_sales_data

        def query_sales_data(tools, **params):
            receipt = original(tools, **params)
            receipt.pop("evidence_id")
            return receipt

        with patch.object(RequestTools, MONTHLY, query_sales_data):
            reply = Agent(gateway, self.data).ask("6 月晨光卖了多少？")
        self.assertEqual(reply.status, "error", reply.text)
        self.assertIn("JSON Schema", reply.text)
        self.assertNotIn("净销量 16 件", reply.text)
        send.assert_called_once()
        state = store.latest().checkpoint["channel_values"]
        self.assertEqual(state["ledger"].value.evidence, {})
        self.assertEqual(state["ledger"].value.monthly_cache, {})
        self.assertEqual(state["reply"], reply)
        message = state["messages"][-1]
        self.assertEqual(message.tool_call_id, f"call_{MONTHLY}_0")
        self.assertEqual(message.status, "error")
        self.assertEqual(json.loads(message.content)["status"], "error")


class FixtureNeuralSearch:
    """A deterministic test double. SQLite indexing and filtering are not mocked."""
    @staticmethod
    def offsets(text):
        return [(i, i + 1) for i, char in enumerate(text) if not char.isspace()]

    @staticmethod
    def embed(texts, *, query=False):
        return [[1, 0] if "地址" in text else [0, 1] for text in texts]

    @staticmethod
    def rerank(query, passages):
        expected = {"地址写错改地址": "变更寄递地址", "蓝鲸校验": "蓝鲸寄件档案校验"}.get(query)
        return [0.9 if expected and expected in passage else 0.01 for passage in passages]


class SupportRAGTests(unittest.TestCase):
    TODAY = date(2026, 12, 28)

    def setUp(self):
        self.kb = SupportKnowledge(models=FixtureNeuralSearch())
        self.wiki = PolicyWiki()
        self.addCleanup(self.kb.db.close)
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)

    def test_real_help_recall_and_rerank_agree_on_result_metadata(self):
        result = self.kb.search("help", "地址写错改地址", self.TODAY)
        hit = result["matches"][0]
        self.assertEqual((hit["document_id"], hit["title_path"][-1]), ("help-address", "变更寄递地址"))
        common = {"chunk_id", "document_id", "document_version", "parent_id", "title_path", "source_uri", "effective_at",
                  "expires_at", "tenant_id", "acl", "language", "content_type", "checksum"}
        candidate = next(row for row in result["candidates"] if row["chunk_id"] == hit["chunk_id"])
        self.assertEqual({key: candidate[key] for key in common}, {key: hit[key] for key in common})
        self.assertTrue(any(row["vector_rank"] is not None for row in result["candidates"]))
        self.assertTrue(any(row["lexical_rank"] is not None for row in result["candidates"]))
        self.assertIn("不能改址", hit["text"])
        self.assertFalse(self.kb.search("help", "国际航空禁止寄递锂电池", self.TODAY)["matches"])

    def test_help_search_still_caps_attempts(self):
        tools = RequestTools("哪里有地址变更的操作指引？", 2026, self.data, Mock(), today=self.TODAY, support=self.kb)
        tools.invoke(ROUTE, {"intent": "support_info", "knowledge_scope": "help", "policy_dates": []})
        tools.invoke(BUSINESS_RULE, {"rule_id": "support_info"})
        tools.invoke(PLAN, {"steps": [{"tools": [SUPPORT_SEARCH], "action": "查地址变更帮助。"}]})
        args = {"collection": "help", "queries": ["地址写错改地址"]}
        for _ in range(2):
            self.assertEqual(tools.invoke(SUPPORT_SEARCH, args)["status"], "complete")
        with self.assertRaisesRegex(ValueError, "检索已达上限"):
            tools.invoke(SUPPORT_SEARCH, args)

    def test_config_changes_chunk_sizes_and_number_of_results(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        config = directory / "rag.json"
        config.write_text('{"help":{"chunk_size":75},"recall_k":2}', encoding="utf-8")
        models = FixtureNeuralSearch()
        kb = SupportKnowledge(config, models=models)
        self.addCleanup(kb.db.close)
        result = kb.search("help", "地址写错改地址", self.TODAY)
        self.kb.search("help", "地址写错改地址", self.TODAY)
        self.assertTrue(all(len(models.offsets(kb.passage(part.id))) <= 75 for part in kb.chunks.values()
                            if part.doc.collection == "help"))
        self.assertEqual(len(result["matches"]), 1)
        self.assertLessEqual(len(result["candidates"]), 2)
        self.assertGreater(len(kb.chunks), len(self.kb.chunks))

    def test_parent_and_chunk_ids_survive_an_unrelated_insert(self):
        doc = self.kb.documents[0]
        config, offsets = self.kb.config.help, FixtureNeuralSearch.offsets
        original = list(chunks(doc, config, offsets))
        inserted = doc.sections[0].model_copy(update={"heading": "补充说明", "body": "不改变原条款。"})
        updated = doc.model_copy(update={"sections": (inserted, *doc.sections)})
        self.assertEqual([(part.id, part.parent_id) for part in original],
                         [(part.id, part.parent_id) for part in list(chunks(updated, config, offsets))[1:]])

    def test_inline_plain_text_clauses_keep_their_bodies(self):
        _, sections = parse_sections("第一条：以核验回执为准。\n第二条：不公开联系方式", ".txt")
        self.assertEqual([(section.heading, section.body) for section in sections],
                         [("第一条", "以核验回执为准。"), ("第二条", "不公开联系方式")])

    def test_waybill_requires_the_id_from_current_question(self):
        tools = RequestTools("WB-1003 的运单状态？", 2026, self.data, Mock(), support=self.kb, customer="customer-alice")
        with self.assertRaisesRegex(ValueError, "明确提供"):
            tools.invoke(ROUTE, {"intent": "waybill", "waybill_number": "WB-1001"})
        tools.invoke(ROUTE, {"intent": "waybill", "waybill_number": "wb-1003"})
        with self.assertRaisesRegex(ValueError, "明确提供"):
            tools.invoke(WAYBILL, {"number": "WB-1001"})
        actual = tools.invoke(WAYBILL, {"number": "WB-1003"})
        self.assertIn("包装破损", "".join(actual["report"]["facts"]))
        self.assertIn("已保价", "".join(actual["report"]["facts"]))
        absent = RequestTools("WB-1002 到哪里了？", 2026, self.data, Mock(), support=self.kb, customer="customer-alice")
        absent.invoke(ROUTE, {"intent": "waybill", "waybill_number": "WB-1002"})
        self.assertEqual(absent.invoke(WAYBILL, {"number": "WB-1002"})["status"], "insufficient_data")

    @staticmethod
    def case_plan(*steps, policy_ids=None):
        plan = {"steps": [{"tools": [name], "action": action} for name, action in steps]}
        if policy_ids is not None:
            plan["policy_evidence_ids"] = list(policy_ids)
        return plan

    def damage_case_plan(self):
        return self.case_plan((WAYBILL, "先核对本票运单和凭证。"), (WIKI_INDEX, "查当日政策目录。"),
                              (WIKI_LOOKUP, "读取适用政策正文。"), (CASE_CHECK, "按条款逐项核查。"))

    @staticmethod
    def wiki_calls():
        return (tool_message((WIKI_INDEX, {})), tool_message((WIKI_LOOKUP, {"wiki_id": "parcel_damage"})))

    @staticmethod
    def read_case_wiki(tools):
        tools.invoke(WIKI_INDEX, {})
        return tools.invoke(WIKI_LOOKUP, {"wiki_id": "parcel_damage"})

    @staticmethod
    def damage_check(waybill="e1", policies=("e3",), assessments=None):
        if assessments is None:
            assessments = [
                {"check": "declared_value_checked", "decision": "met", "reason": "保价状态已核实。"},
                {"check": "value_verified", "decision": "met", "reason": "有价值凭证和货值金额。"},
                {"check": "damage_verified", "decision": "met", "reason": "有破损凭证。"},
                {"check": "opening_video", "decision": "not_applicable", "reason": "现行版本不强制提供开箱录像。"},
            ]
        quotes = {
            "declared_value_checked": "已保价和未保价运单应分别核验。",
            "value_verified": "提交外包装及破损照片和价值凭证",
            "damage_verified": "提交外包装及破损照片和价值凭证",
            "opening_video": "开箱录像有则提供，并非必填。",
        }
        return {"waybill_evidence": waybill, "policy_evidence_ids": list(policies), "assessments": assessments,
                "conditions": [{"check": row["check"], "policy_evidence_id": policies[0], "quote": quotes[row["check"]]}
                               for row in assessments]}

    def test_tool_registration_is_independent_of_injected_knowledge(self):
        with_kb = RequestTools("你好", 2026, self.data, Mock(), support=self.kb, policy_wiki=self.wiki)
        without_kb = RequestTools("你好", 2026, self.data, Mock())
        self.assertEqual(with_kb.definitions(), without_kb.definitions())
        self.assertTrue({ROUTE, BUSINESS_RULE, WAYBILL, MY_WAYBILLS, SUPPORT_SEARCH, WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK} <= with_kb.tools.keys())
        self.assertEqual(with_kb.available(with_kb.state), {ROUTE})

    def test_case_report_rejects_unstructured_draft_then_renders_model_report(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = FixtureGateway("test-model", client, today=lambda: self.TODAY, support=self.kb,
                                 policy_wiki=self.wiki, customer="customer-alice")
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})),
            tool_message((PLAN, self.damage_case_plan())),
            tool_message((WAYBILL, {"number": "WB-1003"})), *self.wiki_calls(),
            tool_message((CASE_CHECK, self.damage_check())),
            finish("e1", "e3", "e4", narrative="这笔已支付 500 元。"),
            finish("e1", "e3", "e4", narrative={
                "finding": "运单已登记破损和货值凭证。",
                "conclusion_boundary": "未提交工单、赔付或执行变更。",
            }),
        ]
        reply = Agent(gateway, self.data).ask("请核查 WB-1003 破损能不能获赔。")
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertIn("核查结果：运单已登记破损和货值凭证。", reply.text)
        self.assertIn("未提交工单、赔付或执行变更", reply.text)
        self.assertNotIn("已支付 500 元", reply.text)
        feedback = json.loads(send.call_args.kwargs["messages"][-1]["content"][0]["content"])
        self.assertIn("个案格式", feedback["reason"])

    def test_help_rag_uses_only_authorized_help_markdown(self):
        denied = self.kb.search("help", "蓝鲸校验", self.TODAY, customer="customer-bob")
        allowed = self.kb.search("help", "蓝鲸校验", self.TODAY, customer="customer-alice")
        self.assertFalse(any(hit["document_id"] == "private-help" for hit in denied["candidates"]))
        match = allowed["matches"][0]
        self.assertEqual((match["document_id"], match["acl"]), ("private-help", "customer-alice"))
        self.assertEqual(match["source_uri"], "data/knowledge/help/help.md#private-help")
        self.assertEqual(len(match["document_hash"]), 64)
        self.assertEqual(len(match["checksum"]), 64)
        self.assertEqual({chunk.doc.mime_type for chunk in self.kb.chunks.values()}, {"text/markdown"})
        self.assertIn("cursor-help", {doc.id for doc in self.kb.documents})
        self.assertEqual({doc.collection for doc in self.kb.documents}, {"help"})
        with self.assertRaisesRegex(ValueError, "仅检索帮助"):
            self.kb.search("policy", "破损理赔", self.TODAY)
        text = (SUPPORT_ROOT / "help.md").read_text(encoding="utf-8")
        self.assertNotIn("<!-- rag", text)
        self.assertNotIn("```", text)

    def test_waybill_exposes_recipient_confirmation_separately_from_signed_scan(self):
        tools = RequestTools("WB-1005 的签收状态？", 2026, self.data, Mock(), today=self.TODAY,
                             support=self.kb, customer="customer-alice")
        tools.invoke(ROUTE, {"intent": "waybill", "waybill_number": "WB-1005"})
        result = tools.invoke(WAYBILL, {"number": "WB-1005"})
        self.assertEqual(result["status"], "complete")
        facts = "".join(result["report"]["facts"])
        self.assertIn("物流显示已签收", facts)
        self.assertIn("收件人确认收货：未确认", facts)
        self.assertIn("扫描状态不确认实际领取或赔付", "".join(result["report"]["notes"]))

    def test_own_waybills_requires_visible_plan_and_no_single_lookup(self):
        client = Mock()
        gateway = FixtureGateway("test-model", client, support=self.kb, customer="customer-alice")
        send = client.with_options.return_value.messages.create
        send.side_effect = [tool_message((ROUTE, {"intent": "waybill"})), tool_message((MY_WAYBILLS, {})),
                            tool_message((BUSINESS_RULE, {"rule_id": "waybill"})),
                            tool_message((PLAN, {"steps": [{"tools": [MY_WAYBILLS], "action": "查询当前客户名下运单。"}]})),
                            tool_message((MY_WAYBILLS, {})), finish("e1", narrative="当前客户有三票运单。")]
        result = Agent(gateway, self.data).ask("我名下有哪些运单？")
        self.assertEqual(result.status, "complete", result.text)
        self.assertIn("WB-1001", result.text)
        self.assertIn("WB-1003", result.text)
        self.assertIn("WB-1005｜物流显示已签收；客户反馈未收到货，签收凭证待核验", result.text)
        self.assertNotIn("WB-1002", result.text)
        self.assertNotIn("WB-1004", result.text)
        self.assertNotIn(WAYBILL, {tool["name"] for tool in send.call_args_list[0].kwargs["tools"]})
        error = json.loads(send.call_args_list[2].kwargs["messages"][-1]["content"][0]["content"])
        self.assertEqual(error["status"], "not_executed")
        self.assertIn("get_business_rule 已开放，rule_id 为 waybill", error["reason"])
        self.assertEqual(send.call_count, 6)

    def test_support_and_monthly_sales_share_a_thread_but_not_evidence(self):
        db = Path(self.enterContext(TemporaryDirectory())) / "unified.sqlite3"
        store = SessionStore(db)
        self.addCleanup(store.close)
        client = Mock()
        gateway = FixtureGateway("test-model", client, support=self.kb, customer="customer-alice", today=lambda: self.TODAY)
        gateway.sessions, gateway.session_id = store, "unified"
        send = client.with_options.return_value.messages.create
        send.side_effect = [
            tool_message((ROUTE, {"intent": "waybill", "waybill_number": "WB-1003"})),
            tool_message((BUSINESS_RULE, {"rule_id": "waybill"})),
            tool_message((PLAN, {"steps": [{"tools": [WAYBILL], "action": "核对运单状态。"}]})),
            tool_message((WAYBILL, {"number": "WB-1003"})), finish("e1"),
            tool_message((ROUTE, {"intent": "sales"})),
            tool_message((BUSINESS_RULE, {"rule_id": "sales"})),
            tool_message((PLAN, {"steps": [{"tools": [MONTHLY], "action": "汇总晨光六月销售。"}]})),
            tool_message((MONTHLY, {"kind": "actuals", "product": "晨光", "period": "2026-06"})), finish("e1"),
        ]
        agent = Agent(gateway, self.data)
        self.assertIn("包装破损", agent.ask("WB-1003 到哪了？").text)
        sales = agent.ask("六月晨光卖了多少？")
        self.assertEqual(sales.status, "complete", sales.text)
        self.assertNotIn("WB-1003", sales.text)
        self.assertNotIn("合成", sales.text)
        ledger = store.get("unified").checkpoint["channel_values"]["ledger"].value
        self.assertEqual(set(ledger.evidence), {"e1"})
        self.assertIn("净销量 16 件", "\n".join(ledger.evidence["e1"].facts))
        self.assertEqual([{tool["name"] for tool in call.kwargs["tools"]} for call in send.call_args_list[5:9]],
                         [{ROUTE}, {BUSINESS_RULE}, {PLAN, GET_ASSET}, {PLAN, GET_ASSET, MONTHLY}])
        self.assertEqual(len(store.history(store.get("unified"))), 2)
        gateway.customer = "customer-bob"
        self.assertIn("不属于", session_command(agent, gateway, "/resume").text)
        self.assertIn("不属于", session_command(agent, gateway, "/trace").text)
        self.assertIn("不属于", agent.ask("我名下有哪些运单？").text)
        self.assertEqual(send.call_count, 10)

    def test_routed_daily_sales_delivers_only_model_conclusion_and_source(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = Gateway("test-model", client, today=lambda: self.TODAY, support=self.kb)
        steps = [{"tools": [SALES], "action": "查询当日美式全渠道净销量。"}]
        script = [
            tool_message((ROUTE, {"intent": "sales"})),
            tool_message((BUSINESS_RULE, {"rule_id": "sales"})),
            tool_message((PLAN, {"steps": steps})),
            tool_message((SALES, {"day": "2026-06-07", "product": "美式", "channel": "all", "metrics": ["净销量"]})),
        ]

        def respond(**request):
            if send.call_count <= len(script):
                return script[send.call_count - 1]
            if send.call_count == 5:
                receipt = latest_receipt(request["messages"])
                sales = receipt["report"]["sales"]
                narrative = f"{sales['period']}，经典美式全渠道净销量为 {sales['current'][0]['integer']} 件。"
                return finish(receipt["evidence_id"], narrative=narrative)
            self.assertEqual([tool["name"] for tool in request["tools"]], ["review_report"])
            return tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))

        send.side_effect = respond
        reply = Agent(gateway, self.data).ask("2026年6月7日，美式卖了多少？")
        observation = latest_receipt(send.call_args_list[4].kwargs["messages"])["report"]
        audit = json.loads(send.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(audit["evidence"], {"e1": observation})
        self.assertEqual(audit["evidence"]["e1"]["sales"]["skus"], ["CF01"])
        self.assertIn("净销量 8 件。", audit["evidence"]["e1"]["facts"])
        self.assertEqual(reply.status, "complete")
        self.assertTrue(reply.text.startswith("2026-06-07，经典美式全渠道净销量为 8 件。\n\n核验来源：\n" + observation["source"]))
        self.assertIn("data/facts/daily_sales/2026-06-07.csv", observation["source"])
        self.assertIn("data/semantics/metrics.csv#net_sales_qty@", reply.text)
        self.assertEqual(audit["report"], {"status": reply.status, "text": reply.text})
        self.assertEqual(send.call_count, 6)

    def test_sales_plan_and_audit_receive_the_same_rule_not_a_prompt_default(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "data"
        copy_iso_week_sales(root)
        data = BusinessData(root)
        self.addCleanup(data.db.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = Gateway("test-model", client, today=lambda: FiscalWeekTests.TODAY, support=self.kb)
        steps = [
            {"tools": [WINDOW], "action": "按销售规则核对比较窗口。"},
            {"tools": [SALES], "action": "汇总两个窗口的数据。"},
        ]
        script = iter([
            tool_message((ROUTE, {"intent": "sales"})),
            tool_message((BUSINESS_RULE, {"rule_id": "waybill"})),  # Valid rule ID, wrong intent.
            tool_message((BUSINESS_RULE, {"rule_id": "sales"})),
            tool_message((PLAN, {"steps": steps})),
            tool_message((WINDOW, {**FiscalWeekTests.ARGS, "comparison_inferred": True})),
            None, finish("e1"), tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""})),
        ])

        def respond(**request):
            response = next(script)
            if response is None:
                window = json.loads(request["messages"][-1]["content"][0]["content"])
                return tool_message((SALES, {"window_id": window["window_id"], "region": "华东", "channel": "all", "breakdown": True}))
            return response

        send.side_effect = respond
        reply = Agent(gateway, data).ask("华东上个财务周销售额为什么下滑？")
        self.assertEqual(reply.status, "partial", reply.text)
        wire = [call.kwargs for call in send.call_args_list]
        self.assertTrue(all("前一个可比周期" not in call["system"] for call in wire))
        catalog = json.loads(wire[0]["messages"][0]["content"])["business_rule_catalog"]
        self.assertEqual(set(next(row for row in catalog if row["id"] == "sales")), {"id", "scope"})
        self.assertEqual([{tool["name"] for tool in call["tools"]} for call in wire[:4]],
                         [{ROUTE}, {BUSINESS_RULE}, {BUSINESS_RULE}, {PLAN, GET_ASSET}])
        self.assertIn("意图一致", wire[2]["messages"][-1]["content"][0]["content"])
        observed = json.loads(wire[3]["messages"][-1]["content"][0]["content"])
        requirements = "".join(observed["rule"]["requirements"])
        for text in ("前一个可比周期", "财务周", "财务季", "本轮日期"):
            self.assertIn(text, requirements)
        self.assertEqual(observed["source"], FiscalWeekTests.SOURCE)
        audited = json.loads(wire[-1]["messages"][0]["content"])
        self.assertEqual(audited["business_rule"], observed)
        receipt = audited["evidence"]["e1"]
        self.assertIn("2026-W50", receipt["sales"]["comparison_period"])
        self.assertIn("原问未明示基期", "\n".join(receipt["facts"]))
        self.assertEqual(receipt["sales"]["comparison"], {"relation": "previous_period", "inferred": True})

    def test_unmatched_rule_draft_cannot_execute_or_register_a_rule(self):
        store = SessionStore(Path(self.enterContext(TemporaryDirectory())) / "draft.sqlite3")
        self.addCleanup(store.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = Gateway("test-model", client, support=self.kb, today=lambda: self.TODAY)
        gateway.session_id, gateway.sessions = "draft", store
        approved = tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))
        send.side_effect = [
            tool_message((ROUTE, {"intent": "unmatched_business"})),
            text_message("库存调拨草案：先核验调出和调入仓、库存可用量与授权。"), approved,
            tool_message((ROUTE, {"intent": "unmatched_business"})),
            tool_message((MONTHLY, {"kind": "actuals", "period": "2026-06"})),
            text_message("调拨仍需批准，不能按草案执行。"), approved,
        ]
        agent = Agent(gateway, self.data)
        result = agent.ask("为跨仓调拨设个规则。")
        self.assertEqual(result.status, "draft")
        self.assertIn("未登记、未执行", result.text)
        result = agent.ask("现在按刚才那条规则执行。")
        self.assertEqual(result.status, "draft", result.text)
        self.assertEqual(send.call_args_list[4].kwargs["tools"], [])
        error = send.call_args_list[5].kwargs["messages"][-1]["content"][0]
        self.assertEqual(json.loads(error["content"])["status"], "not_executed")
        ledger = store.latest().checkpoint["channel_values"]["ledger"].value
        self.assertIsNone(ledger.loaded_business_rule)
        self.assertEqual(ledger.evidence, {})

    def test_case_without_a_number_plans_and_lists_only_own_waybills_without_policy(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = FixtureGateway("test-model", client, today=lambda: self.TODAY, support=self.kb, policy_wiki=self.wiki, customer="customer-alice")
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case"})),
            tool_message((PLAN, self.case_plan((MY_WAYBILLS, "列出我名下的运单。"), (FINISH, "请选中一票后再核查材料。")))),
            tool_message((MY_WAYBILLS, {})), finish("e1", narrative="本人名下有 WB-1001、WB-1003、WB-1005。请回复要核查的一票运单号。"),
        ]
        reply = Agent(gateway, self.data).ask("包裹破损，我能拿到补偿吗？")
        self.assertEqual(reply.status, "needs_input", reply.text)
        self.assertIn("请回复要核查的一票", reply.text)
        self.assertNotIn("data/knowledge/policy/policy.md", reply.text)
        self.assertIn("WB-1001", reply.text)
        self.assertIn("WB-1003", reply.text)
        self.assertNotIn("WB-1002", reply.text)
        self.assertNotIn("我替你选择", reply.text)
        offered = [{tool["name"] for tool in call.kwargs["tools"]} for call in send.call_args_list]
        self.assertEqual(offered[:2], [{ROUTE}, {PLAN, GET_ASSET}])
        self.assertIn(MY_WAYBILLS, offered[2])
        self.assertIn(FINISH, offered[3])
        self.assertTrue(all({WAYBILL, WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK}.isdisjoint(names) for names in offered))

    def test_model_replans_case_without_selected_waybill_and_uses_policy_and_list(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = FixtureGateway("test-model", client, today=lambda: self.TODAY, support=self.kb, policy_wiki=self.wiki, customer="customer-alice")
        overbroad_plan = self.case_plan((MY_WAYBILLS, "列出本人运单，请用户选择。"), (WAYBILL, "选定后查本票。"),
                                       (WIKI_INDEX, "查政策目录。"), (CASE_CHECK, "取得证据后核查。"), (FINISH, "报告结果。"))
        revised = self.case_plan((WIKI_INDEX, "先定位通用破损政策。"), (WIKI_LOOKUP, "读取破损政策正文。"),
                                 (MY_WAYBILLS, "查出当前客户的运单列表。"), (FINISH, "用列表请用户确认是哪一票。"))
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": None})),
            tool_message((PLAN, overbroad_plan)), tool_message((PLAN, revised)), *self.wiki_calls(),
            tool_message((MY_WAYBILLS, {})),
            finish("e2", "e3", narrative="已查到通用破损条款。本人名下有 WB-1001、WB-1003、WB-1005。请回复要核查的一票运单号。"),
        ]
        agent = Agent(gateway, self.data)
        agent.on_model_plan = Mock()
        reply = agent.ask("我的包裹破损，需要赔偿")
        self.assertEqual(reply.status, "needs_input", reply.text)
        self.assertIn("请回复要核查的一票运单号", reply.text)
        self.assertIn("WB-1005", reply.text)
        self.assertNotIn("WB-1002", reply.text)
        self.assertNotIn("比较基期", reply.text)
        agent.on_model_plan.assert_called_once_with(tuple(step["action"] for step in revised["steps"]), False)
        planner = send.call_args_list[1].kwargs
        self.assertEqual(planner["system"], send.call_args_list[0].kwargs["system"])
        self.assertNotIn(MY_WAYBILLS, planner["system"])
        routed = json.loads(planner["messages"][-1]["content"][0]["content"])
        self.assertEqual({row["name"] for row in routed["plan_capabilities"]}, {FINISH, GET_ASSET, MY_WAYBILLS, WIKI_INDEX, WIKI_LOOKUP})
        self.assertTrue(all(row["purpose"] for row in routed["plan_capabilities"]))
        rejected = json.loads(send.call_args_list[2].kwargs["messages"][-1]["content"][0]["content"])
        self.assertEqual(rejected["status"], "not_executed")
        accepted = json.loads(send.call_args_list[3].kwargs["messages"][-1]["content"][0]["content"])
        self.assertEqual(accepted["steps"], revised["steps"])
        offered = [{tool["name"] for tool in call.kwargs["tools"]} for call in send.call_args_list]
        self.assertIn(WIKI_INDEX, offered[3])
        self.assertIn(WIKI_LOOKUP, offered[4])
        self.assertIn(MY_WAYBILLS, offered[5])
        self.assertTrue(all({WAYBILL, CASE_CHECK}.isdisjoint(names) for names in offered))
        self.assertIn("policy.md#damage-v2", reply.text)

    def test_case_plan_failure_does_not_ask_for_a_sales_baseline(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = FixtureGateway("test-model", client, today=lambda: self.TODAY, support=self.kb, policy_wiki=self.wiki, customer="customer-alice")
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case"})),
            text_message("请先给单号。"), text_message("请先给单号。"),
        ]
        reply = Agent(gateway, self.data).ask("我的包裹破损，需要赔偿")
        self.assertEqual(reply.status, "needs_input", reply.text)
        self.assertIn("本轮未能列出你名下的运单", reply.text)
        self.assertNotIn("比较基期", reply.text)

    def test_model_explicitly_selects_whether_to_continue_pending_case(self):
        pending = {"question": "这票能理赔吗？"}
        for reply in ("WB-1003", "WB-1003！？？", "『wb-1003』。！？", "（ WB-1003 ）……"):
            with self.subTest(reply=reply):
                tools = RequestTools(reply, self.TODAY.year, self.data, Mock(), today=self.TODAY, support=self.kb)
                tools.state.pending_case = pending.copy()
                result = tools.invoke(ROUTE, {"intent": "support_case", "waybill_number": "WB-1003", "continue_case": True})
                self.assertEqual((result["intent"], result["waybill_number"]), ("support_case", "WB-1003"))
                self.assertEqual(result["continued_from"], pending["question"])
        for reply, args in (("WB-1003！", {"intent": "waybill", "waybill_number": "WB-1003"}),
                            ("今天天气如何？", {"intent": "general"})):
            with self.subTest(reply=reply):
                tools = RequestTools(reply, self.TODAY.year, self.data, Mock(), today=self.TODAY, support=self.kb)
                tools.state.pending_case = pending.copy()
                result = tools.invoke(ROUTE, args)
                self.assertEqual((result["intent"], result["waybill_number"]), (args["intent"], args.get("waybill_number")))
                self.assertIsNone(result["continued_from"])

        tools = RequestTools("WB-1003、WB-1001。", self.TODAY.year, self.data, Mock(), today=self.TODAY, support=self.kb)
        tools.state.pending_case = pending.copy()
        with self.assertRaises(ValueError):
            tools.invoke(ROUTE, {"intent": "support_case", "waybill_number": "WB-1003", "continue_case": True})

    def test_punctuated_waybill_reply_resumes_the_reviewed_case_scope(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = Gateway("test-model", client, today=lambda: self.TODAY, support=self.kb, policy_wiki=self.wiki, customer="customer-alice")
        store = SessionStore(Path(self.enterContext(TemporaryDirectory())) / "case.sqlite3")
        self.addCleanup(store.close)
        gateway.sessions, gateway.session_id = store, "case-selection"
        approved = tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True,
                                                  "policy_coverage_complete": True, "issue": ""}))
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case"})),
            tool_message((PLAN, self.case_plan((MY_WAYBILLS, "列本人运单。"), (FINISH, "请用户选一票。")))),
            tool_message((MY_WAYBILLS, {})), finish("e1"), approved,
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": "WB-1003", "continue_case": True})),
            tool_message((PLAN, self.damage_case_plan())),
            tool_message((WAYBILL, {"number": "WB-1003"})), *self.wiki_calls(),
            tool_message((CASE_CHECK, self.damage_check())),
            finish("e1", "e3", "e4", narrative={"finding": "已核对破损和货值凭证。",
                                                "conclusion_boundary": "未提交工单、赔付或执行变更。"}), approved,
        ]
        agent = Agent(gateway, self.data)
        original = "包裹破损，我能申请赔偿吗？"
        next_day = date(2026, 12, 29)
        with patch.object(self.wiki, "lookup", wraps=self.wiki.lookup) as lookup:
            self.assertEqual(agent.ask(original).status, "needs_input")
            lookup.assert_not_called()
            gateway.today = lambda: next_day
            result = agent.ask("「WB-1003」。！？")
        self.assertEqual(result.status, "complete", result.text)
        self.assertEqual({call.args[1] for call in lookup.call_args_list}, {next_day})
        self.assertIn("未提交工单、赔付或执行变更", result.text)
        audit = json.loads(send.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(audit["continued_from"], original)
        self.assertEqual(audit["evidence"]["e3"]["wiki_policy"]["as_of"], next_day.isoformat())
        self.assertEqual(audit["evidence"]["e4"]["case_check"]["waybill_number"], "WB-1003")

    def case_tools(self, kb, *, waybill_root=None):
        tools = RequestTools("核查 WB-1003", 2026, self.data, Mock(), today=self.TODAY,
                             support=kb, policy_wiki=self.wiki, customer="customer-alice", waybill_root=waybill_root)
        tools.invoke(ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})
        return tools

    def test_case_can_read_policy_first_but_case_check_requires_both_evidence_types(self):
        tools = self.case_tools(self.kb)
        self.assertEqual(tools.available(tools.state), {PLAN, GET_ASSET})
        with self.assertRaises(ValueError):
            tools.invoke(WIKI_INDEX, {})
        policy_first = self.case_plan((WIKI_INDEX, "先查政策目录。"), (WIKI_LOOKUP, "阅读政策正文。"),
                                      (WAYBILL, "再核对本人运单。"), (CASE_CHECK, "最后按依据核对。"))
        with self.assertRaises(ValueError):
            tools.invoke(PLAN, {**policy_first, "policy_evidence_ids": ["e1"]})
        tools.invoke(PLAN, policy_first)
        self.assertIn(WIKI_INDEX, tools.available(tools.state))
        self.assertNotIn(CASE_CHECK, tools.available(tools.state))
        policy = self.read_case_wiki(tools)
        self.assertEqual(policy["report"]["wiki_policy"]["wiki_id"], "parcel_damage")
        self.assertNotIn(CASE_CHECK, tools.available(tools.state))
        check = self.damage_check("e3", (policy["evidence_id"],))
        with self.assertRaises(ValueError):
            tools.invoke(CASE_CHECK, check)
        waybill = tools.invoke(WAYBILL, {"number": "WB-1003"})
        self.assertEqual(waybill["evidence_id"], check["waybill_evidence"])
        self.assertIn(CASE_CHECK, tools.available(tools.state))
        with self.assertRaises(ValueError):
            tools.invoke(CASE_CHECK, {**check, "policy_evidence_ids": ["e1"]})  # Directory, not a policy page.
        self.assertEqual(tools.invoke(CASE_CHECK, check)["report"]["case_check"]["outcome"], "ready")

    def test_case_can_report_verified_facts_without_an_undeclared_policy_lookup(self):
        tools = self.case_tools(self.kb)
        tools.invoke(PLAN, self.case_plan((WAYBILL, "只核对运单事实。")))
        waybill = tools.invoke(WAYBILL, {"number": "WB-1003"})
        self.assertTrue({WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK}.isdisjoint(tools.available(tools.state)))
        with self.assertRaises(ValueError):
            tools.invoke(WIKI_INDEX, {})
        narrative = "运单记录包装破损；本次只核实运单事实，未核查赔付条件。"
        draft = tools.invoke(FINISH, {"evidence_ids": [waybill["evidence_id"]], "narrative": narrative})
        self.assertEqual(draft.reply.status, "partial", draft.reply.text)
        self.assertEqual(draft.reply.text.split("\n\n")[0], narrative)
        self.assertIn("本回执只核实运单事实", waybill["report"]["notes"][-1])

    def test_unowned_and_missing_waybills_do_not_disclose_facts_or_enable_case_check(self):
        reports = []
        for number in ("WB-1003", "WB-9999"):
            with self.subTest(number=number):
                tools = RequestTools(f"核查 {number}", 2026, self.data, Mock(), today=self.TODAY,
                                     support=self.kb, policy_wiki=self.wiki, customer="customer-bob")
                tools.invoke(ROUTE, {"intent": "support_case", "waybill_number": number})
                tools.invoke(PLAN, self.damage_case_plan())
                receipt = tools.invoke(WAYBILL, {"number": number})
                self.assertEqual(receipt["status"], "insufficient_data")
                self.assertIsNone(receipt["report"].get("case_facts"))
                self.assertIn(WIKI_INDEX, tools.available(tools.state))
                policy = self.read_case_wiki(tools)
                self.assertEqual(policy["report"]["wiki_policy"]["wiki_id"], "parcel_damage")
                self.assertNotIn(CASE_CHECK, tools.available(tools.state))
                with self.assertRaises(ValueError):
                    tools.invoke(CASE_CHECK, self.damage_check(receipt["evidence_id"], (policy["evidence_id"],)))
                reports.append({key: value for key, value in receipt["report"].items() if key != "waybill_number"})
        self.assertEqual(reports[0], reports[1])

    def test_multiple_waybill_references_prevent_an_automatic_single_lookup(self):
        tools = RequestTools("WB-1001 与 WB-1003 哪票能补偿？", 2026, self.data, Mock(), today=self.TODAY,
                             support=self.kb, policy_wiki=self.wiki, customer="customer-alice")
        route = tools.invoke(ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})
        self.assertIsNone(route["waybill_number"])
        tools.invoke(PLAN, self.case_plan((MY_WAYBILLS, "列本人运单。"), (FINISH, "由用户确认要查哪票。")))
        self.assertNotIn(WAYBILL, tools.available(tools.state))
        with self.assertRaises(ValueError):
            tools.invoke(WAYBILL, {"number": "WB-1003"})

    def test_explicit_policy_date_cannot_fall_back_to_today(self):
        tools = RequestTools("2026-05-19 的破损理赔要求开箱录像吗？", 2026, self.data, Mock(), today=self.TODAY,
                             support=self.kb, policy_wiki=self.wiki)
        with self.assertRaisesRegex(ValueError, "knowledge_targets"):
            tools.invoke(ROUTE, {"intent": "support_info", "policy_dates": ["2026-05-19"]})
        with self.assertRaisesRegex(ValueError, "适用日期"):
            tools.invoke(ROUTE, {"intent": "support_info", "knowledge_scope": "policy", "policy_dates": ["2026-05-32"]})
        tools.invoke(ROUTE, {"intent": "support_info", "knowledge_scope": "policy", "policy_dates": ["2026-05-19"]})
        tools.invoke(BUSINESS_RULE, {"rule_id": "support_info"})
        tools.invoke(PLAN, {"steps": [{"tools": [WIKI_INDEX], "action": "查指定日期的条款。"}]})
        with self.assertRaisesRegex(ValueError, "适用日期"):
            tools.invoke(WIKI_INDEX, {"target_date": "2026-12-28"})
        policy = self.read_case_wiki(tools)["report"]["wiki_policy"]
        self.assertEqual((policy["as_of"], policy["version"]), ("2026-05-19", "v1"))

    def test_case_uses_policy_effective_today_for_an_older_incident(self):
        root = copy_waybill_fixture(Path(self.enterContext(TemporaryDirectory())) / "facts")
        with edit_waybill_fixture(root) as rows:
            next(row for row in rows if row["id"] == "WB-1003")["incident_on"] = "2026-05-19"
        tools = self.case_tools(self.kb, waybill_root=root)
        tools.invoke(PLAN, self.damage_case_plan())
        waybill = tools.invoke(WAYBILL, {"number": "WB-1003"})
        self.assertEqual(waybill["report"]["case_facts"]["incident_on"], "2026-05-19")
        self.assertFalse(waybill["report"]["case_facts"]["proofs_present"]["opening_video"])
        with self.assertRaisesRegex(ValueError, "当天有效"):
            tools.invoke(WIKI_INDEX, {"target_date": "2026-05-19"})
        policy = self.read_case_wiki(tools)
        self.assertEqual((policy["report"]["wiki_policy"]["as_of"], policy["report"]["wiki_policy"]["version"]),
                         (str(self.TODAY), "v2"))
        result = tools.invoke(CASE_CHECK, self.damage_check(waybill["evidence_id"], (policy["evidence_id"],)))
        self.assertEqual(result["report"]["case_check"]["outcome"], "ready")

    def test_case_resumed_after_policy_change_reuses_facts_but_refreshes_policy(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        store = SessionStore(directory / "case.sqlite3")
        self.addCleanup(store.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        day = date(2026, 6, 30)
        gateway = FixtureGateway("test-model", client, support=self.kb, policy_wiki=self.wiki, customer="customer-alice", today=lambda: day)
        gateway.sessions, gateway.session_id = store, "policy-change"
        agent = Agent(gateway, self.data)
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})),
            tool_message((PLAN, self.damage_case_plan())),
            tool_message((WAYBILL, {"number": "WB-1003"})), *self.wiki_calls(),
            tool_message((WIKI_LOOKUP, {"wiki_id": "pickup_packaging_damage"})), KeyboardInterrupt(),
        ]
        with self.assertRaises(KeyboardInterrupt):
            agent.ask("核查 WB-1003 的破损理赔")
        self.assertIn("damage-v1", json.dumps(send.call_args.kwargs["messages"], ensure_ascii=False))

        day = date(2026, 7, 1)
        send.reset_mock()
        send.side_effect = [
            *self.wiki_calls(),
            tool_message((WIKI_LOOKUP, {"wiki_id": "pickup_packaging_damage"})),
            tool_message((CASE_CHECK, self.damage_check(policies=("e6",)))),
            finish("e1", "e6", "e8", narrative={"finding": "按当日政策核对了破损凭证。"}),
        ]
        reply = session_command(agent, gateway, "/resume")
        self.assertEqual(reply.status, "complete", reply.text)
        first_request = send.call_args_list[0].kwargs
        previous_text = json.dumps(first_request["messages"], ensure_ascii=False)
        self.assertNotIn("要求外包装照片与原始开箱录像", previous_text)
        self.assertIn("该个案依据已被替换", previous_text)
        offered = {tool["name"] for tool in first_request["tools"]}
        self.assertIn(WIKI_INDEX, offered)
        self.assertNotIn(CASE_CHECK, offered)
        self.assertIn("政策适用日期：2026-07-01", reply.text)
        self.assertIn("data/knowledge/policy/policy.md#damage-v2", reply.text)
        self.assertNotIn("damage-v1", reply.text)

    def test_case_plan_pinned_to_policy_receipts_requires_replanning_the_next_day(self):
        tools = self.case_tools(self.kb)
        tools.invoke(PLAN, self.damage_case_plan())
        waybill = tools.invoke(WAYBILL, {"number": "WB-1003"})
        old_policy = self.read_case_wiki(tools)
        remaining = ((WIKI_INDEX, "刷新当日政策目录。"), (WIKI_LOOKUP, "查当日政策正文。"),
                     (CASE_CHECK, "结合已核实的运单事实逐项核查。"))
        tools.invoke(PLAN, self.case_plan(*remaining, policy_ids=(old_policy["evidence_id"],)))

        next_day = RequestTools("核查 WB-1003", 2026, self.data, Mock(), today=date(2026, 12, 29),
                                support=self.kb, policy_wiki=self.wiki, customer="customer-alice")
        next_day.state = tools.state
        self.assertIn(PLAN, next_day.available(next_day.state))
        self.assertTrue({WAYBILL, WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK}.isdisjoint(next_day.available(next_day.state)))
        with self.assertRaises(ValueError):
            next_day.invoke(WIKI_INDEX, {})
        next_day.invoke(PLAN, self.case_plan(*remaining))
        policy = self.read_case_wiki(next_day)
        with self.assertRaises(ValueError):
            next_day.invoke(CASE_CHECK, self.damage_check(waybill["evidence_id"], (old_policy["evidence_id"],)))
        result = next_day.invoke(CASE_CHECK, self.damage_check(waybill["evidence_id"], (policy["evidence_id"],)))
        self.assertEqual(result["report"]["case_check"]["outcome"], "ready")

    def test_case_check_and_final_report_require_every_wiki_page_cited_in_plan(self):
        tools = self.case_tools(self.kb)
        tools.invoke(PLAN, self.damage_case_plan())
        tools.invoke(WAYBILL, {"number": "WB-1003"})
        self.read_case_wiki(tools)
        tools.invoke(WIKI_LOOKUP, {"wiki_id": "pickup_packaging_damage", "from_evidence": "e3"})
        steps = ((CASE_CHECK, "根据已取得的事实和依据区分普通破损与自提专项。"),)
        with self.assertRaises(ValueError):
            tools.invoke(PLAN, self.case_plan(*steps, policy_ids=("e2",)))
        tools.invoke(PLAN, self.case_plan(*steps, policy_ids=("e3", "e4")))
        self.assertTrue({WAYBILL, WIKI_INDEX, WIKI_LOOKUP}.isdisjoint(tools.available(tools.state)))
        check = self.damage_check(policies=("e3", "e4"))
        with self.assertRaises(ValueError):
            tools.invoke(CASE_CHECK, {**check, "policy_evidence_ids": ["e3"]})
        self.assertEqual(tools.invoke(CASE_CHECK, check)["report"]["case_check"]["outcome"], "ready")
        with self.assertRaisesRegex(ValueError, "同时引用"):
            tools.invoke(FINISH, {"evidence_ids": ["e1", "e4", "e5"], "narrative": "总结"})
        report = tools.invoke(FINISH, {"evidence_ids": ["e1", "e3", "e4", "e5"],
                                       "narrative": {"finding": "已核实运单凭证。"}})
        self.assertEqual(report.evidence["e5"].case_check["policy_evidence_ids"], ["e3", "e4"])
        tools.invoke(PLAN, self.case_plan(*steps, policy_ids=("e3", "e4")))
        with self.assertRaises(ValueError):
            tools.invoke(FINISH, {"evidence_ids": ["e1", "e3", "e4", "e5"], "narrative": "总结"})
        self.assertEqual(tools.invoke(CASE_CHECK, check)["report"]["case_check"]["waybill_evidence"], "e1")

    def test_case_refreshes_changed_waybill_value_instead_of_mixing_snapshots(self):
        root = copy_waybill_fixture(Path(self.enterContext(TemporaryDirectory())) / "facts")
        tools = self.case_tools(self.kb, waybill_root=root)
        tools.invoke(PLAN, self.damage_case_plan())
        tools.invoke(WAYBILL, {"number": "WB-1003"})
        self.read_case_wiki(tools)
        with edit_waybill_fixture(root) as rows:
            next(item for item in rows if item["id"] == "WB-1003")["value_cents"] = "21900"
        with self.assertRaisesRegex(ValueError, "货值记录已更新"):
            tools.invoke(CASE_CHECK, self.damage_check())
        waybill = tools.invoke(WAYBILL, {"number": "WB-1003"})
        self.assertEqual(waybill["report"]["case_facts"]["value_cents"], 21900)
        check_args = self.damage_check(waybill["evidence_id"])
        result = tools.invoke(CASE_CHECK, check_args)
        self.assertEqual(result["report"]["case_check"]["waybill_evidence"], waybill["evidence_id"])
        self.assertNotIn("128.00 元", "".join(result["report"]["facts"]))
        next(entry for entry in check_args["assessments"] if entry["check"] == "value_verified").update(
            decision="blocked", reason="价值凭证失效")
        blocked = tools.invoke(CASE_CHECK, check_args)
        check = blocked["report"]["case_check"]
        self.assertEqual(check["outcome"], "blocked")
        self.assertIn({"check": "value_verified", "decision": "blocked", "reason": "价值凭证失效"}, check["assessments"])
        self.assertEqual(blocked["report"]["facts"], ())

    def test_changed_waybill_during_review_does_not_publish_old_value(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        root = copy_waybill_fixture(directory / "facts")
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = Gateway("test-model", client, today=lambda: self.TODAY, support=self.kb, policy_wiki=self.wiki,
                          customer="customer-alice", waybill_root=root)
        store = SessionStore(directory / "changed-value.sqlite3")
        self.addCleanup(store.close)
        gateway.sessions, gateway.session_id = store, "changed-value"
        script = iter([
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})),
            tool_message((PLAN, self.damage_case_plan())),
            tool_message((WAYBILL, {"number": "WB-1003"})), *self.wiki_calls(),
            tool_message((CASE_CHECK, self.damage_check())),
            finish("e1", "e3", "e4", narrative={"finding": "已核对运单记录货值。"}),
            tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True,
                                            "policy_coverage_complete": True, "issue": ""})),
            finish("e1", "e3", "e4", narrative={"finding": "已核对运单记录货值。"}),
            text_message("未完成查证。"), text_message("未完成查证。"),
        ])

        def respond(**request):
            if [tool["name"] for tool in request["tools"]] == ["review_report"]:
                audit = json.loads(request["messages"][0]["content"])
                self.assertEqual(audit["evidence"]["e1"]["case_facts"]["value_cents"], 12_800)
                with edit_waybill_fixture(root) as rows:
                    next(item for item in rows if item["id"] == "WB-1003")["value_cents"] = "21900"
            return next(script)

        send.side_effect = respond
        result = Agent(gateway, self.data).ask("核查 WB-1003 的赔偿条件。")
        self.assertNotEqual(result.status, "complete")
        self.assertNotIn("128.00 元", result.text)
        ledger = store.latest().checkpoint["channel_values"]["ledger"].value
        self.assertIn("货值记录已更新", ledger.invalid_evidence["e1"])

    def test_invalidated_parent_text_never_appears_in_fallback_or_budget_stop(self):
        for stop in (False, True):
            with self.subTest(budget_stop=stop):
                root = Path(self.enterContext(TemporaryDirectory())) / "support"
                copytree(SUPPORT_ROOT, root)
                kb = SupportKnowledge(root=root, models=FixtureNeuralSearch())
                self.addCleanup(kb.db.close)
                client = Mock()
                send = client.with_options.return_value.messages.create
                gateway = Gateway("test-model", client, today=lambda: self.TODAY, support=kb, customer="customer-alice")
                script = iter([
                    tool_message((ROUTE, {"intent": "support_info", "knowledge_scope": "help", "policy_dates": []})),
                    tool_message((BUSINESS_RULE, {"rule_id": "support_info"})),
                    tool_message((PLAN, {"steps": [{"tools": [SUPPORT_SEARCH], "action": "查帮助资料。"}]})),
                    tool_message((SUPPORT_SEARCH, {"collection": "help", "queries": ["蓝鲸校验"]})),
                    finish("e1"), text_message("没有完成查证。"), text_message("没有完成查证。"),
                ])

                def respond(**request):
                    if send.call_count == 5:
                        document = root / "help.md"
                        document.write_text(document.read_text().replace("蓝鲸寄件档案校验", "已更新的资料"))
                        if stop:
                            raise ModelBudgetExceeded("时间预算已耗尽。")
                    return next(script)

                send.side_effect = respond
                result = Agent(gateway, self.data).ask("我的寄件档案怎么校验？")
                self.assertEqual(result.status, "budget_exhausted" if stop else "needs_input", result.text)
                self.assertIn("已失效", result.text)
                self.assertNotIn("蓝鲸寄件档案校验", result.text)

    def test_policy_date_gaps_do_not_erase_answerable_dates_or_become_zero(self):
        covered, missing = "2026-05-19", "2025-12-28"
        for dates in ((covered, missing), (missing, covered)):
            with self.subTest(order=dates):
                tools = RequestTools("比较 2026-05-19 和 2025-12-28 的破损规则", 2026, self.data, Mock(),
                                     today=self.TODAY, support=self.kb, policy_wiki=self.wiki)
                tools.invoke(ROUTE, {"intent": "support_info", "knowledge_scope": "policy", "policy_dates": list(dates)})
                tools.invoke(BUSINESS_RULE, {"rule_id": "support_info"})
                tools.invoke(PLAN, {"steps": [{"tools": [WIKI_INDEX], "action": "逐日查找条款。"}]})
                evidence = []
                for day in dates:
                    index = tools.invoke(WIKI_INDEX, {"target_date": day})
                    if day == covered:
                        result = tools.invoke(WIKI_LOOKUP, {"wiki_id": "parcel_damage", "target_date": day})
                        evidence.append(result["evidence_id"])
                    else:
                        self.assertEqual(index["report"]["wiki_index"]["entries"], [])
                        evidence.append(index["evidence_id"])
                narrative = f"五月旧版要求开箱录像。{missing} 未查到适用条款，不能比较。"
                draft = tools.invoke(FINISH, {"evidence_ids": evidence, "narrative": narrative})
                self.assertEqual(draft.reply.status, "partial")
                self.assertEqual(draft.reply.text.split("\n\n")[0], narrative)

    def test_help_receipt_cannot_cover_a_required_policy_date(self):
        dates = ["2026-05-19", "2026-12-28"]
        tools = RequestTools("比较 2026-05-19 和 2026-12-28 的录像条款与改址指引。", 2026, self.data, Mock(),
                             today=self.TODAY, support=self.kb, policy_wiki=self.wiki)
        supported_targets = [{"kind": kind, "as_of": day} for kind in ("policy", "help") for day in dates]
        with self.assertRaises(ValueError):
            tools.invoke(ROUTE, {"intent": "support_info", "knowledge_scope": "both", "policy_dates": dates})
        tools.invoke(ROUTE, {"intent": "support_info", "knowledge_targets": supported_targets})
        tools.invoke(BUSINESS_RULE, {"rule_id": "support_info"})
        tools.invoke(PLAN, {"steps": [{"tools": [WIKI_INDEX], "action": "分别查两个政策日期。"},
                                     {"tools": [SUPPORT_SEARCH], "action": "查地址变更指引。"}]})
        with self.assertRaisesRegex(ValueError, "逐一查询"):
            tools.invoke(WIKI_INDEX, {})
        tools.invoke(WIKI_INDEX, {"target_date": dates[0]})
        first = tools.invoke(WIKI_LOOKUP, {"wiki_id": "parcel_damage", "target_date": dates[0]})
        evidence = [first["evidence_id"]]
        for day in dates:
            guide = tools.invoke(SUPPORT_SEARCH, {"collection": "help", "queries": ["地址写错改地址"], "as_of": day})
            self.assertEqual(guide["status"], "complete")
            self.assertEqual(guide["report"]["retrieval"]["as_of"], day)
            evidence.append(guide["evidence_id"])
        with self.assertRaisesRegex(ValueError, "所有资料类型与日期"):
            tools.invoke(FINISH, {"evidence_ids": evidence, "narrative": "先查到一份规则和改址指引。"})
        tools.invoke(WIKI_INDEX, {"target_date": dates[1]})
        second = tools.invoke(WIKI_LOOKUP, {"wiki_id": "parcel_damage", "target_date": dates[1]})
        draft = tools.invoke(FINISH, {"evidence_ids": [*evidence, second["evidence_id"]],
                                      "narrative": "旧版要求开箱录像，新版非必填。另查到改址指引。"})
        self.assertEqual(draft.reply.status, "complete")

    def test_reranker_scores_the_tail_of_a_full_length_chunk(self):
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "问": 1, "条": 2, "末尾例外": 3}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        ranker = object.__new__(NeuralSearch)
        ranker.models = {"reranker": (tokenizer, None)}
        query, passage = "问 " * 240, "条 " * 439 + "末尾例外"
        self.assertGreater(len(tokenizer.encode(query, passage).ids), MODEL_TOKEN_LIMIT)
        windows = list(ranker._rerank_windows(query, [passage]))
        self.assertGreater(len(windows), 1)
        self.assertTrue(all(len(tokenizer.encode(*pair).ids) <= MODEL_TOKEN_LIMIT for _, pair in windows))
        self.assertTrue(any("末尾例外" in pair[1] for _, pair in windows))

    def test_public_history_uses_the_model_resolved_date(self):
        tools = RequestTools("2026年5月19日的破损规定是什么？", 2026, self.data, Mock(), today=self.TODAY, support=self.kb, policy_wiki=self.wiki)
        with self.assertRaisesRegex(ValueError, "适用日期"):
            tools.invoke(ROUTE, {"intent": "support_info", "knowledge_scope": "policy"})
        tools.invoke(ROUTE, {"intent": "support_info", "knowledge_scope": "policy", "policy_dates": ["2026-05-19"]})
        tools.invoke(BUSINESS_RULE, {"rule_id": "support_info"})
        tools.invoke(PLAN, {"steps": [{"tools": [WIKI_INDEX], "action": "查当期破损规则。"}]})
        result = self.read_case_wiki(tools)
        self.assertEqual(result["report"]["wiki_policy"]["as_of"], "2026-05-19")
        self.assertEqual(result["report"]["wiki_policy"]["version"], "v1")

    def test_general_answer_does_not_depend_on_business_words(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        send.side_effect = [tool_message((ROUTE, {"intent": "general"})), text_message("这是一个关于物流的比喻。"),
                            tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))]
        gateway = Gateway("test-model", client, support=self.kb)
        reply = Agent(gateway, self.data).ask("能给我一个包含‘物流’这个词的比喻吗？")
        self.assertEqual(reply.status, "complete")
        self.assertEqual(send.call_args_list[1].kwargs["tools"], [])

    def test_direct_answer_cannot_use_general_route_to_bypass_evidence_review(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        rejection = tool_message(("review_report", {"approved": False, "scope_matches": False,
                                                     "answer_complete": False, "issue": "缺本单和政策证据"}))
        send.side_effect = [tool_message((ROUTE, {"intent": "general"})), text_message("该票可赔 128 元。"), rejection,
                            tool_message((ROUTE, {"intent": "general"})), text_message("该票可赔 129 元。"), rejection]
        result = Agent(Gateway("test-model", client, support=self.kb), self.data).ask("WB-1003 能赔多少钱？")
        self.assertEqual(result.status, "needs_input")
        for amount in ("128 元", "129 元"):
            self.assertNotIn(amount, result.text)
        self.assertEqual(send.call_count, 6)
        self.assertEqual({tool["name"] for tool in send.call_args_list[3].kwargs["tools"]}, {ROUTE})
        self.assertNotIn("128 元", json.dumps(send.call_args_list[3].kwargs["messages"], ensure_ascii=False))
        audited = json.loads(send.call_args_list[2].kwargs["messages"][0]["content"])
        self.assertEqual((audited["question"], audited["evidence"]), ("WB-1003 能赔多少钱？", {}))

    def test_resume_and_report_revalidate_current_policy_authorization(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        root = copytree(DEFAULT_POLICY_ROOT, directory / "policy")
        wiki_root = root / "wiki"
        publication = root / "publication.csv"
        published = publication.read_text(encoding="utf-8")
        row = next(line for line in published.splitlines() if ",damage-v2," in line)
        policy_path = wiki_root / "pages" / "parcel_damage.v2.md"
        private_marker = "私有条款标识"
        draft = policy_path.read_text(encoding="utf-8").replace(
            "title: 普通包裹运输破损理赔", f"title: 普通包裹运输破损理赔（{private_marker}）")
        pickup_path = wiki_root / "pages" / "pickup_packaging_damage.v1.md"
        pickup_path.write_text(pickup_path.read_text(encoding="utf-8").replace(" [[parcel_damage]]", ""), encoding="utf-8")

        def release_for(customer):
            publication.write_text(published.replace(row, row.removesuffix("public") + customer), encoding="utf-8")
            policy_path.write_text(draft.replace("acl: public", f"acl: {customer}"), encoding="utf-8")
            (wiki_root / "release.json").write_bytes(compile_release(wiki_root, root).manifest)
            return PolicyWiki(wiki_root, source_root=root)

        old = release_for("customer-alice")
        client = Mock()
        send = client.with_options.return_value.messages.create
        store = SessionStore(directory / "support.sqlite3")
        self.addCleanup(store.close)
        gateway = FixtureGateway("test-model", client, support=self.kb, policy_wiki=old,
                                 today=lambda: self.TODAY, customer="customer-alice")
        gateway.sessions, gateway.session_id = store, "revocation"
        verify = self.damage_check()
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})),
            tool_message((PLAN, self.damage_case_plan())),
            tool_message((WAYBILL, {"number": "WB-1003"})), *self.wiki_calls(),
            tool_message((CASE_CHECK, verify)),
            finish("e1", "e3", "e4", narrative={"finding": "已核实本票的破损凭证。"}),
        ]
        agent = Agent(gateway, self.data)
        question = "核查 WB-1003 的破损理赔"
        reply = agent.ask(question)
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertIn("policy.md#damage-v2", reply.text)
        evidence = store.latest().checkpoint["channel_values"]["ledger"].value.evidence
        self.assertIn(private_marker, evidence["e3"].wiki_policy["title"])
        current = release_for("customer-bob")
        with self.assertRaisesRegex(ValueError, "发布快照"):
            old.lookup("parcel_damage", self.TODAY, customer="customer-alice", tenant_id="logistics")
        gateway.policy_wiki = current
        captured = StringIO()
        with redirect_stdout(captured):
            for name in ("/resume", "/trace"):
                result = session_command(agent, gateway, name)
                self.assertEqual(result.status, "needs_input")
                self.assertIn("重新核验权限", result.text)
                self.assertNotIn(private_marker, result.text)
        self.assertEqual(captured.getvalue(), "")
        self.assertIn("重新核验权限", agent.ask(question).text)
        self.assertEqual(send.call_count, 7)
        tools = RequestTools(question, 2026, self.data, Mock(), today=self.TODAY, support=self.kb,
                             policy_wiki=current, customer="customer-alice")
        tools.state = store.latest().checkpoint["channel_values"]["ledger"].value
        with self.assertRaisesRegex(ValueError, "无权访问"):
            tools.invoke(CASE_CHECK, verify)
        with self.assertRaisesRegex(ValueError, "无权访问"):
            tools.invoke(FINISH, {"evidence_ids": ["e1", "e3", "e4"], "narrative": "确认"})

    def test_model_assessment_rejected_by_review_is_not_published_as_fallback(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        gateway = Gateway("test-model", client, today=lambda: self.TODAY, support=self.kb, policy_wiki=self.wiki, customer="customer-bob")
        wrong = [{"check": name, "decision": "met", "reason": "声称已提交破损凭证"}
                 for name in ("damage_verified", "value_verified")]
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": "WB-1002"})),
            tool_message((PLAN, self.damage_case_plan())),
            tool_message((WAYBILL, {"number": "WB-1002"})), *self.wiki_calls(),
            tool_message((CASE_CHECK, self.damage_check(assessments=wrong))),
            finish("e1", "e3", "e4", narrative={"finding": "声称已提交破损凭证"}),
            tool_message(("review_report", {"approved": False, "scope_matches": True, "answer_complete": False, "issue": "未取得破损凭证"})),
            text_message("肯定赔偿。"), text_message("肯定赔偿。"),
        ]
        result = Agent(gateway, self.data).ask("核查 WB-1002 的破损理赔")
        self.assertEqual(result.status, "needs_input", result.text)
        self.assertIn("暂不出具结论", result.text)
        self.assertIn("建议由人工继续核查", result.text)
        self.assertNotIn("肯定赔偿", result.text)
        self.assertNotIn("声称已提交破损凭证", result.text)
        audit = json.loads(send.call_args_list[7].kwargs["messages"][0]["content"])
        self.assertEqual(audit["evidence"]["e1"]["case_facts"]["stage"], "delivered")
        self.assertEqual(audit["evidence"]["e4"]["case_check"]["assessments"], wrong)

    def test_unverified_customer_answer_is_not_delivered(self):
        client = Mock()
        send = client.with_options.return_value.messages.create
        send.return_value = text_message("保证赔偿 500 元。")
        gateway = Gateway("test-model", client, support=self.kb)
        reply = Agent(gateway, self.data).ask("包裹破损能赔多少？")
        self.assertEqual(reply.status, "needs_input")
        self.assertNotIn("500 元", reply.text)


class SalesSourceTests(unittest.TestCase):
    def with_catalog(self, change):
        root = Path(self.enterContext(TemporaryDirectory())) / "data"
        copytree(DEFAULT_DATA, root)
        catalog = root / "semantics" / "sales_sources.csv"
        catalog.write_text(change(catalog.read_text(encoding="utf-8")), encoding="utf-8")
        data = BusinessData(root)
        self.addCleanup(data.db.close)
        return data

    def test_catalog_selects_registered_reader_and_records_the_selected_id(self):
        data = self.with_catalog(lambda text: text.replace("sales,monthly_sql", "retail_month,monthly_sql"))
        agent = Agent(None, data)
        tools = RequestTools("E1 店 2026 年 6 月的晨光净销售额", 2026, data,
                             lambda intent: agent.query_for_resume(intent, None))
        with (patch.object(data, "sales", wraps=data.sales) as monthly,
              patch.object(data, "daily_by_channel") as daily):
            result = tools.invoke(MONTHLY, {"kind": "actuals", "product": "晨光", "period": "2026-06",
                                            "store": "E1", "metrics": ["净销售额"]})
        monthly.assert_called_once_with("A01", "2026-06", None, store="E1")
        daily.assert_not_called()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["report"]["source_selection"]["id"], "retail_month")
        self.assertEqual(result["report"]["source_selection"]["required"]["measures"], ["cents"])
        self.assertIn("retail_month", command(Agent(None, data), "/knowledge").text)
        self.assertIn("source:retail_month", [asset["asset_id"] for asset in data.asset_catalog()])

    def test_disabled_daily_source_blocks_online_and_offline_reads(self):
        data = self.with_catalog(lambda text: "\n".join(text.splitlines()[:2]) + "\n")
        tools = RequestTools("2026-06-07 美式净销量", 2026, data, Mock())
        with (patch.object(data, "daily_by_channel") as daily, patch.object(data, "sales") as monthly):
            result = tools.invoke(SALES, {"day": "2026-06-07", "product": "美式", "channel": "all", "metrics": ["净销量"]})
            self.assertEqual(result["status"], "unsupported")
            self.assertIn("没有数据源同时支持", result["report"]["notes"][0])
            offline = Agent(None, data).submit_campaign(CampaignPlan("秋奶", 2026))
            self.assertEqual(offline.status, "unsupported")
        daily.assert_not_called()
        monthly.assert_not_called()

    def test_catalog_rejects_incompatible_combinations_without_falling_back(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        metrics = tuple(data.metrics.values())
        for period, filters, groups in (("month", ("channel",), ()), ("fiscal_week", ("store",), ("channel",))):
            with self.subTest(period=period), self.assertRaisesRegex(SourceCapabilityError, "没有数据源同时支持"):
                data.select_sales_source(period, metrics, filters=filters, groups=groups, compare=True)
        tools = RequestTools("E1 店 2026-W51 对比前一财务周外卖贡献", 2026, data, Mock(), today=date(2026, 12, 26))
        window = tools.invoke(WINDOW, FiscalWeekTests.ARGS)
        with patch.object(data, "daily_by_channel") as reads:
            result = tools.invoke(SALES, {"window_id": window["window_id"], "store": "E1", "channel": "all", "breakdown": True})
        reads.assert_not_called()
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("store", result["report"]["notes"][0])

    def test_fiscal_quarter_uses_daily_source_and_requires_full_coverage(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        tools = RequestTools("华东 FY2026-Q1 销售同比", 2026, data, Mock(), today=date(2026, 10, 1))
        window = tools.invoke(WINDOW, {
            "kind": "fiscal_quarter", "comparison": "previous_year",
            "current": {"label": "2026-Q1", "start": "2026-07-01", "end": "2026-09-30"},
            "baseline": {"label": "2025-Q1", "start": "2025-07-01", "end": "2025-09-30"},
        })
        self.assertEqual(window["status"], "ok")
        self.assertEqual(window["current"], ["2026-Q1", "2026-07-01", "2026-09-30"])
        self.assertEqual(window["baseline"], ["2025-Q1", "2025-07-01", "2025-09-30"])
        with patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as reads:
            result = tools.invoke(SALES, {"window_id": window["window_id"], "region": "华东", "channel": "all", "breakdown": True})
        reads.assert_called_once_with(date(2026, 7, 1), date(2026, 9, 30), tuple(data.products), region="华东")
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["report"]["source_selection"]["id"], "daily_sales")
        self.assertIsNone(result["report"]["sales"])
        self.assertIn("data/facts/daily_sales/2026-07-01.csv", result["report"]["notes"][0])

    def test_ambiguous_source_fails_and_catalog_cannot_invent_store_support(self):
        data = self.with_catalog(lambda text: text + text.splitlines()[2].replace("daily_sales,", "daily_copy,", 1) + "\n")
        tools = RequestTools("2026-06-07 美式净销量", 2026, data, Mock())
        with patch.object(data, "daily_by_channel") as reads:
            result = tools.invoke(SALES, {"day": "2026-06-07", "product": "美式", "channel": "all"})
        reads.assert_not_called()
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("多个兼容来源", result["report"]["notes"][0])
        with self.assertRaisesRegex(ValueError, "超出已登记执行器"):
            self.with_catalog(lambda text: text.replace("sku|region|channel,", "sku|region|channel|store,"))

    def test_catalog_selects_the_only_source_supporting_the_channel_filter(self):
        data = self.with_catalog(lambda text: text.replace("sku|region|channel,", "sku|region,")
                                 + text.splitlines()[2].replace("daily_sales,", "channel_sales,", 1) + "\n")
        tools = RequestTools("2026-06-07 美式外卖净销量", 2026, data, Mock())
        with patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as reads:
            result = tools.invoke(SALES, {"day": "2026-06-07", "product": "美式", "channel": "delivery"})
        reads.assert_called_once_with(date(2026, 6, 7), date(2026, 6, 7), ("CF01",), region=None)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["report"]["source_selection"]["id"], "channel_sales")

    def test_pending_daily_approval_cannot_authorize_a_different_source(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        replacement = self.with_catalog(lambda text: text.replace("daily_sales,daily_csv", "regional_daily,daily_csv"))
        directory = Path(self.enterContext(TemporaryDirectory()))
        store = SessionStore(directory / "sessions.sqlite3")
        self.addCleanup(store.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        send.return_value = tool_message((SALES, {"day": "2026-06-07", "product": "美式", "channel": "all"}))
        gateway = FixtureGateway("test-model", client)
        gateway.sessions, gateway.session_id, gateway.requires_approval = store, "source-test", True
        pending = Agent(gateway, data).ask("2026-06-07 美式卖了多少？")
        self.assertEqual(pending.status, "awaiting_approval")
        self.assertIn('"id": "daily_sales"', pending.text)
        with patch.object(replacement, "daily_by_channel") as reads:
            reply = session_command(Agent(gateway, replacement), gateway, "/approve")
        reads.assert_not_called()
        send.assert_called_once()
        self.assertIn("原审批不再有效", reply.text)

    def test_missing_partition_keeps_selected_source_without_switching(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        tools = RequestTools("2026-06-08 美式净销量", 2026, data, Mock())
        with patch.object(data, "sales") as monthly:
            result = tools.invoke(SALES, {"day": "2026-06-08", "product": "美式", "channel": "all"})
        monthly.assert_not_called()
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["report"]["source_selection"]["id"], "daily_sales")
        self.assertNotIn("净销量 0 件", str(result["report"]))


class MonthlyDataTests(unittest.TestCase):
    def test_new_month_loads_and_keeps_zero_unlisted_and_missing_distinct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "semantics").mkdir()
            for name in ("sales_sources.csv", "metrics.csv", "analysis_frameworks.csv"):
                copyfile(DEFAULT_DATA / "semantics" / name, root / "semantics" / name)
            (root / "facts").mkdir()
            (root / "facts" / "stores.csv").write_text("store_id,region\nE1,华东\nS1,华北\n", encoding="utf-8-sig")
            (root / "facts" / "regions.csv").write_text("region\n华东\n华北\n", encoding="utf-8")
            (root / "semantics" / "definitions.csv").write_text("term,definition\n新品,商品目录中的上市商品。\n", encoding="utf-8")
            (root / "facts" / "products.csv").write_text(
                "sku,name,aliases,launch_month\nA01,晨光拿铁,晨光,2025-06\nB01,薄荷冷萃,,2026-06\n"
                "TEST01,夏日美式,夏日|夏美,2026-07\n", encoding="utf-8-sig")
            (root / "facts" / "sales").mkdir()
            month_file = root / "facts" / "sales" / "2026-07.csv"
            month_file.write_text("sku,store_id,listed,net_sales_qty,cents\nA01,E1,1,0,0\nB01,E1,0,0,0\nTEST01,S1,1,9,18000\n", encoding="utf-8")
            data = BusinessData(root)
            self.addCleanup(data.db.close)
            zero = data.sales("A01", "2026-07", "华东")
            self.assertEqual((zero.status, zero.net_sales_qty), ("ok", 0))
            self.assertEqual(data.sales("B01", "2026-07", "华东").status, "not_listed")
            self.assertEqual(data.sales("A01", "2026-07", None).missing, ("S1",))
            model = stub_model()
            model.interpret.return_value = Intent("actuals", product="A01", period="2026-07", region="华东")
            reply = Agent(model, data).ask("A01 2026-07 华东卖了多少？")
            self.assertIn("data/facts/sales/2026-07.csv", reply.text)
            self.assertEqual(data.sales("TEST01", "2026-06", "华东").status, "not_launched")
            model.interpret.return_value = Intent("actuals", product="夏美", period="2026-07", region="华北")
            reply = Agent(model, data).ask("夏美 2026-07 华北卖了多少？")
            self.assertIn("夏日美式（TEST01）｜华北", reply.text)
            self.assertIn("净销量 9 件；净销售额 180.00 元", reply.text)
            model.interpret.return_value = Intent("definition", term="新品")
            reply = Agent(model, data).ask("新品是什么意思？")
            self.assertIn("新品：商品目录中的上市商品。", reply.text)
            self.assertIn("data/semantics/definitions.csv", reply.text)
            month_file.write_text("sku,store_id,listed,net_sales_qty,cents\nA01,E1,1,0,0\nA01,E1,1,1,1000\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"2026-07\.csv:3: .*重复"):
                BusinessData(root)


class CatalogAndOfflineTests(unittest.TestCase):
    def setUp(self):
        self.data = BusinessData()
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
            self.assertIn(f"data/facts/sales/{period}.csv", scan.text)

    def test_offline_metric_lookup_uses_catalog_and_rejects_extra_conditions(self):
        report = command(self.agent, "/sales A01 2026-06 地区=华东 指标=销售额 对比=环比")
        self.assertIn("净销售额 120.00 元", report.text)
        self.assertIn("比较基准：2026-05", report.text)
        self.assertNotIn("净销量", report.text)
        self.assertIn("data/semantics/metrics.csv", command(self.agent, "/define 销售额").text)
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
        self.assertEqual(total.net_sales_qty, sum(self.data.sales(sku, "2026-06", None).net_sales_qty for sku in baking))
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
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)
        self.agent = Agent(self.model, self.data)

    def test_actuals_then_comparison(self):
        self.model.interpret.side_effect = [
            Intent("actuals", product="晨光", period="2026-06"),
            Intent("actuals", inherit=("product", "period"), comparison="yoy"),
        ]
        with patch.object(self.data, "sales", wraps=self.data.sales) as sales:
            current = self.agent.ask("6月的晨光销售如何？")
            sales.assert_called_once_with("A01", "2026-06", None, store=None)
        self.assertEqual(current.status, "complete")
        self.assertIn("净销量 16 件；净销售额 160.00 元", current.text)
        self.assertNotIn("需要和", current.text)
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
        follow_up = self.agent.ask("换成 2026-05")
        self.assertEqual(follow_up.status, "complete")
        self.assertIn("比较基准：不比较", follow_up.text)

    def test_explicit_relative_comparison_is_recomputed_for_a_new_month(self):
        self.model.interpret.side_effect = [
            Intent("actuals", product="A01", period="2026-06", region="华东", comparison="mom"),
            Intent("actuals", inherit=("product", "region", "comparison"), period="2026-05"),
        ]
        self.assertIn("基期 2026-05", self.agent.ask("A01 华东六月环比").text)
        self.assertIn("基期 2026-04", self.agent.ask("月份改五月，其他照旧").text)

    def test_why_reports_measured_change_without_claiming_causation(self):
        self.data.sales = Mock(wraps=self.data.sales)
        self.model.interpret.return_value = Intent("why", product="A01", period="2026-06", comparison="mom",
                                                   analysis_breakdown="region")
        question = "A01 2026-06 环比为什么变化？请按地区拆解。"
        report = self.agent.ask(question)
        self.assertEqual(report.status, "complete")
        self.assertIn("下降2 件", report.text)
        self.assertIn("无法确认变化原因", report.text)
        self.assertEqual(self.data.sales.call_count, 2)
        self.model.interpret.assert_called_once_with(question, None)
        self.assertEqual(self.agent.retry().status, "needs_input")

    def test_monthly_why_does_not_imply_a_comparison_or_regional_breakdown(self):
        for comparison in (None, "mom"):
            with self.subTest(comparison=comparison):
                with patch.object(self.data, "select_sales_source", wraps=self.data.select_sales_source) as select:
                    report = build_report(self.data, Intent("why", product="A01", period="2026-06",
                                                           comparison=comparison), {})
                self.assertEqual(report.status, "complete", report.render())
                self.assertIn("净销量 16 件", report.render())
                self.assertNotIn("净销量差额", report.render())
                self.assertEqual(select.call_args.kwargs["groups"], ())
                self.assertEqual(report.sales.comparison_period, "2026-05" if comparison else None)

    def test_retry_interpretation_has_not_queried(self):
        self.data.sales = Mock(wraps=self.data.sales)
        self.model.interpret.side_effect = [ModelError("余额不足"), Intent("actuals", product="A01", period="2026-06")]
        self.assertEqual(self.agent.ask("A01 2026-06").status, "error")
        self.data.sales.assert_not_called()
        self.assertEqual(self.agent.retry().status, "complete")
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
                Intent.parse({"kind": "actuals", **fields})

    def test_monthly_query_accepts_a_normalized_registered_product(self):
        self.model.interpret.return_value = Intent.parse({"kind": "actuals", "product": "晨光拿铁", "period": "2026-06"})
        report = self.agent.ask("今年六月晨光卖了多少？")
        self.assertEqual(report.status, "complete", report.text)
        self.assertIn("晨光拿铁（A01）", report.text)
        self.assertIn("净销量 16 件", report.text)


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.send = self.client.with_options.return_value.messages.create
        self.delays = []
        self.gateway = FixtureGateway("test-model", self.client, clock=lambda: 0, sleep=self.delays.append, jitter=lambda: 0)

    def run_gateway(self, question, execute=None):
        data = BusinessData()
        self.addCleanup(data.db.close)
        return self.gateway.run(question, None, execute or Mock(), data=data, trace_tools=Mock())

    @staticmethod
    def message(params=None, stop="tool_use"):
        turn = tool_message(("query_sales_data", {"kind": "actuals"} if params is None else params))
        turn.stop_reason = stop
        return turn

    @staticmethod
    def rate_limit(code=None, delay=None):
        body = {"error": {"code": code}}
        response = SimpleNamespace(status_code=429, headers={"retry-after": delay}, request=None)
        return anthropic.RateLimitError("fixture", response=response, body=body)

    def test_redundant_inheritance_uses_current_query_without_inventing_a_baseline(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        proposal = self.message({"kind": "actuals", "product": "晨光", "period": "2026-06",
                                 "comparison": "needs_baseline", "inherit": ["product", "period", "period"]})
        question = "6 月的晨光销售和之前月份比怎么样?"
        for previous in (None, Intent("actuals", product="CF01", period="2025-06", comparison="yoy")):
            with self.subTest(previous=previous):
                self.send.side_effect = [proposal, finish("e1")]
                agent.previous = previous
                report = agent.ask(question)
                self.assertEqual(report.status, "needs_input", report.text)
                receipt = latest_receipt(self.send.call_args.kwargs["messages"])["report"]
                facts = "\n".join(receipt["facts"])
                self.assertIn("晨光拿铁（A01）｜全部演示区域｜2026-06", facts)
                self.assertIn("净销量 16 件；净销售额 160.00 元", facts)
                self.assertIn("比较基准：待确认", facts)
                self.assertNotIn("基期 ", facts)
        self.send.side_effect = [self.message({"kind": "actuals", "inherit": ["product", "period"],
                                              "comparison": "yoy"}), finish("e1")]
        report = agent.ask("和去年同期比")
        self.assertEqual(report.status, "complete", report.text)
        facts = "\n".join(latest_receipt(self.send.call_args.kwargs["messages"])["report"]["facts"])
        self.assertIn("比较基准：2025-06", facts)
        self.assertIn("+60.00%", facts)

    def test_repeated_unknown_inheritance_exhausts_budget_without_reading_sales(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        data.sales = Mock(wraps=data.sales)
        agent = Agent(self.gateway, data)
        self.send.return_value = self.message({"kind": "actuals", "product": "A01", "period": "2026-06", "inherit": ["area"]})
        reply = agent.ask("A01 六月还是之前的范围")
        self.assertEqual(reply.status, "budget_exhausted", reply.text)
        data.sales.assert_not_called()

    def test_soft_429_retries_once_with_same_model(self):
        self.send.side_effect = [self.rate_limit(delay="2"), text_message("你好！")]
        self.run_gateway("你好")
        self.assertEqual(self.delays, [2])
        self.assertEqual(self.send.call_count, 2)
        self.assertTrue(all(c.kwargs["model"] == "test-model" for c in self.send.call_args_list))
        self.assertTrue(all(c.kwargs["max_retries"] == 0 for c in self.client.with_options.call_args_list))

    def test_hard_quota_unknown_429_and_long_delay_do_not_replay(self):
        for code, delay in [("insufficient_quota", "1"), (None, None), (None, "120")]:
            with self.subTest(code=code, delay=delay):
                self.send.reset_mock()
                self.send.side_effect = self.rate_limit(code, delay)
                reply = self.run_gateway("新品卖得怎么样？")
                self.assertEqual(reply.status, "budget_exhausted" if delay == "120" else "error", reply.text)
                self.send.assert_called_once()
                self.assertEqual(self.delays, [])

    def test_date_context_refreshes_on_each_question_in_the_same_gateway(self):
        self.gateway.today = Mock(side_effect=[date(2026, 12, 31), date(2027, 1, 1)])
        self.send.return_value = text_message("六月。")
        self.run_gateway("六月")
        self.run_gateway("六月")
        prompts = [request.kwargs["system"] for request in self.send.call_args_list]
        self.assertIn("本轮日期：2026-12-31。", prompts[0])
        self.assertIn("本轮日期：2027-01-01。", prompts[1])

    def test_connection_drop_is_retried_only_up_to_budget(self):
        self.send.side_effect = anthropic.APIConnectionError(request=None)
        reply = self.run_gateway("新品卖得怎么样？")
        self.assertEqual(reply.status, "error", reply.text)
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(self.delays, [1, 2])

    def test_review_rejects_broader_store_scope_and_model_can_requery(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = Gateway("test-model", self.client, catalog=data.intent_catalog())
        agent = Agent(gateway, data)
        proposal = {"kind": "actuals", "product": "晨光拿铁", "period": "2026-06",
                    "comparison": "none", "metrics": ["净销量"]}
        reject = tool_message(("review_report", {"approved": False, "scope_matches": False, "answer_complete": False,
            "scope_conflicts": [{"evidence_id": "e1", "requested_scope": "E1 门店", "queried_scope": "全部门店"}],
            "issue": "回执未保留原问的单店范围。"}))
        approve = tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))
        self.send.side_effect = [self.message(proposal), finish("e1", narrative="净销量是 16 件。"), reject,
                                 self.message({**proposal, "store": "E1"}), finish("e2", narrative="E1 门店净销量 10 件。"), approve]
        with patch.object(data, "sales", wraps=data.sales) as sales:
            result = agent.ask("2026 年六月 e1 店的晨光拿铁销量如何？")
        self.assertEqual([call.kwargs["store"] for call in sales.call_args_list], [None, "E1"])
        first_audit = json.loads(self.send.call_args_list[2].kwargs["messages"][0]["content"])
        self.assertIsNone(first_audit["evidence"]["e1"]["sales"]["store"])
        self.assertEqual(result.status, "complete", result.text)
        self.assertIn("E1 门店净销量 10 件", result.text)
        self.assertNotIn("16 件", result.text)
        audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(set(audit["evidence"]), {"e2"})
        verified = audit["evidence"]["e2"]["sales"]
        self.assertEqual((verified["store"], verified["current"][0]["integer"]), ("E1", 10))

    def test_legacy_direct_answer_is_reviewed_without_business_tools(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = Gateway("test-model", self.client)
        text = "你好！我可以帮你查询净销量。"
        self.send.side_effect = [text_message(text), tool_message(("review_report", {
            "approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))]
        with patch.object(data, "sales") as sales:
            self.assertEqual(Agent(gateway, data).ask("你好，你能做什么？"), Reply("complete", text))
            sales.assert_not_called()
        self.assertEqual(self.send.call_count, 2)
        request = self.send.call_args.kwargs
        self.assertEqual([tool["name"] for tool in request["tools"]], ["review_report"])
        audit = json.loads(request["messages"][0]["content"])
        self.assertEqual(audit["evidence"], {})
        self.assertEqual(audit["report"]["text"], text)

    def test_model_can_choose_a_second_tool_after_seeing_evidence(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        definition = self.message({"kind": "definition", "term": "净销量"})
        actuals = self.message({"kind": "actuals", "product": "A01", "period": "2026-06",
                                "comparison": "none", "metrics": ["净销量"]})

        def respond(**request):
            messages = request["messages"]
            if self.send.call_count == 1:
                return definition
            feedback = latest_receipt(messages)
            if self.send.call_count == 2:
                self.assertEqual(feedback["evidence_id"], "e1")
                self.assertIn("减退货件数", feedback["report"]["facts"][0])
                return actuals
            self.assertEqual(feedback["evidence_id"], "e2")
            net_sales_qty = feedback["report"]["sales"]["current"][0]["integer"]
            narrative = f"A01 六月净销量 {net_sales_qty} 件。净销量是已成交件数减退货件数。"
            return finish("e2", "e1", narrative=narrative)

        self.send.side_effect = respond
        result = agent.ask("A01 六月的净销量是多少？也解释一下净销量。")
        self.assertEqual(result.status, "complete")
        self.assertIn("净销量 16 件", result.text)
        self.assertIn("减退货件数", result.text)
        self.assertLess(result.text.index("16 件"), result.text.index("减退货件数"))
        self.assertEqual(self.send.call_count, 3)

    def test_sales_reports_with_same_source_keep_both_receipts_but_cite_source_once(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = Gateway("test-model", self.client)
        query = {"kind": "actuals", "product": "晨光", "period": "2026-06"}
        narrative = "晨光拿铁六月净销量 16 件，净销售额 160.00 元。"
        self.send.side_effect = [
            self.message({**query, "metrics": ["净销量"]}),
            self.message({**query, "metrics": ["净销售额"]}),
            finish("e1", "e2", narrative=narrative),
            tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""})),
        ]
        reply = Agent(gateway, data).ask("6 月晨光的净销量和净销售额是多少？")
        audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
        net_sales_qty, revenue = audit["evidence"]["e1"], audit["evidence"]["e2"]
        self.assertEqual(net_sales_qty["sales"]["current"][0]["integer"], 16)
        self.assertEqual(revenue["sales"]["current"][0]["integer"], 16000)
        self.assertEqual(net_sales_qty["source"], revenue["source"])
        self.assertEqual(reply.status, "complete")
        self.assertTrue(reply.text.startswith(f"{narrative}\n\n核验来源：\n{net_sales_qty['source']}\n元数据："))
        for citation in ("data/facts/sales/2026-06.csv", "data/semantics/sales_sources.csv#sales@", "data/semantics/metrics.csv#net_sales_qty@",
                         "data/semantics/metrics.csv#net_sales@"):
            self.assertEqual(reply.text.count(citation), 1, reply.text)

    def test_reviewer_rejects_unverified_legacy_direct_answer(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = Gateway("test-model", self.client)
        self.send.side_effect = [text_message("A01 的净销量是 999 件。"), tool_message(("review_report", {
            "approved": False, "scope_matches": False, "answer_complete": False, "issue": "未查销售记录。"})),
            text_message("")]
        with patch.object(data, "sales") as sales:
            result = Agent(gateway, data).ask("A01 六月卖了多少？")
            sales.assert_not_called()
        self.assertEqual(result.status, "needs_input", result.text)
        self.assertNotIn("999", result.text)
        self.assertEqual(self.send.call_count, 3)
        self.assertNotIn("999", json.dumps(self.send.call_args.kwargs["messages"], ensure_ascii=False))
        audit = json.loads(self.send.call_args_list[1].kwargs["messages"][0]["content"])
        self.assertEqual(audit["evidence"], {})
        self.assertIn("999", audit["report"]["text"])

    def test_unverified_sales_prose_cannot_replace_a_report_after_lookup(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        self.send.side_effect = [self.message({"kind": "actuals", "product": "A01", "period": "2026-06"}),
                                 text_message("A01 的净销量是 999 件。"), finish("not-real"), finish("e1")]
        result = agent.ask("A01 六月卖了多少？")
        self.assertEqual(result.status, "complete", result.text)
        observed = latest_receipt(self.send.call_args_list[1].kwargs["messages"])
        self.assertEqual(observed["report"]["sales"]["current"][0]["integer"], 16)
        self.assertNotIn("999", result.text)
        corrected = self.send.call_args.kwargs["messages"][-1]["content"][0]
        self.assertTrue(corrected["is_error"])
        self.assertIn("证据 ID", corrected["content"])

    def test_independent_reviewer_rejects_wrong_narrative_then_allows_the_rewrite(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = Gateway("test-model", self.client)
        query = tool_message((SALES, {"product": "美式", "day": "2026-06-07", "channel": "all", "metrics": ["净销量"]}))
        # A wording-only rejection with no identified scope conflict must not blacklist e1,
        # even if the auditor mistakenly also marks the evidence scope unconfirmed.
        reject = tool_message(("review_report", {"approved": False, "scope_matches": False, "answer_complete": False, "issue": "单位写成元了。"}))
        approve = tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))
        self.send.side_effect = [query, finish("e1", narrative="当日净销量八元。"), reject,
                                 finish("e1", narrative="当日美式净售八件。"), approve]
        reply = Agent(gateway, data).ask("2026 年 6 月 7 日美式卖了多少？")
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertTrue(reply.text.startswith("当日美式净售八件。"))
        self.assertNotIn("八元", reply.text)
        self.assertIn("单位写成元了", self.send.call_args_list[3].kwargs["messages"][-1]["content"][0]["content"])
        self.assertEqual(self.send.call_count, 5)

    def test_review_controls_answer_completeness_without_upgrading_evidence(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        query = {"kind": "actuals", "product": "薄荷冷萃", "period": "2026-06", "metrics": ["净销量"]}
        for comparison, receipt_status, answer_complete, narrative in (
            (None, "complete", False, "六月净销量 7 件；没有核验去年同期，尚不能给出同比。"),
            ("yoy", "partial", True, "六月净销量 7 件；去年同期尚未上市，无法给出同比。"),
        ):
            with self.subTest(receipt_status=receipt_status):
                gateway = Gateway("test-model", self.client)
                args = {**query, "comparison": comparison} if comparison else query
                self.send.reset_mock()
                self.send.side_effect = [self.message(args), finish("e1", narrative=narrative),
                    tool_message(("review_report", {"approved": True, "scope_matches": True,
                                                    "answer_complete": answer_complete, "issue": ""}))]
                reply = Agent(gateway, data).ask("薄荷冷萃今年六月净销量多少，同比如何？")
                audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
                receipt = audit["evidence"]["e1"]
                self.assertEqual((receipt["status"], audit["report"]["status"]), (receipt_status, receipt_status))
                self.assertEqual(receipt["sales"]["current"][0]["integer"], 7)
                self.assertEqual(reply.status, "partial", reply.text)
                self.assertEqual(reply.text.split("\n\n")[0], narrative)
                self.assertEqual(self.send.call_count, 3)

    def test_unconfirmed_query_scope_allows_retry_but_does_not_publish_fallback_numbers(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = Gateway("test-model", self.client)
        query = self.message({"kind": "actuals", "product": "美式", "period": "2026-06"})
        unconfirmed = tool_message(("review_report", {"approved": False, "scope_matches": False, "answer_complete": False,
            "scope_conflicts": [{"evidence_id": "e99", "requested_scope": "单日", "queried_scope": "整月"}],
            "issue": "当前回执尚未证实单日范围。"}))
        self.send.side_effect = [query, finish("e1"), unconfirmed, finish("e1"), unconfirmed]
        reply = Agent(gateway, data).ask("2026 年 6 月 7 日美式卖了多少？")
        self.assertEqual(reply.status, "needs_input", reply.text)
        self.assertIn("尚未确认查询范围", reply.text)
        self.assertNotIn("249", reply.text)
        self.assertEqual(self.send.call_count, 5)

    def test_explicit_day_is_available_without_plan_and_resolves_personal_alias_locally(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        label = "个人测试别名"
        agent.set_alias(label, "CF01")
        query = {"day": "2026-06-07", "product": label, "channel": "all"}
        with (patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as daily,
              patch.object(data, "sales_for") as monthly):
            self.send.side_effect = [tool_message((SALES, query)), finish("e1")]
            reply = agent.ask(f"二零二六年六月七日{label}卖了多少？")
        self.assertEqual(reply.status, "complete", reply.text)
        sales = latest_receipt(self.send.call_args.kwargs["messages"])["report"]["sales"]
        self.assertEqual((sales["channel"], sales["current"][0]["integer"]), ("all", 8))
        daily.assert_called_once()
        self.assertEqual(daily.call_args.args[:3], (date(2026, 6, 7), date(2026, 6, 7), ("CF01",)))
        monthly.assert_not_called()
        first = self.send.call_args_list[0].kwargs
        self.assertIn(SALES, [tool["name"] for tool in first["tools"]])
        payload = json.loads(first["messages"][0]["content"])
        self.assertNotIn(label, json.dumps(payload["catalog"], ensure_ascii=False))
        self.assertNotIn("aliases", payload)

    def test_daily_query_rejects_invalid_selectors_before_approval_or_reads(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        directory = self.enterContext(TemporaryDirectory())
        store = SessionStore(Path(directory) / "sessions.sqlite3")
        self.addCleanup(store.close)
        self.gateway.sessions, self.gateway.session_id, self.gateway.requires_approval = store, "day", True
        question = "2026-06-07 美式卖了多少？"
        day = {"day": "2026-06-07", "product": "美式", "channel": "all"}
        cases = ({"product": "美式", "channel": "all"}, {**day, "window_id": "invented"},
                 {**day, "day": "2026-06-31"}, {**day, "scope_id": "invented"})
        with patch.object(data, "daily_by_channel") as daily:
            for params in cases:
                with self.subTest(params=params):
                    self.send.side_effect = [tool_message((SALES, params)), text_message("")]
                    self.assertEqual(agent.ask(question).status, "needs_input")
                    feedback = self.send.call_args.kwargs["messages"][-1]["content"][0]
                    self.assertTrue(feedback["is_error"])
            daily.assert_not_called()

    def test_rejected_date_scope_cannot_be_published_on_fallback(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        for wrong, period, quantity in (
            (self.message({"kind": "actuals", "product": "美式", "period": "2026-06"}), "2026-06", 249),
            (tool_message((SALES, {"day": "2026-08-07", "product": "美式", "channel": "all"})), "2026-08-07", 2),
        ):
            with self.subTest(period=period):
                gateway = Gateway("test-model", self.client)
                reject = tool_message(("review_report", {"approved": False, "scope_matches": False, "answer_complete": False,
                    "scope_conflicts": [{"evidence_id": "e1", "requested_scope": "2026-06-07", "queried_scope": period}],
                    "issue": "所查日期范围与用户指定日期不一致。"}))
                self.send.reset_mock()
                self.send.side_effect = [wrong, finish("e1", narrative=f"6 月 7 日卖了 {quantity} 件。"), reject,
                                         finish("e1"), text_message("")]
                reply = Agent(gateway, data).ask("2026-06-07 美式卖了多少？")
                audit = json.loads(self.send.call_args_list[2].kwargs["messages"][0]["content"])
                sales = audit["evidence"]["e1"]["sales"]
                self.assertEqual((sales["period"], sales["current"][0]["integer"]), (period, quantity))
                self.assertEqual(reply.status, "needs_input", reply.text)
                self.assertNotIn(f"{quantity} 件", reply.text)
                self.assertIn("范围未通过", reply.text)
                self.assertEqual(self.send.call_count, 5)

    def test_audit_unavailable_never_publishes_unchecked_prose_or_unaudited_facts(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = Gateway("test-model", self.client, clock=lambda: 0)
        gateway._review_report = Mock(side_effect=ModelError("审核超时", True))
        query = self.message({"kind": "actuals", "product": "A01", "period": "2026-06"})
        self.send.side_effect = [query, finish("e1", narrative="销量是 999 件。")]
        reply = Agent(gateway, data).ask("A01 六月卖了多少？")
        self.assertEqual(reply.status, "error", reply.text)
        self.assertIn("报告审核异常", reply.text)
        self.assertNotIn("999", reply.text)
        self.assertNotIn("净销量 16 件", reply.text)
        self.assertIn("尚未确认查询范围", reply.text)

    def test_repeated_queries_stop_at_round_limit_and_reuse_tool_receipt(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        self.send.return_value = self.message({"kind": "actuals", "product": "A01", "period": "2026-06",
                                               "comparison": "none"})
        with patch.object(data, "sales", wraps=data.sales) as sales:
            result = agent.ask("A01 六月卖了多少？")
        sales.assert_called_once()
        self.assertEqual(self.send.call_count, 16)
        self.assertEqual(result.status, "budget_exhausted")
        self.assertIn("模型轮次上限（16 / 16）", result.text)
        self.assertNotIn("净销量 16 件", result.text)
        self.assertIn("尚未确认查询范围", result.text)

    def test_transport_fault_with_time_left_is_error_without_another_tool_read(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        query = self.message({"kind": "actuals", "product": "A01", "period": "2026-06"})
        self.send.side_effect = [query, *[anthropic.APIConnectionError(request=None) for _ in range(3)]]
        with patch.object(data, "sales", wraps=data.sales) as sales:
            reply = Agent(self.gateway, data).ask("A01 六月卖了多少？")
        self.assertEqual(reply.status, "error", reply.text)
        self.assertIn("模型连接超时", reply.text)
        self.assertNotIn("净销量 16 件", reply.text)
        self.assertIn("尚未确认查询范围", reply.text)
        self.assertNotIn("时间预算", reply.text)
        sales.assert_called_once()

    def test_elapsed_budget_after_tool_hides_unaudited_result_without_another_model_call(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        now = 0
        self.gateway.clock = lambda: now
        self.send.return_value = self.message({"kind": "actuals", "product": "A01", "period": "2026-06",
                                               "comparison": "none"})
        read_sales = data.sales

        def finish_local_work(*args, **kwargs):
            nonlocal now
            result = read_sales(*args, **kwargs)
            now = 120
            return result

        with patch.object(data, "sales", side_effect=finish_local_work):
            reply = Agent(self.gateway, data).ask("A01 六月卖了多少？")
        self.assertEqual(reply.status, "budget_exhausted")
        self.assertIn("120 秒时间预算", reply.text)
        self.assertNotIn("净销量 16 件", reply.text)
        self.assertIn("尚未确认查询范围", reply.text)
        self.send.assert_called_once()

    def test_tool_can_finish_after_the_old_thirty_second_budget(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        now = 0
        self.gateway.clock = lambda: now
        self.send.side_effect = [self.message({"kind": "actuals", "product": "A01", "period": "2026-06"}), finish("e1")]
        read_sales = data.sales

        def finish_local_work(*args, **kwargs):
            nonlocal now
            result = read_sales(*args, **kwargs)
            now = 31
            return result

        with patch.object(data, "sales", side_effect=finish_local_work):
            reply = Agent(self.gateway, data).ask("A01 六月卖了多少？")
        self.assertEqual(reply.status, "complete", reply.text)
        receipt = latest_receipt(self.send.call_args.kwargs["messages"])["report"]
        self.assertEqual(receipt["sales"]["current"][0]["integer"], 16)
        self.assertEqual(self.send.call_count, 2)

    def test_malformed_follow_up_hides_unaudited_result(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        agent = Agent(self.gateway, data)
        self.send.side_effect = [self.message({"kind": "actuals", "product": "A01", "period": "2026-06",
                                              "comparison": "none"}), tool_message(("unknown", {}))]
        result = agent.ask("A01 六月卖了多少？")
        self.assertEqual(result.status, "error")
        self.assertNotIn("净销量 16 件", result.text)
        self.assertIn("尚未确认查询范围", result.text)

    def test_incomplete_or_wrong_tool_calls_never_query(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        data.sales = Mock(wraps=data.sales)
        agent = Agent(self.gateway, data)
        params = {"kind": "actuals", "product": "A01", "period": "2026-06"}
        block = self.message(params).content[0]
        cases = (
            self.message(params, stop="max_tokens"),
            self.message(params, stop="refusal"),
            SimpleNamespace(stop_reason="tool_use", content=None),
            SimpleNamespace(stop_reason="tool_use", content=[block, block]),
            SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(type="tool_use", name="other", input=params)]),
            self.message(params=[]),
        )
        for message in cases:
            with self.subTest(message=message):
                self.send.return_value = message
                self.assertEqual(agent.ask("A01 6 月卖得怎么样？").status, "error")
        self.send.side_effect = [text_message(json.dumps(params)), tool_message(("review_report", {
            "approved": False, "scope_matches": False, "answer_complete": False, "issue": "这是参数，不是有证据的回答。"})),
            text_message("")]
        audited_agent = Agent(Gateway("test-model", self.client), data)
        self.assertEqual(audited_agent.ask("A01 6 月卖得怎么样？").status, "needs_input")
        data.sales.assert_not_called()


class MessagesProtocolTest(unittest.TestCase):
    def test_sdk_and_agent_exchange_messages_over_loopback(self):
        requests = []
        question = "6 月的晨光销量如何？"
        answer = {"kind": "actuals", "product": "晨光", "period": "2026-06", "metrics": ["净销量"]}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body, self.headers.get("Authorization"), self.headers.get("X-Api-Key")))
                if len(requests) == 1:
                    block = {"type": "tool_use", "id": "toolu_test", "name": "query_sales_data", "input": answer}
                elif len(requests) == 2:
                    block = {"type": "tool_use", "id": "toolu_report", "name": FINISH,
                             "input": {"evidence_ids": ["e1"], "narrative": "晨光拿铁六月共售出十六件。"}}
                else:
                    block = {"type": "tool_use", "id": "toolu_review", "name": "review_report",
                             "input": {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}}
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
            data = BusinessData()
            try:
                with (patch("gateway.PROXY_URL", f"http://127.0.0.1:{server.server_port}"),
                      patch.dict(os.environ, {"BASE_AGENT_PROXY_KEY": "test-only",
                                              "ANTHROPIC_AUTH_TOKEN": "must-not-forward"})):
                    model = Gateway("test-model", catalog=data.intent_catalog(), today=lambda: date(2026, 12, 24))
                    agent = Agent(model, data)
                    agent.on_model_plan = Mock()
                    agent.set_alias("个人测试别名", "A01")
                    with model.client:
                        reply = agent.ask(question)
            finally:
                data.db.close()
                server.shutdown()
                thread.join()
        self.assertEqual([(path, auth, key) for path, _, auth, key in requests],
                         [("/v1/messages", "Bearer test-only", "test-only")] * 3)
        review = requests[2][1]
        audit_payload = json.loads(review["messages"][0]["content"])
        self.assertEqual([tool["name"] for tool in review["tools"]], ["review_report"])
        self.assertIn("answer_complete", review["tools"][0]["input_schema"]["required"])
        self.assertEqual(audit_payload["question"], question)
        self.assertEqual(audit_payload["evidence"]["e1"]["sales"]["current"][0]["integer"], 16)
        self.assertIn("售出十六件", audit_payload["report"]["text"])
        self.assertTrue(reply.text.startswith("晨光拿铁六月共售出十六件。"))
        messages = requests[1][1]["messages"]
        self.assertEqual([message["role"] for message in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[1]["content"][0]["id"], "toolu_test")
        observation, = messages[2]["content"]
        self.assertEqual(observation["tool_use_id"], "toolu_test")
        self.assertIn("净销量 16 件", observation["content"])
        body = requests[0][1]
        self.assertEqual({tool["name"] for tool in body["tools"]}, {PLAN, GET_ASSET, MONTHLY, WINDOW, SALES})
        self.assertIn(FINISH, [tool["name"] for tool in requests[1][1]["tools"]])
        agent.on_model_plan.assert_not_called()
        self.assertFalse(body["tools"][0]["input_schema"]["additionalProperties"])
        content = body["messages"][0]["content"]
        payload = json.loads(content)
        self.assertEqual(payload["question"], question)
        self.assertIsNone(payload["previous"])
        self.assertEqual(payload["catalog"]["subjects"]["晨光"], ["A01"])
        self.assertIn("2026-06", payload["catalog"]["monthly_files"])
        self.assertTrue(any(asset["asset_id"] == "metric:net_sales_qty" for asset in payload["catalog"]["asset_catalog"]))
        self.assertNotIn("个人测试别名", content)
        self.assertNotIn("sales", payload["catalog"])
        self.assertIn("本轮日期：2026-12-24。", body["system"])
        self.assertNotIn(WINDOW, body["system"])
        self.assertNotIn(SALES, body["system"])
        facts = "\n".join(audit_payload["evidence"]["e1"]["facts"])
        self.assertIn("比较基准：不比较", facts)
        self.assertNotIn("净销售额", facts)
        self.assertIn("data/facts/sales/2026-06.csv", reply.text)
        self.assertEqual(reply.status, "complete")


RECOVERY_CHILD = r'''
import json, os, signal, sys
from datetime import date
from pathlib import Path
from tests.test_agent import FiscalWeekTests, FixtureGateway, Mock, WINDOW, PRODUCTS, SALES, FINISH, PLAN, finish, plan_call, text_message, tool_message
from agent_tools import RequestTools
from data_tool.sales import BusinessData
import gateway as gateway_module
import react_agent
from session import SessionStore
from agent import Agent
from main import session_command

path, phase = sys.argv[1:]
store = SessionStore(Path(path))
root = Path(path).with_name('data')
data = BusinessData(root if root.exists() else None)
client = Mock()
today = date(2027, 1, 4) if phase == 'follow-fiscal' else date(2026, 12, 26)
gateway = FixtureGateway("test-model", client, catalog=data.intent_catalog(), today=lambda: today)
gateway.sessions = store
gateway.session_id = "original-session" if phase.startswith(('crash', 'pause', 'clarify')) else "fresh-process"
if phase == 'pause-legacy':
    # Reproduce an older approval policy using the current tool names and checkpoint schema.
    react_agent.requests_sales = lambda calls: bool(calls.keys() - {PLAN, FINISH})
if phase == 'pause-pre-cutover':
    # Create a real pending checkpoint without the new tool schema marker.
    run_react = gateway_module.run_react

    def without_tool_schema(**kwargs):
        payload = json.loads(kwargs['initial_message'])
        payload.pop('tool_schema')
        return run_react(**{**kwargs, 'initial_message': json.dumps(payload, ensure_ascii=False)})

    gateway_module.run_react = without_tool_schema
agent = Agent(gateway, data)
agent.on_model_plan = lambda *_: print("PLAN DISPLAYED", flush=True)
send = client.with_options.return_value.messages.create

def event(name, original):
    def call(*args, **kwargs):
        print(name, flush=True)
        return original(*args, **kwargs)
    return call

data.campaign_window = event("READ WINDOW", data.campaign_window)
data.delivery_products = event("READ PRODUCTS", data.delivery_products)
RequestTools._bind_rule_window = event("BIND FISCAL WINDOW", RequestTools._bind_rule_window)
read_sales = data.daily_by_channel

def traced_sales(start, end, *args, **kwargs):
    print(f'READ SALES {start} {end}', flush=True)
    return read_sales(start, end, *args, **kwargs)

data.daily_by_channel = traced_sales

if phase == 'crash-mid-batch':
    write = store.checkpoint.put_writes

    def stop_after_first_receipt(config, writes, task_id, task_path=''):
        write(config, writes, task_id, task_path)
        for channel, value in writes:
            if channel == 'ledger' and bool(value.value.window) != bool(value.value.scope_id):
                print('SAVED WINDOW' if value.value.window else 'SAVED PRODUCTS', flush=True)
                os.kill(os.getpid(), signal.SIGKILL)

    store.checkpoint.put_writes = stop_after_first_receipt

def sales_summary(observation):
    sale = observation['report']['sales']
    narrative = f"本期净销量 {sale['current'][0]['integer']} 件。"
    if sale['baseline']:
        narrative += f"基期 {sale['comparison_period']}：净销量 {sale['baseline'][0]['integer']} 件。"
    return finish(observation['evidence_id'], narrative=narrative)


def respond(**request):
    messages = request['messages']
    feedback = messages[-1]['content']
    observations = [json.loads(block['content']) for block in feedback] if isinstance(feedback, list) else []
    if phase.endswith('-fiscal'):
        if not observations:
            assert f'本轮日期：{today.isoformat()}。' in request['system']
            return tool_message((PLAN, {'steps': [
                {'tools': [WINDOW], 'action': '核对财务周与基期。'},
                {'tools': [SALES], 'action': '汇总两个窗口的销售。'},
            ]}))
        observed = observations[0]
        if observed['status'] == 'plan_displayed':
            if phase == 'clarify-fiscal':
                window = {**FiscalWeekTests.CURRENT_ONLY, 'require_comparison': True}
            else:
                # Supply only the baseline; the already-confirmed current window survives the date change.
                window = {'kind': 'fiscal_week', 'comparison': 'previous_period', 'baseline': FiscalWeekTests.BASELINE}
            return tool_message((WINDOW, window))
        if observed['status'] == 'needs_input':
            assert phase == 'clarify-fiscal', observed
            return finish(observed['evidence_id'], narrative='本期为 2026-W51。请确认比较基期。')
        if 'window_id' in observed:
            return tool_message((SALES, {'window_id': observed['window_id'], 'region': '华东', 'channel': 'all', 'breakdown': True}))
        sales = observed['report']['sales']
        points = sales['by_channel']['delivery']['contribution_pp']['净销售额']
        return finish(observed['evidence_id'], narrative=f"华东外卖贡献 {points} 个百分点；无法确认经营原因。")
    if phase == 'next':
        history = [json.loads(message['content'])['question'] for message in messages
                   if message['role'] == 'user' and isinstance(message['content'], str)]
        assert history == ['秋奶活动期间外卖卖了多少？', '6 月晨光卖了多少？'], history
        if observations:
            assert observations[0]['evidence_id'] == 'e1'
            return sales_summary(observations[0])
        return tool_message(('query_sales_data', {'kind':'actuals','product':'晨光','period':'2026-06'}))
    if not observations:
        return tool_message(plan_call())
    if observations[0]['status'] == 'plan_displayed':
        window_args = {'kind':'campaign', 'event':'秋奶', 'year':2026}
        if phase == 'pause-compare':
            window_args['comparison'] = 'previous_year'
        return tool_message((WINDOW, window_args), (PRODUCTS, {}))
    window = next((item['window_id'] for item in observations if 'window_id' in item), None)
    if window is not None:
        scope = next(item['scope_id'] for item in observations if 'scope_id' in item)
        if phase == 'crash':
            print('BOTH LOOKUPS SAVED', flush=True)
            os.kill(os.getpid(), signal.SIGKILL)
        return tool_message((SALES, {'window_id':window, 'scope_id':scope, 'channel':'delivery'}))
    return sales_summary(observations[0])

send.side_effect = respond
try:
    if phase in ('crash-initial', 'crash-next-input'):
        if phase == 'crash-next-input':
            send.side_effect = None
            send.return_value = text_message('早上好！')
            assert agent.ask('早上好').status == 'complete'
        write_checkpoint = store.checkpoint.put

        def stop_after_input(config, checkpoint, metadata, new_versions):
            result = write_checkpoint(config, checkpoint, metadata, new_versions)
            if metadata['source'] == 'input':
                assert '__start__' in checkpoint['channel_values']
                print('FIRST CHECKPOINT SAVED', flush=True)
                os.kill(os.getpid(), signal.SIGKILL)
            return result

        store.checkpoint.put = stop_after_input
        reply = agent.ask('秋奶活动期间外卖卖了多少？')
    elif phase == 'clarify-fiscal':
        reply = agent.ask('华东上个财务周销售额为什么下滑，外卖贡献多少？')
    elif phase == 'follow-fiscal':
        session_command(agent, gateway, '/resume')
        gateway.requires_approval = True
        reply = agent.ask('跟前一财务周比。')
    elif phase in ('crash', 'crash-mid-batch') or phase.startswith('pause'):
        gateway.requires_approval = phase.startswith('pause')
        reply = agent.ask('秋奶活动期间外卖卖了多少，同比如何？' if phase == 'pause-compare'
                          else '秋奶活动期间外卖卖了多少？')
    elif phase in ('approve', 'deny', 'approve-fiscal'):
        session_command(agent, gateway, '/resume')
        reply = session_command(agent, gateway, '/' + phase.split('-')[0])
    elif phase == 'next':
        session_command(agent, gateway, '/resume')
        reply = agent.ask('6 月晨光卖了多少？')
    else:
        reply = session_command(agent, gateway, '/resume')
    print('STATUS', reply.status, flush=True)
    print(reply.text, flush=True)
finally:
    store.close()
    data.db.close()
'''


class DurableSessionTests(unittest.TestCase):
    def test_unreadable_checkpoint_is_a_system_error_not_missing_input(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        gateway = FixtureGateway("test-model", Mock())
        gateway.sessions = Mock()
        gateway.sessions.latest.side_effect = PermissionError("unreadable checkpoint")
        reply = session_command(Agent(gateway, data), gateway, "/resume")
        self.assertEqual(reply.status, "error")
        self.assertIn("读取会话检查点异常", reply.text)
        gateway.client.with_options.assert_not_called()

    def child(self, path, phase):
        return subprocess.run([sys.executable, "-c", RECOVERY_CHILD, str(path), phase],
                              cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=15)

    def test_resume_needs_no_id_and_selects_the_newest_saved_conversation(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        with TemporaryDirectory() as directory:
            store = SessionStore(Path(directory) / "sessions.sqlite3")
            try:
                client = Mock()
                send = client.with_options.return_value.messages.create
                send.return_value = text_message("你好！")
                gateway = FixtureGateway("test-model", client)
                gateway.sessions = store
                agent = Agent(gateway, data)
                self.assertIn("没有可恢复", session_command(agent, gateway, "/resume").text)
                for key, question in (("older", "早上好"), ("newer", "晚上好")):
                    gateway.session_id = key
                    self.assertEqual(agent.ask(question).status, "complete")
                gateway.session_id = "fresh-process"
                output = StringIO()
                with redirect_stdout(output):
                    reply = session_command(agent, gateway, "/resume")
                self.assertEqual(reply.status, "complete", reply.text)
                self.assertEqual(gateway.session_id, "newer")
                self.assertIn("晚上好", output.getvalue())
                self.assertNotIn("早上好", output.getvalue())
                self.assertEqual(send.call_count, 2)
            finally:
                store.close()

    def test_token_cap_counts_cache_writes_but_not_reads_and_stops_before_tool_execution(self):
        directory = self.enterContext(TemporaryDirectory())
        store = SessionStore(Path(directory) / "sessions.sqlite3")
        self.addCleanup(store.close)
        data = BusinessData()
        self.addCleanup(data.db.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        proposal = tool_message((MONTHLY, {"kind": "actuals", "product": "晨光", "period": "2026-06"}))
        proposal.usage = SimpleNamespace(input_tokens=1, output_tokens=1, cache_creation_input_tokens=3,
                                         cache_read_input_tokens=1000)
        send.side_effect = [proposal, text_message("你好！"), tool_message(("review_report", {
            "approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))]
        gateway = Gateway("test-model", client)
        gateway.sessions, gateway.session_id, gateway.model_token_limit = store, "capped", 5
        agent = Agent(gateway, data)
        with patch.object(data, "sales") as sales:
            reply = agent.ask("6 月晨光净销量多少？")
            self.assertEqual(reply.status, "budget_exhausted", reply.text)
            self.assertIn("token 上限（5 / 5）", reply.text)
            sales.assert_not_called()
            send.assert_called_once()
        saved = store.get("capped")
        self.assertEqual(saved.checkpoint["channel_values"]["model_tokens"], 5)
        self.assertEqual(saved.checkpoint["channel_values"]["cache_read_tokens"], 1000)
        self.assertEqual(saved.checkpoint["channel_values"]["reply"], reply)
        self.assertEqual(session_command(agent, gateway, "/resume").status, "complete")
        send.assert_called_once()
        self.assertEqual(agent.ask("你好").text, "你好！")
        next_send = send.call_args_list[1].kwargs["messages"]
        self.assertEqual(next_send[-2]["content"][0]["tool_use_id"], f"call_{MONTHLY}_0")
        values = store.get("capped").checkpoint["channel_values"]
        self.assertEqual((values["model_tokens"], values["cache_read_tokens"]), (4, 0))

    def test_cache_reads_do_not_exhaust_budget_for_tool_or_audit(self):
        store = SessionStore(Path(self.enterContext(TemporaryDirectory())) / "sessions.sqlite3")
        self.addCleanup(store.close)
        data = BusinessData()
        self.addCleanup(data.db.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        proposal = tool_message((MONTHLY, {"kind": "actuals", "product": "晨光", "period": "2026-06"}))
        proposal.usage.cache_read_input_tokens = 64_000
        review = tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))
        review.usage.cache_read_input_tokens = 12_000
        send.side_effect = [proposal, finish("e1"), review]
        gateway = Gateway("test-model", client)
        gateway.sessions, gateway.session_id, gateway.model_token_limit = store, "cache-read", 7
        agent = Agent(gateway, data)
        reply = agent.ask("6 月晨光净销量多少？")
        self.assertEqual(reply.status, "complete", reply.text)
        audit = json.loads(send.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(audit["evidence"]["e1"]["sales"]["current"][0]["integer"], 16)
        values = store.get("cache-read").checkpoint["channel_values"]
        self.assertEqual((values["model_tokens"], values["cache_read_tokens"]), (6, 76_000))
        trace = session_command(agent, gateway, "/trace")
        self.assertIn("预算 Token 6｜缓存读取 Token 76000", trace.text)
        self.assertEqual(send.call_count, 3)

    def test_token_usage_survives_approval_without_charging_the_same_message_twice(self):
        for decision in ("approve", "deny"):
            with self.subTest(decision=decision), TemporaryDirectory() as directory:
                db = Path(directory) / "sessions.sqlite3"
                data = BusinessData()
                try:
                    client = Mock()
                    proposal = tool_message((MONTHLY, {"kind": "actuals", "product": "晨光", "period": "2026-06"}))
                    proposal.usage.input_tokens = 2
                    proposal.usage.cache_read_input_tokens = 4096
                    client.with_options.return_value.messages.create.return_value = proposal
                    gateway = FixtureGateway("test-model", client)
                    first = SessionStore(db)
                    gateway.sessions, gateway.session_id, gateway.requires_approval = first, "tokens", True
                    gateway.model_token_limit = 7
                    try:
                        self.assertEqual(Agent(gateway, data).ask("6 月晨光销量多少？").status, "awaiting_approval")
                    finally:
                        first.close()
                    resumed = FixtureGateway("test-model", Mock())
                    resumed.model_token_limit = 2  # A new process cannot change the existing request's cap.
                    send = resumed.client.with_options.return_value.messages.create
                    send.return_value = finish("e1", narrative="不应发布此正文")
                    send.return_value.usage.cache_read_input_tokens = 512
                    store = SessionStore(db)
                    resumed.sessions, resumed.session_id = store, "new-process"
                    try:
                        agent = Agent(resumed, data)
                        self.assertEqual(session_command(agent, resumed, "/resume").status, "awaiting_approval")
                        send.assert_not_called()
                        with patch.object(data, "sales", wraps=data.sales) as sales:
                            reply = session_command(agent, resumed, "/" + decision)
                            if decision == "approve":
                                sales.assert_called_once()
                                send.assert_called_once()
                                self.assertEqual(reply.status, "budget_exhausted", reply.text)
                                self.assertIn("token 上限（7 / 7）", reply.text)
                                self.assertNotIn("净销量 16 件", reply.text)
                                self.assertIn("尚未确认查询范围", reply.text)
                                self.assertNotIn("不应发布此正文", reply.text)
                            else:
                                sales.assert_not_called()
                                send.assert_not_called()
                                self.assertEqual(reply.status, "cancelled")
                        values = store.get("tokens").checkpoint["channel_values"]
                        self.assertEqual(values["model_tokens"], 7 if decision == "approve" else 3)
                        self.assertEqual(values["cache_read_tokens"], 4608 if decision == "approve" else 4096)
                        self.assertEqual(values["model_token_limit"], 7)
                    finally:
                        store.close()
                finally:
                    data.db.close()

    def test_audit_missing_answer_completeness_is_error_even_at_token_cap(self):
        directory = self.enterContext(TemporaryDirectory())
        store = SessionStore(Path(directory) / "sessions.sqlite3")
        self.addCleanup(store.close)
        data = BusinessData()
        self.addCleanup(data.db.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        send.side_effect = [tool_message((MONTHLY, {"kind": "actuals", "product": "晨光", "period": "2026-06"})),
                            finish("e1", narrative="晨光六月卖了十六件。"), tool_message(("review_report", {
                                "approved": True, "scope_matches": True, "issue": ""}))]
        gateway = Gateway("test-model", client)
        gateway.sessions, gateway.session_id, gateway.model_token_limit = store, "audit", 6
        reply = Agent(gateway, data).ask("6 月晨光销量多少？")
        self.assertEqual(reply.status, "error")
        self.assertIn("报告审核未返回有效结果", reply.text)
        self.assertNotIn("净销量 16 件", reply.text)
        self.assertIn("尚未确认查询范围", reply.text)
        self.assertNotIn("晨光六月卖了十六件。", reply.text)
        self.assertEqual(send.call_count, 3)
        values = store.get("audit").checkpoint["channel_values"]
        self.assertEqual((values["model_tokens"], values["reviews"]), (6, 1))

    def test_missing_token_usage_stops_without_running_proposed_tool(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        client = Mock()
        send = client.with_options.return_value.messages.create
        proposal = tool_message((MONTHLY, {"kind": "actuals", "product": "晨光", "period": "2026-06"}))
        del proposal.usage
        send.return_value = proposal
        with patch.object(data, "sales") as sales:
            reply = Agent(Gateway("test-model", client), data).ask("6 月晨光销量多少？")
            sales.assert_not_called()
        self.assertEqual(reply.status, "error")
        self.assertIn("未返回可用的 token 用量", reply.text)
        send.assert_called_once()

    def test_exhausted_budget_persists_terminal_reply_and_allows_another_question(self):
        data = BusinessData()
        self.addCleanup(data.db.close)
        with TemporaryDirectory() as directory:
            store = SessionStore(Path(directory) / "sessions.sqlite3")
            try:
                client = Mock()
                send = client.with_options.return_value.messages.create
                send.return_value = tool_message(("query_sales_data", {"kind": "invalid"}))
                gateway = FixtureGateway("test-model", client)
                gateway.sessions = store
                gateway.session_id = "exhausted"
                agent = Agent(gateway, data)
                exhausted = agent.ask("六月销量是多少？")
                self.assertEqual(exhausted.status, "budget_exhausted", exhausted.text)
                self.assertEqual(send.call_count, MAX_ROUNDS)
                self.assertEqual(store.latest().checkpoint["channel_values"]["reply"], exhausted)
                with redirect_stdout(StringIO()):
                    resumed = session_command(agent, gateway, "/resume")
                self.assertEqual(resumed.status, "complete", resumed.text)
                self.assertEqual(send.call_count, MAX_ROUNDS)
                send.return_value = text_message("你好！")
                self.assertEqual(agent.ask("你好").text, "你好！")
                self.assertEqual(send.call_count, MAX_ROUNDS + 1)
            finally:
                store.close()

    def test_resume_from_input_checkpoint_recovers_the_current_question(self):
        for phase in ("crash-initial", "crash-next-input"):
            with self.subTest(phase=phase), TemporaryDirectory() as directory:
                db = Path(directory) / "session.sqlite3"
                first = self.child(db, phase)
                self.assertEqual(first.returncode, -9, first.stdout + first.stderr)
                self.assertIn("FIRST CHECKPOINT SAVED", first.stdout)
                self.assertNotIn("READ ", first.stdout)
                second = self.child(db, "resume")
                self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
                self.assertIn("[历史] 你：秋奶活动期间外卖卖了多少？", second.stdout)
                self.assertIn("STATUS complete", second.stdout)
                self.assertIn("净销量 42 件", second.stdout)
                self.assertEqual(second.stdout.count("READ SALES"), 1, second.stdout)
                if phase == "crash-next-input":
                    self.assertEqual(second.stdout.count("早上好！"), 1, second.stdout)

    def test_killed_process_resumes_only_unfinished_tools(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "session.sqlite3"
            first = self.child(db, "crash")
            self.assertEqual(first.returncode, -9, first.stdout + first.stderr)
            self.assertIn("BOTH LOOKUPS SAVED", first.stdout)
            self.assertIn("READ WINDOW", first.stdout)
            self.assertIn("READ PRODUCTS", first.stdout)
            self.assertNotIn("READ SALES", first.stdout)
            second = self.child(db, "resume")
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertNotIn("READ WINDOW", second.stdout)
            self.assertNotIn("READ PRODUCTS", second.stdout)
            self.assertEqual(second.stdout.count("READ SALES"), 1, second.stdout)
            self.assertNotIn("PLAN DISPLAYED", second.stdout)
            self.assertIn("STATUS complete", second.stdout)
            self.assertIn("净销量 42 件", second.stdout)
            done = self.child(db, "resume")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertNotIn("READ SALES", done.stdout)
            self.assertIn("会话已恢复", done.stdout)
            following = self.child(db, "next")
            self.assertEqual(following.returncode, 0, following.stdout + following.stderr)
            self.assertIn("STATUS complete", following.stdout)
            self.assertIn("净销量 16 件", following.stdout)
            self.assertNotIn("READ SALES", following.stdout)

    def test_resume_preserves_saved_receipt_mid_batch(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "session.sqlite3"
            first = self.child(db, "crash-mid-batch")
            self.assertEqual(first.returncode, -9, first.stdout + first.stderr)
            saved = "WINDOW" if "SAVED WINDOW" in first.stdout else "PRODUCTS"
            self.assertIn(f"SAVED {saved}", first.stdout)
            second = self.child(db, "resume")
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertNotIn(f"READ {saved}", second.stdout)
            self.assertEqual(second.stdout.count("READ SALES"), 1, second.stdout)
            self.assertIn("STATUS complete", second.stdout)
            self.assertIn("净销量 42 件", second.stdout)

    def test_pending_approval_survives_restart_and_denial_does_not_read(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "session.sqlite3"
            first = self.child(db, "pause")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("STATUS awaiting_approval", first.stdout)
            self.assertIn(f'"{SALES}"', first.stdout)
            self.assertEqual(first.stdout.count("READ WINDOW"), 1, first.stdout)
            self.assertEqual(first.stdout.count("READ PRODUCTS"), 1, first.stdout)
            self.assertNotIn("READ SALES", first.stdout)
            reopened = self.child(db, "resume")
            self.assertEqual(reopened.returncode, 0, reopened.stdout + reopened.stderr)
            self.assertIn("STATUS awaiting_approval", reopened.stdout)
            self.assertNotIn("READ ", reopened.stdout)
            denied = self.child(db, "deny")
            self.assertEqual(denied.returncode, 0, denied.stdout + denied.stderr)
            self.assertIn("STATUS cancelled", denied.stdout)
            self.assertNotIn("READ ", denied.stdout)

    def test_approved_batch_after_restart_executes_once(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "session.sqlite3"
            paused = self.child(db, "pause")
            self.assertEqual(paused.returncode, 0, paused.stdout + paused.stderr)
            approved = self.child(db, "approve")
            self.assertEqual(approved.returncode, 0, approved.stdout + approved.stderr)
            self.assertEqual(approved.stdout.count("READ SALES"), 1, approved.stdout)
            self.assertNotIn("READ WINDOW", approved.stdout)
            self.assertNotIn("READ PRODUCTS", approved.stdout)
            self.assertNotIn("PLAN DISPLAYED", approved.stdout)
            self.assertIn("STATUS complete", approved.stdout)
            repeated = self.child(db, "approve")
            self.assertEqual(repeated.returncode, 0, repeated.stdout + repeated.stderr)
            self.assertIn("没有待审批操作", repeated.stdout)
            self.assertNotIn("READ ", repeated.stdout)

    def test_one_approval_after_restart_reads_both_comparison_windows_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            copytree(DEFAULT_DATA, root)
            data = BusinessData(root)
            self.addCleanup(data.db.close)
            add_campaign_baseline(data)
            db = Path(directory) / "sessions.sqlite3"
            paused = self.child(db, "pause-compare")
            self.assertEqual(paused.returncode, 0, paused.stdout + paused.stderr)
            self.assertIn("STATUS awaiting_approval", paused.stdout)
            self.assertIn(f'"{SALES}"', paused.stdout)
            self.assertNotIn("READ SALES", paused.stdout)
            for value in ("2026-08-07", "2026-08-09", "2025-08-07"):
                self.assertIn(value, paused.stdout)
            approved = self.child(db, "approve")
            self.assertEqual(approved.returncode, 0, approved.stdout + approved.stderr)
            self.assertCountEqual([line for line in approved.stdout.splitlines() if line.startswith("READ SALES")], [
                "READ SALES 2026-08-07 2026-08-09", "READ SALES 2025-08-07 2025-08-07",
            ])
            self.assertIn("STATUS complete", approved.stdout)
            self.assertIn("基期 立秋第一杯奶茶（2025-08-07）：净销量 109 件", approved.stdout)
            self.assertNotIn("READ WINDOW", approved.stdout)
            self.assertNotIn("READ PRODUCTS", approved.stdout)
            repeated = self.child(db, "approve")
            self.assertEqual(repeated.returncode, 0, repeated.stdout + repeated.stderr)
            self.assertIn("没有待审批操作", repeated.stdout)
            self.assertNotIn("READ ", repeated.stdout)

    def test_fiscal_follow_up_and_approval_keep_confirmed_model_windows_across_processes(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        copy_iso_week_sales(directory / "data")
        db = directory / "sessions.sqlite3"
        clarification = self.child(db, "clarify-fiscal")
        self.assertEqual(clarification.returncode, 0, clarification.stdout + clarification.stderr)
        self.assertIn("STATUS needs_input", clarification.stdout)
        self.assertIn("2026-W51", clarification.stdout)
        self.assertEqual(clarification.stdout.count("BIND FISCAL WINDOW"), 1)
        self.assertNotIn("READ SALES", clarification.stdout)

        paused = self.child(db, "follow-fiscal")
        self.assertEqual(paused.returncode, 0, paused.stdout + paused.stderr)
        self.assertIn("STATUS awaiting_approval", paused.stdout)
        for value in ("2026-W51", "2026-W50", "2026-12-14", "2026-12-20", "2026-12-07", "2026-12-13"):
            self.assertIn(value, paused.stdout)
        self.assertEqual(paused.stdout.count("BIND FISCAL WINDOW"), 1)
        self.assertNotIn("READ SALES", paused.stdout)

        approved = self.child(db, "approve-fiscal")
        self.assertEqual(approved.returncode, 0, approved.stdout + approved.stderr)
        self.assertIn("STATUS partial", approved.stdout)
        self.assertIn("华东外卖贡献 -12.00 个百分点", approved.stdout)
        self.assertIn(FiscalWeekTests.SOURCE, approved.stdout)
        self.assertCountEqual([line for line in approved.stdout.splitlines() if line.startswith("READ SALES")], [
            "READ SALES 2026-12-14 2026-12-20", "READ SALES 2026-12-07 2026-12-13",
        ])
        self.assertNotIn("BIND FISCAL WINDOW", approved.stdout)
        self.assertNotIn("PLAN DISPLAYED", approved.stdout)
        repeated = self.child(db, "approve-fiscal")
        self.assertEqual(repeated.returncode, 0, repeated.stdout + repeated.stderr)
        self.assertIn("没有待审批操作", repeated.stdout)
        self.assertNotIn("BIND FISCAL WINDOW", repeated.stdout)
        self.assertNotIn("READ ", repeated.stdout)

    def test_metadata_approval_saved_before_policy_change_honors_existing_decision(self):
        for decision in ("approve", "deny"):
            with self.subTest(decision=decision), TemporaryDirectory() as directory:
                db = Path(directory) / "sessions.sqlite3"
                paused = self.child(db, "pause-legacy")
                self.assertEqual(paused.returncode, 0, paused.stdout + paused.stderr)
                self.assertIn("STATUS awaiting_approval", paused.stdout)
                self.assertIn(f'"{WINDOW}"', paused.stdout)
                self.assertNotIn("READ ", paused.stdout)
                resumed = self.child(db, decision)
                self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
                if decision == "deny":
                    self.assertIn("STATUS cancelled", resumed.stdout)
                    self.assertNotIn("READ ", resumed.stdout)
                else:
                    self.assertIn("READ WINDOW", resumed.stdout)
                    self.assertIn("READ PRODUCTS", resumed.stdout)
                    self.assertIn("STATUS awaiting_approval", resumed.stdout)
                    self.assertIn(f'"{SALES}"', resumed.stdout)
                    self.assertNotIn("READ SALES", resumed.stdout)

    def test_pre_cutover_pending_approval_cannot_execute_under_new_tool_schema(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "sessions.sqlite3"
            paused = self.child(db, "pause-pre-cutover")
            self.assertEqual(paused.returncode, 0, paused.stdout + paused.stderr)
            self.assertIn("STATUS awaiting_approval", paused.stdout)
            self.assertNotIn("READ SALES", paused.stdout)
            approved = self.child(db, "approve")
            self.assertEqual(approved.returncode, 0, approved.stdout + approved.stderr)
            self.assertIn("STATUS needs_input", approved.stdout)
            self.assertIn("旧工具版本", approved.stdout)
            self.assertNotIn("READ ", approved.stdout)

    def test_query_approval_depends_on_operation(self):
        for question, name, params, expected in (
            ("净销量是什么意思？", MONTHLY, {"kind": "definition", "term": "净销量"}, "complete"),
            ("6 月晨光卖了多少？", MONTHLY, {"kind": "actuals", "period": "2026-06", "product": "晨光"}, "awaiting_approval"),
            ("6 月晨光为什么卖得少？", MONTHLY, {"kind": "why", "period": "2026-06", "product": "晨光"}, "awaiting_approval"),
            ("2026 年 6 月 7 日美式卖了多少？", SALES, {"day": "2026-06-07", "product": "美式", "channel": "all"}, "awaiting_approval"),
        ):
            with self.subTest(question=question), TemporaryDirectory() as directory:
                store = SessionStore(Path(directory) / "sessions.sqlite3")
                data = BusinessData()
                try:
                    client = Mock()
                    client.with_options.return_value.messages.create.side_effect = [
                        tool_message((name, params)), finish("e1"),
                    ]
                    gateway = FixtureGateway("test-model", client)
                    gateway.sessions, gateway.session_id, gateway.requires_approval = store, "query", True
                    agent = Agent(gateway, data)
                    with (patch.object(data, "sales", wraps=data.sales) as read_sales,
                          patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as read_daily):
                        reply = agent.ask(question)
                        self.assertEqual(reply.status, expected, reply.text)
                        if expected == "awaiting_approval":
                            self.assertIn(f'"{name}"', reply.text)
                            self.assertEqual(session_command(agent, gateway, "/deny").status, "cancelled")
                        else:
                            receipt = latest_receipt(client.with_options.return_value.messages.create.call_args.kwargs["messages"])
                            self.assertIn("已成交件数减退货件数", "\n".join(receipt["report"]["facts"]))
                        read_sales.assert_not_called()
                        read_daily.assert_not_called()
                finally:
                    store.close()
                    data.db.close()


if __name__ == "__main__":
    unittest.main()
