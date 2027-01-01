"""Wire-level regressions for the model's business scope and tool feedback."""
from datetime import date
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent import Agent
from agent_tools import BUSINESS_RULE, MONTHLY, ROUTE, SALES, WINDOW, RequestTools
from data_tool.sales import DEFAULT_DATA, BusinessData
from gateway import Gateway
from tests.test_agent import finish, latest_receipt, tool_message


class SemanticCatalogTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.send = self.client.with_options.return_value.messages.create

    def data(self, root=None):
        data = BusinessData(root)
        self.addCleanup(data.db.close)
        return data

    @staticmethod
    def publish():
        return tool_message(("review_report", {"approved": True, "scope_matches": True,
                                               "answer_complete": True, "issue": ""}))

    def test_alternate_root_supplies_metric_meaning_and_rule_text(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "data"
        copytree(DEFAULT_DATA, root)
        rules = root / "business_rules.json"
        documents = json.loads(rules.read_text(encoding="utf-8"))
        sales = next(rule for rule in documents if rule["id"] == "sales")
        sales.update(version="test", goal="不同数据根的销售口径")
        sales["requirements"].append("以本数据根的指标为准。")
        rules.write_text(json.dumps(documents, ensure_ascii=False), encoding="utf-8")
        metrics = root / "metrics.csv"
        metrics.write_text(metrics.read_text(encoding="utf-8").replace("net_units,净销量", "fixture_units,净销量"),
                           encoding="utf-8")
        data = self.data(root)
        tools = RequestTools("查本期净销量", 2026, data, Mock(), support=Mock())
        self.assertIn({"id": "sales", "scope": sales["goal"]}, tools.rule_catalog())
        tools.invoke(ROUTE, {"intent": "sales"})
        self.assertEqual(tools.invoke(BUSINESS_RULE, {"rule_id": "sales"})["rule"], sales)
        gateway = Gateway("test-model", self.client, catalog=data.intent_catalog())
        self.send.side_effect = [tool_message((SALES, {"day": "2026-06-07", "channel": "all", "product": "CF01",
                                                      "metrics": ["fixture_units"]})),
                                 finish("e1", narrative="当日经典美式净销量 8 件。"), self.publish()]
        reply = Agent(gateway, data).ask("2026-06-07 经典美式净销量是多少？")
        payload = json.loads(self.send.call_args_list[0].kwargs["messages"][0]["content"])
        metric = next(m for m in payload["catalog"]["metric_catalog"] if m["id"] == "fixture_units")
        self.assertEqual((metric["name"], metric["measure"], metric["unit"]), ("净销量", "units", "件"))
        self.assertIn("daily_sales", payload["catalog"]["table_guide"])
        self.assertIn("无法确认变化原因", payload["catalog"]["analysis_limits"]["why"])
        self.assertEqual(payload["business_rule"], sales)
        self.assertEqual(reply.status, "complete", reply.text)

    def test_missing_channel_is_rejected_before_the_model_corrects_it(self):
        data = self.data()
        gateway = Gateway("test-model", self.client)
        args = {"day": "2026-06-07", "product": "CF01", "metrics": ["net_units"]}
        self.send.side_effect = [tool_message((SALES, args)), tool_message((SALES, {**args, "channel": "delivery"})),
                                 finish("e1", narrative="当日经典美式外卖净销量 3 件。"), self.publish()]
        with patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as read:
            reply = Agent(gateway, data).ask("2026-06-07 经典美式外卖卖了多少？")
        read.assert_called_once()
        feedback = self.send.call_args_list[1].kwargs["messages"][-1]["content"][0]
        self.assertTrue(feedback["is_error"])
        self.assertIn("channel", feedback["content"])
        observed = latest_receipt(self.send.call_args_list[2].kwargs["messages"])
        self.assertEqual(observed["report"]["sales"]["channel"], "delivery")
        self.assertEqual(observed["report"]["sales"]["current"][0]["integer"], 3)
        self.assertEqual(reply.status, "complete", reply.text)

    def test_unavailable_sale_scope_is_returned_to_model_without_approval_or_read(self):
        data = self.data()
        gateway = Gateway("test-model", self.client)
        gateway.requires_approval = True
        gap = "现有日销售数据不支持按 E1 门店查询，未读取或改查其他范围。"
        self.send.side_effect = [tool_message((SALES, {"day": "2026-06-07", "store": "E1", "channel": "all"})),
                                 finish("e1", narrative=gap), self.publish()]
        with (patch.object(data, "daily_by_channel") as daily, patch.object(data, "sales") as monthly):
            reply = Agent(gateway, data).ask("2026-06-07 E1 门店卖了多少？")
        daily.assert_not_called()
        monthly.assert_not_called()
        observed = latest_receipt(self.send.call_args_list[1].kwargs["messages"])
        self.assertEqual(observed["status"], "unsupported")
        self.assertIn("store", "".join(observed["report"]["notes"]))
        self.assertEqual((reply.status, reply.text), ("unsupported", gap))

    def test_missing_fiscal_window_can_be_corrected_by_the_model(self):
        data = self.data()
        gateway = Gateway("test-model", self.client, today=lambda: date(2027, 1, 1))
        window = {"kind": "fiscal_week", "current": {"label": "2026-W51", "start": "2026-12-14", "end": "2026-12-20"}}

        def query_sales(**request):
            bound = latest_receipt(request["messages"])
            return tool_message((SALES, {"window_id": bound["window_id"], "region": "华东", "channel": "all"}))

        script = iter([tool_message((WINDOW, {"kind": "fiscal_week"})), tool_message((WINDOW, window)), query_sales,
                       finish("e2", narrative="华东 2026-W51 全渠道净销量 944 件。"), self.publish()])

        def respond(**request):
            message = next(script)
            return message(**request) if callable(message) else message

        self.send.side_effect = respond
        reply = Agent(gateway, data).ask("华东 2026-W51 净销量多少？")
        initial = latest_receipt(self.send.call_args_list[1].kwargs["messages"])
        self.assertEqual(initial["status"], "needs_input")
        self.assertEqual(reply.status, "complete", reply.text)

    def test_monthly_tool_does_not_interpret_product_as_an_activity(self):
        data = self.data()
        agent = Agent(None, data)
        tools = RequestTools("秋奶活动期间卖了多少？", 2026, data, lambda intent: agent.query_for_resume(intent, None))
        with patch.object(data, "campaign_window") as dates:
            result = tools.invoke(MONTHLY, {"kind": "actuals", "product": "秋奶"})
        dates.assert_not_called()
        self.assertEqual(result["status"], "needs_input")
