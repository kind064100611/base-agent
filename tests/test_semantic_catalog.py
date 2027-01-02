"""Wire-level regressions for the model's business scope and tool feedback."""
from datetime import date
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent import Agent
from agent_tools import BUSINESS_RULE, GET_ASSET, MONTHLY, PLAN, ROUTE, SALES, WINDOW, RequestTools
from data_tool.assets import asset_ref
from data_tool.ontology import load_domain_models
from data_tool.sales import DEFAULT_DATA, BusinessData
from gateway import Gateway
from main import session_command
from session import SessionStore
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

    def test_ontology_is_discoverable_and_scoped_without_becoming_evidence(self):
        data = self.data()
        tools = RequestTools("统计销售", 2027, data, Mock(), support=Mock())
        directory = tools.invoke(ROUTE, {"intent": "sales"})["asset_catalog"]
        self.assertEqual([row["asset_id"] for row in directory], ["ontology:sales"])
        tools.invoke(BUSINESS_RULE, {"rule_id": "sales"})
        receipt = tools.invoke(GET_ASSET, {"asset_id": "ontology:sales"})
        self.assertEqual(receipt["asset"]["source"], "data/semantics/ontology/sales.json")
        self.assertIn({"subject": "store", "predicate": "belongs_to", "object": "region"},
                      receipt["asset"]["details"]["relations"])
        self.assertFalse(tools.state.evidence)
        with self.assertRaisesRegex(ValueError, "未找到本轮可访问的本体"):
            tools.invoke(GET_ASSET, {"asset_id": "ontology:support"})

    def test_domain_validation_rejects_a_relation_to_an_unknown_concept(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "ontology"
        copytree(DEFAULT_DATA / "semantics" / "ontology", root)
        root.joinpath("sales.json").write_text(
            root.joinpath("sales.json").read_text(encoding="utf-8").replace('"object": "region"', '"object": "unknown_region"'),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "本体关系须引用本域登记的概念"):
            load_domain_models(root)

    def test_personal_alias_uses_asset_lookup_and_only_resolved_alias_is_cited(self):
        data = self.data()
        gateway = Gateway("test-model", self.client)
        agent = Agent(gateway, data)
        agent.set_alias("早咖", "CF01")
        agent.set_alias("另一条个人别名", "A01")
        self.send.side_effect = [tool_message((GET_ASSET, {"asset_id": "alias:早咖"})),
                                 tool_message((SALES, {"day": "2026-06-07", "channel": "all", "product": "早咖",
                                                       "metrics": ["net_sales_qty"]})),
                                 finish("e1", narrative="当日早咖对应的经典美式净销量 8 件。"), self.publish()]
        with patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as reads:
            reply = agent.ask("2026-06-07 早咖卖了多少？")
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertEqual(reads.call_args.args[2], ("CF01",))
        reads.assert_called_once()
        first = json.loads(self.send.call_args_list[0].kwargs["messages"][0]["content"])
        self.assertTrue(all(item["kind"] != "alias" for item in first["catalog"]["asset_catalog"]))
        wire = [request.kwargs["messages"] for request in self.send.call_args_list]
        self.assertNotIn("另一条个人别名", json.dumps(wire, ensure_ascii=False))
        asset = latest_receipt(wire[1])["asset"]
        self.assertEqual((asset["asset_id"], asset["kind"], asset["details"]),
                         ("alias:早咖", "alias", {"target": "CF01", "target_type": "sku"}))
        selected = latest_receipt(wire[2])["report"]["source_selection"]["assets"]
        self.assertIn(asset_ref(asset), selected)
        self.assertIn(f"个人词典#早咖@{asset['revision'][:12]}", reply.text)
        strangers = RequestTools("查看别名", 2027, data, Mock())
        with self.assertRaisesRegex(ValueError, "未找到该别名"):
            strangers.invoke(GET_ASSET, {"asset_id": "alias:早咖"})

    def test_changed_alias_invalidates_monthly_receipt_but_preserves_canonical_scope(self):
        data = self.data()
        agent = Agent(None, data)
        agent.set_alias("早餐", "A01")
        tools = RequestTools("六月早餐卖了多少？", 2026, data, lambda intent: agent.query_for_resume(intent, None),
                             aliases=agent.aliases)
        result = tools.invoke(MONTHLY, {"kind": "actuals", "product": "早餐", "period": "2026-06"})
        receipt = tools.state.evidence[result["evidence_id"]]
        first_alias = tools.invoke(GET_ASSET, {"asset_id": "alias:早餐"})["asset"]
        self.assertIn(asset_ref(first_alias), result["report"]["source_selection"]["assets"])
        self.assertEqual(receipt.continuation.product, "A01")
        agent.set_alias("早餐", "CF01")
        second_alias = tools.invoke(GET_ASSET, {"asset_id": "alias:早餐"})["asset"]
        self.assertNotEqual(first_alias["revision"], second_alias["revision"])
        with self.assertRaisesRegex(ValueError, "元数据已变更"):
            tools.validate_evidence({result["evidence_id"]: receipt})
        self.assertEqual(receipt.continuation.product, "A01")

    def test_alternate_root_supplies_metric_meaning_and_rule_text(self):
        root = Path(self.enterContext(TemporaryDirectory())) / "data"
        copytree(DEFAULT_DATA, root)
        rules = root / "rules" / "sales.json"
        sales = json.loads(rules.read_text(encoding="utf-8"))
        sales.update(version="test", goal="不同数据根的销售口径")
        sales["requirements"].append("以本数据根的指标为准。")
        rules.write_text(json.dumps(sales, ensure_ascii=False), encoding="utf-8")
        metrics = root / "semantics" / "metrics.csv"
        metrics.write_text(metrics.read_text(encoding="utf-8").replace("net_sales_qty,净销量", "fixture_units,净销量"),
                           encoding="utf-8")
        data = self.data(root)
        tools = RequestTools("查本期净销量", 2026, data, Mock(), support=Mock())
        self.assertIn({"id": "sales", "scope": sales["goal"]}, tools.rule_catalog())
        tools.invoke(ROUTE, {"intent": "sales"})
        selected_id = "metric:fixture_units"
        with self.assertRaisesRegex(ValueError, "未开放业务元数据"):
            tools.invoke(GET_ASSET, {"asset_id": selected_id})
        self.assertEqual(tools.invoke(BUSINESS_RULE, {"rule_id": "sales"})["rule"], sales)
        self.assertEqual(tools.invoke(GET_ASSET, {"asset_id": selected_id})["asset"]["details"]["unit"], "件")
        for unknown in ("metric:net_sales_qty", "rule:waybill", "../../data/facts/waybills.csv"):
            with self.subTest(unknown=unknown), self.assertRaisesRegex(ValueError, "未找到"):
                tools.invoke(GET_ASSET, {"asset_id": unknown})
        self.assertFalse(tools.state.evidence)
        gateway = Gateway("test-model", self.client)
        self.send.side_effect = [tool_message((GET_ASSET, {"asset_id": selected_id})),
                                 tool_message((GET_ASSET, {"asset_id": "metric:net_sales"})),
                                 tool_message((SALES, {"day": "2026-06-07", "channel": "all", "product": "CF01",
                                                       "metrics": ["fixture_units"]})),
                                 finish("e1", narrative="当日经典美式净销量 8 件。"), self.publish()]
        reply = Agent(gateway, data).ask("2026-06-07 经典美式净销量是多少？")
        payload = json.loads(self.send.call_args_list[0].kwargs["messages"][0]["content"])
        directory = {row["asset_id"]: row for row in payload["catalog"]["asset_catalog"]}
        self.assertEqual(directory[selected_id], {"asset_id": selected_id, "kind": "metric", "name": "净销量", "aliases": ["销量"]})
        self.assertIn("table:daily_sales", directory)
        self.assertNotIn("metric_catalog", payload["catalog"])
        self.assertNotIn("无法确认变化原因", json.dumps(payload["catalog"], ensure_ascii=False))
        self.assertIn("无法确认变化原因", data.get_asset("analysis:why")["details"]["limits"])
        observed = latest_receipt(self.send.call_args_list[1].kwargs["messages"])
        metric = observed["asset"]
        self.assertEqual((metric["name"], metric["details"]["measure"], metric["details"]["unit"]), ("净销量", "net_sales_qty", "件"))
        self.assertEqual(payload["business_rule"], sales)
        audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(audit["evidence"]["e1"]["source_selection"]["assets"],
                         [asset_ref(data.get_asset("source:daily_sales")), asset_ref(metric)])
        self.assertIn(f"data/semantics/metrics.csv#fixture_units@{metric['revision'][:12]}", reply.text)
        self.assertNotIn("#net_sales", reply.text)
        self.assertEqual(reply.status, "complete", reply.text)

    def test_campaign_reads_two_metrics_and_calendar_in_the_same_model_turn(self):
        data = self.data()
        gateway = Gateway("test-model", self.client, support=Mock(), today=lambda: date(2027, 1, 1))
        question = "2026年秋奶活动期间，外卖卖了多少？"
        batch = tool_message((GET_ASSET, {"asset_id": "metric:net_sales_qty"}),
                             (GET_ASSET, {"asset_id": "metric:net_sales"}),
                             (WINDOW, {"kind": "campaign", "event": "秋奶", "year": 2026}))

        def query_sales(**request):
            blocks = request["messages"][-1]["content"]
            self.assertTrue(all(not item["is_error"] for item in blocks))
            by_id = {item["tool_use_id"]: json.loads(item["content"]) for item in blocks}
            net_sales_qty, revenue, window = (by_id[call.id] for call in batch.content)
            self.assertEqual(net_sales_qty["asset"]["asset_id"], "metric:net_sales_qty")
            self.assertEqual(revenue["asset"]["asset_id"], "metric:net_sales")
            self.assertEqual(window["current"][1:], ["2026-08-07", "2026-08-09"])
            return tool_message((SALES, {"window_id": window["window_id"], "channel": "delivery",
                                          "metrics": ["net_sales_qty", "net_sales"]}))

        def report(**request):
            result = latest_receipt(request["messages"])
            sales = result["report"]["sales"]
            self.assertEqual(sales["channel"], "delivery")
            self.assertCountEqual(sales["skus"], data.products)
            self.assertEqual([metric["integer"] for metric in sales["current"]], [42, 106000])
            return finish(result["evidence_id"], narrative="秋奶活动期间，外卖净销量 42 件，净销售额 1,060.00 元。")

        script = iter([tool_message((ROUTE, {"intent": "sales"})), tool_message((BUSINESS_RULE, {"rule_id": "sales"})),
                       tool_message((PLAN, {"steps": [{"tools": [GET_ASSET, WINDOW], "action": "核对口径与活动日期。"},
                                                       {"tools": [SALES], "action": "汇总外卖实绩。"}]})),
                       batch, query_sales, report, self.publish()])

        def respond(**request):
            message = next(script)
            return message(**request) if callable(message) else message

        agent = Agent(gateway, data)
        agent.on_tool_round = Mock()
        self.send.side_effect = respond
        with patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as reads:
            reply = agent.ask(question)
        self.assertEqual(reply.status, "complete", reply.text)
        reads.assert_called_once()
        audited = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(set(audited["evidence"]), {"e1"})
        self.assertTrue(any(len(call.args[1]) == 3 and not call.args[2] for call in agent.on_tool_round.call_args_list))

    def test_invalid_batches_do_not_read_sales_and_feedback_keeps_each_call_id(self):
        data = self.data()
        gateway = Gateway("test-model", self.client)
        args = {"day": "2026-06-07", "channel": "delivery", "metrics": ["net_sales_qty"]}
        batches = [tool_message((SALES, args), (SALES, args)),
                   tool_message((GET_ASSET, {"asset_id": "metric:net_sales_qty"}), (SALES, args))]
        for batch, reason in zip(batches, ("每批只能调用一次", "有依赖的工具须等待前置结果")):
            with self.subTest(reason=reason):
                self.send.reset_mock()
                self.send.side_effect = [batch, tool_message((SALES, args)), finish("e1"), self.publish()]
                with patch.object(data, "daily_by_channel", wraps=data.daily_by_channel) as reads:
                    reply = Agent(gateway, data).ask("2026-06-07 外卖净销量多少？")
                self.assertEqual(reply.status, "complete", reply.text)
                reads.assert_called_once()
                feedback = self.send.call_args_list[1].kwargs["messages"][-1]["content"]
                self.assertCountEqual([item["tool_use_id"] for item in feedback], [call.id for call in batch.content])
                self.assertTrue(all(item["is_error"] and reason in item["content"] for item in feedback))

    def test_daily_approval_pins_metric_revision_even_when_source_id_is_unchanged(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        root = directory / "data"
        copytree(DEFAULT_DATA, root)
        original = self.data(root)
        store = SessionStore(directory / "sessions.sqlite3")
        self.addCleanup(store.close)
        gateway = Gateway("test-model", self.client)
        gateway.sessions, gateway.session_id, gateway.requires_approval = store, "metric-revision", True
        self.send.return_value = tool_message((SALES, {"day": "2026-06-07", "channel": "all", "metrics": ["net_sales_qty"]}))
        pending = Agent(gateway, original).ask("2026-06-07 净销量多少？")
        self.assertEqual(pending.status, "awaiting_approval", pending.text)
        revision = original.get_asset("metric:net_sales_qty")["revision"]
        self.assertIn(revision, pending.text)

        metrics = root / "semantics" / "metrics.csv"
        contents = metrics.read_text(encoding="utf-8")
        metrics.write_bytes(contents.replace("销量,net_sales_qty", " 销量 ,net_sales_qty", 1).replace("\n", "\r\n").encode())
        self.assertEqual(self.data(root).get_asset("metric:net_sales_qty")["revision"], revision)
        metrics.write_text(contents.replace("不含取消订单", "不含作废订单", 1), encoding="utf-8")
        replacement = self.data(root)
        self.assertNotEqual(replacement.get_asset("metric:net_sales_qty")["revision"], revision)
        self.assertEqual(replacement.get_asset("source:daily_sales"), original.get_asset("source:daily_sales"))
        with patch.object(replacement, "daily_by_channel") as reads:
            reply = session_command(Agent(gateway, replacement), gateway, "/approve")
        reads.assert_not_called()
        self.send.assert_called_once()
        self.assertIn("原审批不再有效", reply.text)

    def test_missing_channel_is_rejected_before_the_model_corrects_it(self):
        data = self.data()
        gateway = Gateway("test-model", self.client)
        args = {"day": "2026-06-07", "product": "CF01", "metrics": ["net_sales_qty"]}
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
