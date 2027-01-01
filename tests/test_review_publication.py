"""Offline regression tests at the graph's publication and replay boundaries."""
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent import Agent
from agent_tools import BUSINESS_RULE, FINISH, MONTHLY, PLAN, ROUTE, WAYBILL
from data_tool.sales import BusinessData
from gateway import Gateway
from rag_tool.knowledge import SupportKnowledge
from session import SessionStore
from tests.test_agent import FixtureNeuralSearch, finish, text_message, tool_message
from data_tool.waybills import read_waybills


APPROVE = tool_message(("review_report", {
    "approved": True, "scope_matches": True, "answer_complete": True, "issue": "",
}))
REJECT = tool_message(("review_report", {
    "approved": False, "scope_matches": False, "answer_complete": False, "issue": "应先查询销售记录。",
}))
MONTH = tool_message((MONTHLY, {"kind": "actuals", "product": "A01", "period": "2026-06"}))
PLAN_MONTH = tool_message((PLAN, {"steps": [{"action": "查询月度销售。", "tools": [MONTHLY]}]}))


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)
        self.client = Mock()
        self.send = self.client.with_options.return_value.messages.create

    def gateway(self, *, support=False, session=False):
        kb = SupportKnowledge(models=FixtureNeuralSearch()) if support else None
        if kb is not None:
            self.addCleanup(kb.db.close)
        gateway = Gateway("test-model", self.client, today=lambda: date(2026, 12, 30),
                          support=kb, customer="customer-alice" if support else None)
        if session:
            directory = Path(self.enterContext(TemporaryDirectory()))
            gateway.sessions = SessionStore(directory / "sessions.sqlite3")
            gateway.session_id = "publication"
            self.addCleanup(gateway.sessions.close)
        return gateway

    def model_wire(self, index):
        return self.send.call_args_list[index].kwargs["messages"]

    def saved_messages(self, gateway):
        return gateway.sessions.get(gateway.session_id).checkpoint["channel_values"]["messages"]

    def test_direct_repair_reopens_routed_general_with_clean_model_wire(self):
        agent = Agent(self.gateway(support=True), self.data)
        rejected = "有 74123 件这个未经查证的数字。"
        self.send.side_effect = [tool_message((ROUTE, {"intent": "general"})), text_message(rejected), REJECT,
                                 tool_message((ROUTE, {"intent": "sales"})),
                                 tool_message((BUSINESS_RULE, {"rule_id": "sales"})), PLAN_MONTH, MONTH,
                                 finish("e1", narrative="六月净销量为 16 件。"), APPROVE]
        actual = agent.ask("A01 六月净销量多少？")
        self.assertEqual(actual.status, "complete", actual.text)
        self.assertIn("16 件", actual.text)
        repair = self.send.call_args_list[3].kwargs
        self.assertEqual({tool["name"] for tool in repair["tools"]}, {ROUTE})
        replay = json.dumps(repair["messages"], ensure_ascii=False)
        self.assertNotIn(rejected, replay)
        self.assertIn("应先查询销售记录", replay)
        self.assertEqual(agent.previous.period, "2026-06")

    def test_direct_repair_is_bounded_and_draft_is_absent_next_turn(self):
        gateway = self.gateway(session=True)
        agent = Agent(gateway, self.data)
        first, second = "这份未经核对的第一稿。", "这份未经核对的第二稿。"
        self.send.side_effect = [text_message(first), REJECT, text_message(second), REJECT,
                                 text_message("你好，可以帮你。"), APPROVE]
        reply = agent.ask("A01 六月净销量多少？")
        self.assertEqual(reply.status, "needs_input", reply.text)
        self.assertEqual(self.send.call_count, 4)
        self.assertNotIn(first, json.dumps(self.model_wire(2), ensure_ascii=False))
        self.assertIsNone(agent.previous)
        self.assertEqual(agent.ask("你好").status, "complete")
        replay = json.dumps(self.model_wire(4), ensure_ascii=False)
        self.assertNotIn(first, replay)
        self.assertNotIn(second, replay)
        self.assertNotIn("应先查询销售记录", replay)
        self.assertIn(first, [message.text for message in self.saved_messages(gateway) if message.type == "ai"])

    def test_finish_trace_redacts_both_validation_failure_and_executed_draft(self):
        gateway = self.gateway(session=True)
        agent = Agent(gateway, self.data)
        trace = Mock()
        rejected, approved = "未执行的候选正文。", "已审核的候选正文。"
        self.send.side_effect = [finish("e1", narrative=rejected), MONTH,
                                 finish("e1", narrative=approved), APPROVE]
        reply = gateway.run("A01 六月净销量多少？", None, lambda action: agent.query_for_resume(action, None),
                            data=self.data, trace_tools=trace)
        self.assertIn(approved, reply.text)
        finish_traces = [(actions[FINISH], invalid) for _, actions, invalid in (call.args for call in trace.call_args_list)
                         if FINISH in actions]
        self.assertEqual(finish_traces, [({"evidence_ids": ["e1"]}, True), ({"evidence_ids": ["e1"]}, False)])
        replay = [block for message in self.model_wire(1) if isinstance(message["content"], list)
                  for block in message["content"]]
        tool_use = next(block for block in replay if block["type"] == "tool_use")
        tool_result = next(block for block in replay if block["type"] == "tool_result")
        self.assertEqual(tool_use["id"], tool_result["tool_use_id"])
        self.assertNotIn(rejected, json.dumps(replay, ensure_ascii=False))
        drafts = [call["args"]["narrative"] for message in self.saved_messages(gateway) if message.type == "ai"
                  for call in message.tool_calls if call["name"] == FINISH]
        self.assertEqual(drafts, [rejected, approved])

    def test_budget_stop_does_not_commit_or_render_unreviewed_receipt(self):
        gateway = self.gateway(session=True)
        agent = Agent(gateway, self.data)
        self.send.side_effect = [MONTH]
        with patch("gateway.MAX_ROUNDS", 1):
            reply = agent.ask("A01 六月净销量多少？")
        self.assertEqual(reply.status, "budget_exhausted", reply.text)
        self.assertNotIn("净销量 16 件", reply.text)
        self.assertIsNone(agent.previous)
        self.assertIsNone(SessionStore.previous(gateway.sessions.get(gateway.session_id)))

    def test_negative_scope_verdict_revokes_fallback_at_token_limit(self):
        gateway = self.gateway()
        gateway.model_token_limit = 10
        scope_only = tool_message(("review_report", {
            "approved": False, "scope_matches": True, "answer_complete": False, "issue": "正文需要重写。",
        }))
        self.send.side_effect = [MONTH, finish("e1"), scope_only, finish("e1"), REJECT]
        reply = Agent(gateway, self.data).ask("A01 六月净销量多少？")
        self.assertEqual(reply.status, "budget_exhausted", reply.text)
        self.assertNotIn("净销量 16 件", reply.text)

    def test_previous_turn_waybill_receipt_is_not_replayed_even_with_valid_provenance(self):
        gateway = self.gateway(support=True, session=True)
        agent = Agent(gateway, self.data)
        waybill = "WB-1003"
        self.send.side_effect = [
            tool_message((ROUTE, {"intent": "waybill", "waybill_number": waybill})),
            tool_message((BUSINESS_RULE, {"rule_id": "waybill"})),
            tool_message((PLAN, {"steps": [{"action": "核实运单记录。", "tools": [WAYBILL]}]})),
            tool_message((WAYBILL, {"number": waybill})), finish("e1", narrative="已查到该运单。"), APPROVE,
            tool_message((ROUTE, {"intent": "general"})), text_message("你好。"), APPROVE,
        ]
        self.assertEqual(agent.ask(f"查一下 {waybill}").status, "complete")
        self.assertEqual(agent.ask("你好").status, "complete")
        replay = [block for message in self.model_wire(6) if isinstance(message["content"], list)
                  for block in message["content"]]
        lookup = next(block for block in replay if block.get("name") == WAYBILL)
        receipt = next(block for block in replay if block.get("tool_use_id") == lookup["id"])
        self.assertTrue(receipt["is_error"])
        self.assertNotIn(waybill, json.dumps([lookup, receipt], ensure_ascii=False))
        self.assertNotIn("已查到该运单。", json.dumps(replay, ensure_ascii=False))
        raw = next(message for message in self.saved_messages(gateway) if message.type == "tool" and message.name == WAYBILL)
        self.assertIn(waybill, raw.content)
        self.assertEqual(raw.tool_call_id, lookup["id"])

    def test_changed_waybill_is_redacted_mid_turn_and_new_receipt_can_be_published(self):
        gateway = self.gateway(support=True)
        agent = Agent(gateway, self.data)
        waybill = "WB-1003"
        records = read_waybills(gateway.support.root)
        old_status = records[waybill].status
        script = iter([
            tool_message((ROUTE, {"intent": "waybill", "waybill_number": waybill})),
            tool_message((BUSINESS_RULE, {"rule_id": "waybill"})),
            tool_message((PLAN, {"steps": [{"action": "核实运单记录。", "tools": [WAYBILL]}]})),
            tool_message((WAYBILL, {"number": waybill})), text_message("证据仍需核查。"),
            tool_message((WAYBILL, {"number": waybill})), finish("e2", narrative="已完成重新核实。"), APPROVE,
        ])

        def respond(**kwargs):
            if self.send.call_count == 5:
                self.assertIn(old_status, json.dumps(kwargs["messages"], ensure_ascii=False))
                records[waybill] = records[waybill].model_copy(update={"status": "已更新的扫描记录"})
            if self.send.call_count in (6, 7):
                self.assertNotIn(old_status, json.dumps(kwargs["messages"], ensure_ascii=False))
            return next(script)

        self.send.side_effect = respond
        with patch("agent_tools.read_waybills", return_value=records):
            reply = agent.ask(f"查一下 {waybill}")
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertIn("已更新的扫描记录", reply.text)
        self.assertNotIn(old_status, reply.text)
