"""Regression tests for the evidence, review, and publication boundary."""
from contextlib import redirect_stdout
from datetime import date
from io import StringIO
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent import Agent, ModelBudgetExceeded, build_report
from agent_tools import (BUSINESS_RULE, CASE_CHECK, FINISH, GET_ASSET, MONTHLY, PLAN, ROUTE, SUPPORT_SEARCH, WAYBILL,
                         WIKI_INDEX, WIKI_LOOKUP, RequestTools)
from data_tool.sales import BusinessData
from gateway import Gateway
from main import main, parse_sales, session_command
from rag_tool.knowledge import ROOT as SUPPORT_ROOT, SupportKnowledge
from session import SessionStore
from tests.test_agent import FixtureNeuralSearch, copy_waybill_fixture, edit_waybill_fixture, finish, text_message, tool_message
from wiki_tool import PolicyWiki


TODAY = date(2026, 12, 30)
MONTHLY_ARGS = {"kind": "actuals", "product": "CF01", "period": "2026-06", "metrics": ["净销量"]}


def verdict(approved=True, **fields):
    return tool_message(("review_report", {"approved": approved, "scope_matches": True,
        "answer_complete": approved, "issue": "" if approved else "缺少事实依据，请查证。", **fields}))


def plan(*names):
    return tool_message((PLAN, {"steps": [{"action": "取得依据。", "tools": [name]} for name in names]}))


class ReviewIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)
        self.client = Mock()
        self.send = self.client.with_options.return_value.messages.create

    def gateway(self, **kwargs):
        return Gateway("test-model", self.client, today=lambda: TODAY, **kwargs)

    def support(self, root=SUPPORT_ROOT):
        knowledge = SupportKnowledge(root=root, models=FixtureNeuralSearch())
        self.addCleanup(knowledge.close)
        return knowledge

    def test_actual_cli_and_trace_never_print_rejected_draft_or_unconfirmed_sales(self):
        draft = "未经核验即声称：已经赔付 128 元。"
        rejected_scope = verdict(False, scope_matches=False, scope_conflicts=[{
            "evidence_id": "e1", "requested_scope": "单日", "queried_scope": "整月",
        }])
        self.send.side_effect = [
            tool_message((ROUTE, {"intent": "sales"})), tool_message((BUSINESS_RULE, {"rule_id": "sales"})),
            plan(MONTHLY), tool_message((MONTHLY, MONTHLY_ARGS)), finish("e1", narrative=draft), rejected_scope,
            text_message("没有可发布的实绩。"), text_message("没有可发布的实绩。"),
        ]
        directory = Path(self.enterContext(TemporaryDirectory()))
        scope = lambda model, **kwargs: self.gateway(**kwargs)
        with (patch("main.Gateway", side_effect=scope),
              patch("sys.argv", ["main.py", "--session-db", str(directory / "session.sqlite3")]),
              patch("sys.stdin", StringIO("2026 年 6 月 7 日经典美式卖了多少？\n/trace\n/quit\n")),
              redirect_stdout(StringIO()) as output):
            main()
        text = output.getvalue()
        self.assertNotIn(draft, text)
        self.assertNotIn("249 件", text)
        self.assertIn("finish_report", text)
        self.assertIn("e1", text)

    def test_scope_never_reviewed_does_not_return_month_total_for_day_on_budget(self):
        gateway = self.gateway()
        self.send.side_effect = [tool_message((MONTHLY, MONTHLY_ARGS)), finish("e1")]
        with patch.object(gateway, "_review_report", side_effect=ModelBudgetExceeded("没有审核预算。")):
            reply = Agent(gateway, self.data).ask("2026 年 6 月 7 日经典美式卖了多少？")
        self.assertEqual(reply.status, "budget_exhausted", reply.text)
        self.assertNotIn("249", reply.text)

    def test_direct_repair_can_use_tools_and_only_published_scope_is_inherited(self):
        rejected = "经典美式六月份卖了 999 件。"
        self.send.side_effect = [
            text_message(rejected), verdict(False), tool_message((MONTHLY, {**MONTHLY_ARGS, "store": "E1"})),
            finish("e1", narrative="已核对 E1 门店六月实绩。"), verdict(),
            tool_message((MONTHLY, {**MONTHLY_ARGS, "period": "2026-05"})),
            finish("e1", narrative="所有门店五月销量。"),
            verdict(False, scope_matches=False, scope_conflicts=[{
                "evidence_id": "e1", "requested_scope": "E1", "queried_scope": "所有门店",
            }]), text_message("尚不能回答。"), text_message("尚不能回答。"),
        ]
        agent = Agent(self.gateway(), self.data)
        first = agent.ask("2026 年 6 月 E1 门店的经典美式卖了多少？")
        self.assertEqual(first.status, "complete", first.text)
        self.assertNotIn(rejected, json.dumps(self.send.call_args_list[2].kwargs["messages"], ensure_ascii=False))
        self.assertEqual(agent.previous.store, "E1")
        second = agent.ask("那 5 月呢？")
        self.assertEqual(second.status, "needs_input", second.text)
        audit = json.loads(self.send.call_args_list[7].kwargs["messages"][0]["content"])
        self.assertEqual(audit["previous_query"]["store"], "E1")
        self.assertIsNone(audit["evidence"]["e1"]["sales"]["store"])
        self.assertIsNone(agent.previous)

    def test_rejected_direct_draft_is_not_sent_in_a_new_checkpointed_turn(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        store = SessionStore(directory / "session.sqlite3")
        self.addCleanup(store.close)
        gateway = self.gateway(support=self.support(), policy_wiki=PolicyWiki(), customer="customer-alice")
        gateway.sessions, gateway.session_id = store, "test-drafts"
        wrong = "未经查询的销量为 999 件。"
        self.send.side_effect = [
            tool_message((ROUTE, {"intent": "general"})), text_message(wrong), verdict(False),
            text_message("这又是另一份未发布的草稿。"), verdict(False),
            tool_message((ROUTE, {"intent": "clarify"})), text_message("请确认想比较的商品。"), verdict(),
        ]
        agent = Agent(gateway, self.data)
        self.assertEqual(agent.ask("美式卖了多少？").status, "needs_input")
        self.assertEqual(agent.ask("那跟拿铁比呢？").status, "needs_input")
        next_messages = json.dumps(self.send.call_args_list[5].kwargs["messages"], ensure_ascii=False)
        self.assertNotIn(wrong, next_messages)
        self.assertNotIn("另一份未发布的草稿", next_messages)

    def test_monthly_cache_reselects_evidence_instead_of_forcing_a_wrong_scope(self):
        tools = RequestTools("查 E1 美式六月销量。", TODAY.year, self.data,
                             lambda intent: build_report(self.data, intent, {}), today=TODAY)
        narrow = tools.invoke(MONTHLY, {**MONTHLY_ARGS, "store": "E1"})["evidence_id"]
        wide = tools.invoke(MONTHLY, MONTHLY_ARGS)["evidence_id"]
        again = tools.invoke(MONTHLY, {**MONTHLY_ARGS, "store": "E1"})["evidence_id"]
        self.assertNotEqual(narrow, wide)
        self.assertEqual(again, narrow)
        draft = tools.invoke(FINISH, {"evidence_ids": [narrow], "narrative": "仅报告 E1 门店。"})
        self.assertEqual(set(draft.evidence), {narrow})
        self.assertEqual(draft.evidence[narrow].sales.store, "E1")

    def test_help_recovery_reports_missing_rule_and_plan_without_changing_route(self):
        class UploadRanker(FixtureNeuralSearch):
            @staticmethod
            def rerank(query, passages):
                return [0.9 if "售后材料上传步骤" in passage else 0.01 for passage in passages]

        knowledge = SupportKnowledge(models=UploadRanker())
        self.addCleanup(knowledge.close)
        gateway = self.gateway(support=knowledge, customer="customer-alice")
        route = tool_message((ROUTE, {"intent": "support_info",
            "knowledge_targets": [{"kind": "help", "as_of": str(TODAY)}]}))
        self.send.side_effect = [
            route, text_message("先在页面找附件按钮。"), route,
            tool_message((BUSINESS_RULE, {"rule_id": "support_info"})), text_message("在这里直接上传。"),
            tool_message((GET_ASSET, {"asset_id": "ontology:support"}), (GET_ASSET, {"asset_id": "support:help"})),
            plan(SUPPORT_SEARCH),
            tool_message((SUPPORT_SEARCH, {"collection": "help", "queries": ["售后材料上传"]})),
            finish("e1", narrative="在帮助入口选售后材料、运单和问题类型，到经身份验证的页面上传照片或凭证。"), verdict(),
        ]
        with patch.object(knowledge, "search_many", wraps=knowledge.search_many) as search:
            reply = Agent(gateway, self.data).ask("售后申请里，照片和凭证怎么上传？")
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertIn("help.md#help-claim", reply.text)
        self.assertNotIn("附件按钮", reply.text)
        self.assertNotIn("已读索引", reply.text)
        self.assertNotIn("上传后保留受理编号", reply.text)
        audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])
        page, = audit["evidence"]["e1"]["retrieval"]["section_pages"]
        self.assertEqual(audit["ontology"]["asset_id"], "ontology:support")
        self.assertTrue(any("上传后保留受理编号" in chunk["text"] for chunk in page["chunks"]))
        search.assert_called_once()
        routed = json.loads(self.send.call_args_list[1].kwargs["messages"][-1]["content"][0]["content"])
        self.assertEqual(routed["pending_prerequisite"]["tool"], BUSINESS_RULE)
        feedback = self.send.call_args_list[2].kwargs["messages"][-1]["content"]
        self.assertIn(BUSINESS_RULE, feedback)
        self.assertIn("rule_id 为 support_info", feedback)
        duplicate = json.loads(self.send.call_args_list[3].kwargs["messages"][-1]["content"][0]["content"])
        self.assertEqual(duplicate["status"], "not_executed")
        self.assertIn(BUSINESS_RULE, duplicate["reason"])
        self.assertIn(PLAN, self.send.call_args_list[5].kwargs["messages"][-1]["content"])
        metadata = [json.loads(block["content"]) for block in self.send.call_args_list[6].kwargs["messages"][-1]["content"]]
        self.assertCountEqual([item["asset"]["asset_id"] for item in metadata], ["ontology:support", "support:help"])
        self.assertTrue(all("evidence_id" not in item for item in metadata))
        self.assertNotIn("support_assets.csv", reply.text)

    def test_drifted_help_receipt_is_not_replayed_before_next_model_turn(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        root = copytree(SUPPORT_ROOT, directory / "support")
        knowledge = self.support(root)
        path = root / "help.md"
        original = path.read_text(encoding="utf-8")
        search = knowledge.search_many
        script = [tool_message((ROUTE, {"intent": "support_info", "knowledge_scope": "help", "policy_dates": []})),
                  tool_message((BUSINESS_RULE, {"rule_id": "support_info"})), plan(SUPPORT_SEARCH),
                  tool_message((SUPPORT_SEARCH, {"collection": "help", "queries": ["地址写错改地址"]}))]
        stale_text = []

        def change_after_read(*args, **kwargs):
            receipt = search(*args, **kwargs)
            stale_text.append(receipt["section_pages"][0]["chunks"][0]["text"])
            path.write_text(original + "\n仅用于本地回归的变更。\n", encoding="utf-8")
            return receipt

        def respond(**request):
            if self.send.call_count <= len(script):
                return script[self.send.call_count - 1]
            self.assertNotIn(stale_text[0], json.dumps(request["messages"], ensure_ascii=False))
            return text_message("资料需重新检索。")

        self.send.side_effect = respond
        gateway = self.gateway(support=knowledge, customer="customer-alice")
        with patch.object(knowledge, "search_many", side_effect=change_after_read):
            reply = Agent(gateway, self.data).ask("寄递地址写错在哪里看变更指引？")
        self.assertTrue(stale_text)
        self.assertNotIn(stale_text[0], reply.text)

    def test_ready_cannot_publish_without_independent_policy_coverage(self):
        gateway = self.gateway(support=self.support(), policy_wiki=PolicyWiki(), customer="customer-alice")
        only_sender_consent = {
            "waybill_evidence": "e1", "policy_evidence_ids": ["e3"],
            "conditions": [{"check": "consent", "policy_evidence_id": "e3", "quote": "已确认寄件方同意"}],
            "assessments": [{"check": "consent", "decision": "met", "reason": "有寄件方同意凭证。"}],
        }
        wrong = "已经满足改址资格。"
        draft = finish("e1", "e3", "e4", narrative={"finding": wrong})
        self.send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})),
            plan(WAYBILL, WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK),
            tool_message((WAYBILL, {"number": "WB-1003"})), tool_message((WIKI_INDEX, {})),
            tool_message((WIKI_LOOKUP, {"wiki_id": "address_change"})), tool_message((CASE_CHECK, only_sender_consent)),
            draft, verdict(policy_coverage_complete=False), draft, verdict(),
        ]
        reply = Agent(gateway, self.data).ask("WB-1003 能改址吗？")
        self.assertNotIn(wrong, reply.text)
        self.assertNotEqual(reply.status, "complete")
        audit = json.loads(self.send.call_args_list[7].kwargs["messages"][0]["content"])["evidence"]
        self.assertEqual(audit["e1"]["case_facts"]["stage"], "in_transit")
        self.assertIn("运单一旦发出即拒绝改址", "\n".join(section["text"] for section in audit["e3"]["wiki_policy"]["sections"]))
        feedback = self.send.call_args_list[8].kwargs["messages"][-1]["content"][0]["content"]
        self.assertIn("条件覆盖审核", feedback)

    def test_revoked_waybill_cannot_be_replayed_from_saved_session(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        root = copy_waybill_fixture(directory / "facts")
        store = SessionStore(directory / "session.sqlite3")
        self.addCleanup(store.close)
        gateway = self.gateway(support=self.support(), customer="customer-alice", waybill_root=root)
        gateway.sessions, gateway.session_id = store, "owner-change"
        self.send.side_effect = [
            tool_message((ROUTE, {"intent": "waybill", "waybill_number": "WB-1003"})),
            tool_message((BUSINESS_RULE, {"rule_id": "waybill"})), plan(WAYBILL),
            tool_message((WAYBILL, {"number": "WB-1003"})),
            finish("e1", narrative="本票显示包装破损。"), verdict(),
        ]
        agent = Agent(gateway, self.data)
        self.assertEqual(agent.ask("查 WB-1003 的物流。 ").status, "complete")
        with edit_waybill_fixture(root) as rows:
            next(item for item in rows if item["id"] == "WB-1003")["owner"] = "customer-bob"
        for command in ("/trace", "/resume"):
            with self.subTest(command=command), redirect_stdout(StringIO()) as output:
                reply = session_command(agent, gateway, command)
                self.assertEqual(reply.status, "needs_input")
                self.assertIn("权限", reply.text)
                self.assertNotIn("WB-1003", reply.text + output.getvalue())

    def test_offline_cause_analysis_reports_partial_not_verified_cause(self):
        reply = Agent(None, self.data).submit(parse_sales("晨光拿铁 2026-06 对比=环比 分析=原因"))
        self.assertEqual(reply.status, "partial", reply.text)
        self.assertIn("原因", reply.text)
