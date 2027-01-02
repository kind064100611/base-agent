"""ReAct integration against the released policy Wiki, with a scripted model."""
from datetime import date
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent import Agent
from agent_tools import (BUSINESS_RULE, CASE_CHECK, FINISH, GET_ASSET, PLAN, ROUTE, SECTION_READ, SUPPORT_SEARCH, WAYBILL,
                         WIKI_INDEX, WIKI_LOOKUP, RequestTools)
from data_tool.layout import DEFAULT_POLICY_ROOT
from data_tool.sales import BusinessData
from gateway import Gateway
from main import session_command
from rag_tool.knowledge import SupportKnowledge
from session import SessionStore
from tests.test_agent import FixtureNeuralSearch, finish, latest_receipt, text_message, tool_message
from wiki_tool import PolicyWiki


TODAY = date(2026, 12, 30)
OLD = "2026-05-19"
AUDIT = tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))
CASE_AUDIT = tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True,
                                             "policy_coverage_complete": True, "issue": ""}))
INFO_PLAN = tool_message((PLAN, {"steps": [
    {"tools": [WIKI_INDEX], "action": "查看指定日期的政策目录。"},
    {"tools": [WIKI_LOOKUP], "action": "读取适用词条的完整条款。"},
]}))


class WikiAgentTests(unittest.TestCase):
    def setUp(self):
        self.data = BusinessData()
        self.kb = SupportKnowledge(models=FixtureNeuralSearch())
        self.addCleanup(self.data.db.close)
        self.addCleanup(self.kb.db.close)
        self.wiki = PolicyWiki()
        self.client = Mock()
        self.send = self.client.with_options.return_value.messages.create

    def gateway(self):
        return Gateway("test-model", self.client, today=lambda: TODAY, support=self.kb,
                       customer="customer-alice", policy_wiki=self.wiki)

    def offered(self):
        return [{tool["name"] for tool in call.kwargs["tools"]} for call in self.send.call_args_list]

    def case_script(self, number="WB-1003", wiki_id="parcel_damage", assessments=None, narrative=None):
        if assessments is None:
            assessments = [
                {"check": "materials", "decision": "met", "reason": "货值及破损凭证均登记；当日条款不强制开箱录像。"},
                {"check": "declared_value", "decision": "met", "reason": "保价状态已核验，不能直接承诺全额赔偿。"},
            ]
        quotes = {
            "materials": "提交外包装及破损照片和价值凭证；开箱录像有则提供，并非必填。",
            "declared_value": "已保价也不能直接按保价金额承诺全额赔偿",
            "signed_dispute": "扫描已签收但收件人未确认、无确认记录或明确反馈未收到时，作为签收争议核查。",
            "recipient_confirmation": "签收扫描与收件人确认收货是两类记录，不能用扫描代替收件确认。",
            "delivery_proof": "先核对本票的收件确认和投递凭证，确认是否有本人接收、获授权代收或站点交付的依据",
        }
        return [
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": number})),
            tool_message((PLAN, {"steps": [
                {"tools": [WAYBILL], "action": "核实本票运单事实。"},
                {"tools": [WIKI_INDEX], "action": "按实际状态查看当天的政策目录。"},
                {"tools": [WIKI_LOOKUP], "action": "读取适用政策。"},
                {"tools": [CASE_CHECK], "action": "按条款核对事实和凭证。"},
            ]})),
            tool_message((WAYBILL, {"number": number})),
            tool_message((WIKI_INDEX, {})),
            tool_message((WIKI_LOOKUP, {"wiki_id": wiki_id})),
            tool_message((CASE_CHECK, {"waybill_evidence": "e1", "policy_evidence_ids": ["e3"], "assessments": assessments,
                                      "conditions": [{"check": row["check"], "policy_evidence_id": "e3",
                                                      "quote": quotes[row["check"]]} for row in assessments]})),
            finish("e1", "e3", "e4", narrative=narrative or {
                "finding": "已核对破损和货值凭证。", "conclusion_boundary": "未提交工单、赔付或执行变更。",
            }),
        ]

    def test_plan_and_waybill_before_whole_page_and_report_audit(self):
        gateway = self.gateway()
        temp = Path(self.enterContext(TemporaryDirectory()))
        gateway.sessions = SessionStore(temp / "wiki.sqlite3")
        gateway.session_id = "pilot"
        self.addCleanup(gateway.sessions.close)
        self.send.side_effect = [*self.case_script(), CASE_AUDIT]
        with patch.object(self.kb, "search_many", wraps=self.kb.search_many) as rag:
            agent = Agent(gateway, self.data)
            reply = agent.ask("请按现行条款核查 WB-1003 的包装破损理赔。")
        rag.assert_not_called()
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertIn("policy.md#damage-v2", reply.text)
        self.assertIn("未提交工单、赔付或执行变更", reply.text)
        self.assertNotIn("三十元", reply.text)
        offered = self.offered()
        self.assertEqual(offered[:3], [{ROUTE}, {PLAN, GET_ASSET}, {PLAN, GET_ASSET, WAYBILL, WIKI_INDEX}])
        self.assertIn(WIKI_INDEX, offered[3])
        self.assertNotIn(WIKI_LOOKUP, offered[3])
        self.assertIn(WIKI_LOOKUP, offered[4])
        self.assertNotIn(CASE_CHECK, offered[4])
        self.assertTrue(all({SUPPORT_SEARCH, SECTION_READ}.isdisjoint(names) for names in offered))
        page = json.loads(self.send.call_args_list[5].kwargs["messages"][-1]["content"][0]["content"])["report"]["wiki_policy"]
        original = "\n".join(section["text"] for section in page["sections"])
        self.assertIn("并非必填", original)
        self.assertIn("不能直接按保价金额承诺全额赔偿", original)
        self.assertNotIn("policy_original", json.loads(self.send.call_args_list[5].kwargs["messages"][-1]["content"][0]["content"])["report"])
        audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])["evidence"]
        self.assertEqual(audit["e3"]["wiki_policy"], page)
        self.assertEqual(audit["e4"]["case_check"]["policy_evidence_ids"], ["e3"])
        conditions = audit["e4"]["case_check"]["conditions"]
        self.assertEqual([row["check"] for row in conditions], ["materials", "declared_value"])
        for condition in conditions:
            self.assertEqual(condition["policy_evidence_id"], "e3")
            self.assertTrue(any(condition["quote"] in section["text"] for section in page["sections"]))
        trace = session_command(agent, gateway, "/trace")
        self.assertIn("lookup_wiki", trace.text)
        self.assertIn("parcel_damage.v2.md", trace.text)
        self.assertNotIn("并非必填", trace.text)
        gateway.policy_wiki = None
        self.assertIn("重新核验权限", session_command(agent, gateway, "/trace").text)

    def test_signed_dispute_plans_fact_check_and_reports_one_gap_with_sources(self):
        assessments = [
            {"check": "signed_dispute", "decision": "met", "reason": "应按签收争议核查。"},
            {"check": "recipient_confirmation", "decision": "missing", "reason": "物流有签收扫描，收件人未确认收货。"},
            {"check": "delivery_proof", "decision": "missing", "reason": "本票缺投递凭证，建议人工核对本人、代收或站点交付。"},
        ]
        finding = "运单 WB-1005 有签收扫描，应按签收争议核查。"
        merged = "收件人未确认收货，本票也缺少投递凭证；请人工核实实际交付对象和地点。"
        boundary = "目前不能据此认定违规、遗失或应赔。"
        self.send.side_effect = [*self.case_script("WB-1005", "signed_dispute", assessments, narrative={
            "finding": finding, "evidence_gap": merged, "conclusion_boundary": boundary,
        }), CASE_AUDIT]
        agent = Agent(self.gateway(), self.data)
        agent.on_model_plan = Mock()
        with patch.object(self.kb, "search_many", wraps=self.kb.search_many) as rag:
            result = agent.ask("我的快递WB-1005显示签收了, 但是我没看到货。")
        rag.assert_not_called()
        self.assertEqual(self.offered()[:3], [{ROUTE}, {PLAN, GET_ASSET}, {PLAN, GET_ASSET, WAYBILL, WIKI_INDEX}])
        agent.on_model_plan.assert_called_once()
        self.assertEqual(result.status, "partial", result.text)
        self.assertEqual(result.text.count("待核实："), 1)
        self.assertEqual(result.text.count(f"待核实：{merged}"), 1)
        self.assertEqual(result.text.count(f"结论边界：{boundary}"), 1)
        self.assertEqual(result.text.count(f"核查结果：{finding}"), 1)
        self.assertNotIn("符合或不适用：", result.text)
        self.assertNotIn("待补充：", result.text)
        self.assertEqual(result.text.count("policy.md#signed"), 1)
        self.assertEqual(result.text.count("waybills.csv#WB-1005"), 1)
        self.assertNotIn(assessments[2]["reason"], result.text)
        self.assertNotIn("已赔付", result.text)
        self.assertNotIn("已认定遗失", result.text)
        for call in self.send.call_args_list:
            system = call.kwargs["system"]
            for instruction in (WAYBILL, WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK, "签收争议", "赔付"):
                self.assertNotIn(instruction, system)
        audit = json.loads(self.send.call_args.kwargs["messages"][0]["content"])["evidence"]
        facts = audit["e1"]["case_facts"]
        self.assertEqual(facts["stage"], "delivered")
        self.assertIs(facts["recipient_confirmed"], False)
        self.assertIs(facts["proofs_present"]["delivery_proof"], False)
        self.assertEqual(audit["e3"]["wiki_policy"]["wiki_id"], "signed_dispute")
        self.assertEqual(audit["e4"]["case_check"]["assessments"], assessments)
        self.assertEqual(self.send.call_count, 8)

    def test_checked_case_report_requires_model_to_summarize_missing_evidence(self):
        steps = self.case_script("WB-1005", "signed_dispute", [
            {"check": "recipient_confirmation", "decision": "missing", "reason": "尚不能确认本人收到。"},
            {"check": "delivery_proof", "decision": "missing", "reason": "缺少投递凭证。"},
        ], narrative={"finding": "有签收扫描。", "evidence_gap": "尚不能确认本人收到，且缺少投递凭证。"})
        self.send.side_effect = [*steps[:-1], finish("e1", "e3", "e4", narrative={"finding": "有签收扫描。"}),
                                 steps[-1], CASE_AUDIT]
        reply = Agent(self.gateway(), self.data).ask("我的快递 WB-1005 显示签收但没有收到。")
        self.assertEqual(reply.status, "partial", reply.text)
        feedback = json.loads(self.send.call_args_list[7].kwargs["messages"][-1]["content"][0]["content"])
        self.assertEqual(feedback["status"], "not_executed")
        self.assertIn("evidence_gap", feedback["reason"])
        self.assertEqual(reply.text.count("待核实："), 1)

    def test_missing_wiki_still_allows_planned_fact_only_report(self):
        gateway = self.gateway()
        gateway.policy_wiki = None
        route, _, lookup, *_ = self.case_script("WB-1005", "signed_dispute")
        self.send.side_effect = [route, tool_message((PLAN, {"steps": [
            {"tools": [WAYBILL], "action": "只核实本票运单事实。"},
        ]})), lookup, finish("e1", "e2", narrative="本票记录缺少投递凭证，未核实适用政策，不判断责任或赔付。"), AUDIT]
        reply = Agent(gateway, self.data).ask("WB-1005 显示签收但是我没收到。")
        self.assertEqual(reply.status, "partial", reply.text)
        self.assertEqual(reply.text.split("\n\n")[0], "本票记录缺少投递凭证，未核实适用政策，不判断责任或赔付。")
        evidence = json.loads(self.send.call_args.kwargs["messages"][0]["content"])["evidence"]
        self.assertEqual(evidence["e1"]["knowledge_gap"], {"kind": "policy", "as_of": str(TODAY), "reason": "backend_unavailable"})
        self.assertEqual(evidence["e2"]["waybill_number"], "WB-1005")
        self.assertTrue(all({WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK}.isdisjoint(names) for names in self.offered()))

    def test_public_comparison_reads_both_versions_of_the_same_wiki_id(self):
        self.send.side_effect = [
            tool_message((ROUTE, {"intent": "support_info", "knowledge_scope": "policy", "policy_dates": [OLD, TODAY.isoformat()]})),
            tool_message((BUSINESS_RULE, {"rule_id": "support_info"})), INFO_PLAN,
            tool_message((WIKI_INDEX, {"target_date": OLD})),
            tool_message((WIKI_LOOKUP, {"wiki_id": "parcel_damage", "target_date": OLD})),
            tool_message((WIKI_INDEX, {"target_date": TODAY.isoformat()})),
            tool_message((WIKI_LOOKUP, {"wiki_id": "parcel_damage", "target_date": TODAY.isoformat()})),
            finish("e2", "e4", narrative="旧版要求开箱录像，当天规则不是必填。"), AUDIT,
        ]
        reply = Agent(self.gateway(), self.data).ask("2026-05-19 和 2026-12-30 的破损申报材料都要求录像吗？")
        self.assertEqual(reply.status, "complete", reply.text)
        self.assertIn("policy.md#damage-v1", reply.text)
        self.assertIn("policy.md#damage-v2", reply.text)
        evidence = json.loads(self.send.call_args.kwargs["messages"][0]["content"])["evidence"]
        self.assertEqual([(row["wiki_policy"]["as_of"], row["wiki_policy"]["version"]) for row in evidence.values()],
                         [(OLD, "v1"), (TODAY.isoformat(), "v2")])

    def test_no_covered_page_does_not_fall_back_to_policy_rag(self):
        self.send.side_effect = [
            tool_message((ROUTE, {"intent": "support_info", "knowledge_scope": "policy", "policy_dates": []})),
            tool_message((BUSINESS_RULE, {"rule_id": "support_info"})), INFO_PLAN,
            tool_message((WIKI_INDEX, {})),
            tool_message((SUPPORT_SEARCH, {"collection": "policy", "queries": ["国际航空锂电池运输赔付"]})),
            finish("e1", narrative="国际航空锂电池运输政策已核查，可以赔付。"),
            tool_message(("review_report", {"approved": False, "scope_matches": True, "answer_complete": False, "issue": "目录不能证明赔付。"})),
            finish("e1", narrative="未取得适用的政策 Wiki 词条，无法判断赔付。"), AUDIT,
        ]
        with patch.object(self.kb, "search_many", wraps=self.kb.search_many) as rag:
            reply = Agent(self.gateway(), self.data).ask("国际航空运输锂电池有哪些赔付政策？")
        rag.assert_not_called()
        self.assertEqual(reply.status, "insufficient_data", reply.text)
        self.assertIn("未取得适用的政策 Wiki 词条", reply.text)
        self.assertNotIn("可以赔付", reply.text)

    def test_policy_wiki_keeps_help_retrieval(self):
        self.send.side_effect = [
            tool_message((ROUTE, {"intent": "support_info", "knowledge_scope": "help", "policy_dates": []})),
            tool_message((BUSINESS_RULE, {"rule_id": "support_info"})),
            tool_message((PLAN, {"steps": [{"tools": [SUPPORT_SEARCH], "action": "读取客服操作指引。"}]})),
            tool_message((SUPPORT_SEARCH, {"collection": "help", "queries": ["地址写错改地址"]})),
            finish("e1"), AUDIT,
        ]
        reply = Agent(self.gateway(), self.data).ask("哪里看地址填错后的操作指引？")
        self.assertIn("data/knowledge/help/help.md#help-address", reply.text)
        self.assertEqual(reply.status, "complete", reply.text)

    def test_link_dependencies_repeated_pages_and_navigation_cap(self):
        tools = RequestTools("查询政策", TODAY.year, self.data, Mock(), today=TODAY,
                             support=self.kb, policy_wiki=self.wiki)
        tools.invoke(ROUTE, {"intent": "support_info", "knowledge_scope": "policy", "policy_dates": [OLD, TODAY.isoformat()]})
        tools.invoke(BUSINESS_RULE, {"rule_id": "support_info"})
        tools.invoke(PLAN, {"steps": [{"tools": [WIKI_INDEX], "action": "查看政策。"}]})
        tools.invoke(WIKI_INDEX, {"target_date": OLD})
        request = {"wiki_id": "parcel_damage", "target_date": OLD}
        original = tools.invoke(WIKI_LOOKUP, request)
        self.assertEqual(tools.invoke(WIKI_LOOKUP, request), original)
        with self.assertRaisesRegex(ValueError, "同一适用日期"):
            tools.invoke(WIKI_LOOKUP, {"wiki_id": "pickup_packaging_damage", "target_date": TODAY.isoformat(),
                                      "from_evidence": original["evidence_id"]})
        child = tools.invoke(WIKI_LOOKUP, {"wiki_id": "pickup_packaging_damage", "target_date": OLD,
                                           "from_evidence": original["evidence_id"]})
        self.assertEqual(child["report"]["wiki_from"], original["evidence_id"])
        with self.assertRaisesRegex(ValueError, "依赖"):
            tools.invoke(FINISH, {"evidence_ids": [child["evidence_id"]], "narrative": "政策。"})
        tools.invoke(WIKI_INDEX, {"target_date": TODAY.isoformat()})
        tools.invoke(WIKI_LOOKUP, {"wiki_id": "parcel_damage", "target_date": TODAY.isoformat()})
        with self.assertRaisesRegex(ValueError, "最多读取 3"):
            tools.invoke(WIKI_LOOKUP, {"wiki_id": "pickup_packaging_damage", "target_date": TODAY.isoformat()})

    def test_source_change_during_audit_blocks_even_approved_report(self):
        temp = Path(self.enterContext(TemporaryDirectory()))
        source = copytree(DEFAULT_POLICY_ROOT, temp / "policy")
        self.wiki = PolicyWiki(source / "wiki", source_root=source)
        original = source / "policy.md"

        def change_then_approve(**kwargs):
            original.write_text(original.read_text(encoding="utf-8") + "\n修改来源。\n", encoding="utf-8")
            return CASE_AUDIT

        script = iter([*self.case_script(), text_message("未能重新核实政策。"), text_message("未能重新核实政策。")])

        def respond(**kwargs):
            return change_then_approve(**kwargs) if kwargs["tools"][0]["name"] == "review_report" else next(script)

        self.send.side_effect = respond
        reply = Agent(self.gateway(), self.data).ask("核查 WB-1003 的破损理赔。")
        self.assertEqual(reply.status, "needs_input", reply.text)
        self.assertIn("暂不出具结论", reply.text)
        self.assertNotIn("已核对破损和货值凭证", reply.text)
        self.assertNotIn("并非必填", reply.text)
        self.assertEqual(self.send.call_count, 10)
        resumed_request = self.send.call_args_list[8].kwargs["messages"]
        self.assertEqual(latest_receipt(resumed_request)["status"], "not_executed")
        self.assertNotIn("并非必填", json.dumps(resumed_request, ensure_ascii=False))
