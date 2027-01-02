"""Offline regressions for declared knowledge scope and case evidence."""
from datetime import date
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent import Report
from agent_tools import (BUSINESS_RULE, CASE_CHECK, FINISH, GET_ASSET, MONTHLY, MY_WAYBILLS, PLAN, ROUTE,
                         SUPPORT_SEARCH, WAYBILL, WIKI_INDEX, WIKI_LOOKUP, ReportDraft, RequestTools)
from data_tool.layout import DEFAULT_FACTS_ROOT
from data_tool.sales import DEFAULT_DATA
from data_tool.waybills import WAYBILLS_FILENAME
from rag_tool.knowledge import ROOT, SupportKnowledge
from tests.test_agent import FixtureNeuralSearch, edit_waybill_fixture
from wiki_tool import PolicyWiki


TODAY = date(2026, 12, 28)
POLICY_DAY = "2026-05-19"


class KnowledgeContractTests(unittest.TestCase):
    def tools(self, question="查政策和帮助", *, wiki=True, root=DEFAULT_FACTS_ROOT, monthly=None):
        return RequestTools(question, TODAY.year, Mock(root=DEFAULT_DATA), monthly or Mock(), today=TODAY,
                            support=Mock(ready=False, tenant_id="logistics", root=ROOT), waybill_root=root,
                            policy_wiki=PolicyWiki() if wiki else None, customer="customer-alice")

    @staticmethod
    def run_tool(tools, name, **args):
        tools.prepare_batch([(name, args)])
        return tools.invoke(name, args)

    def plan(self, tools, *names):
        return self.run_tool(tools, PLAN, steps=[{"tools": [name], "action": name} for name in names])

    def test_support_metadata_scope_follows_route_and_revised_knowledge_targets(self):
        tools = self.tools()
        help_only = [{"kind": "help", "as_of": str(TODAY)}]
        policy_only = [{"kind": "policy", "as_of": POLICY_DAY}]
        routed = self.run_tool(tools, ROUTE, intent="support_info", knowledge_targets=help_only)
        self.assertEqual([entry["asset_id"] for entry in routed["asset_catalog"]], ["ontology:support", "support:help"])
        self.assertNotIn(GET_ASSET, tools.available(tools.state))
        self.run_tool(tools, BUSINESS_RULE, rule_id="support_info")
        prior = set(tools.state.evidence)
        for blocked in ("support:policy", "support:waybills", "metric:net_sales_qty", "help:help-claim"):
            with self.subTest(blocked=blocked), self.assertRaisesRegex(ValueError, "未找到该元数据"):
                self.run_tool(tools, GET_ASSET, asset_id=blocked)
        help_asset = self.run_tool(tools, GET_ASSET, asset_id="support:help")
        self.assertEqual(help_asset["asset"]["details"]["read_with"], [SUPPORT_SEARCH])
        self.assertNotIn("evidence_id", help_asset)
        self.assertEqual(set(tools.state.evidence), prior)
        revised = self.run_tool(tools, ROUTE, intent="support_info", knowledge_targets=policy_only, revise_knowledge=True)
        self.assertEqual([entry["asset_id"] for entry in revised["asset_catalog"]], ["ontology:support", "support:policy"])
        with self.assertRaisesRegex(ValueError, "未找到该元数据"):
            self.run_tool(tools, GET_ASSET, asset_id="support:help")
        policy = self.run_tool(tools, GET_ASSET, asset_id="support:policy")
        self.assertEqual(policy["asset"]["details"]["read_with"], [WIKI_INDEX, WIKI_LOOKUP])
        self.assertNotIn(WIKI_LOOKUP, tools.available(tools.state))
        self.plan(tools, WIKI_INDEX, WIKI_LOOKUP)
        self.assertNotIn(WIKI_LOOKUP, tools.available(tools.state))

    def test_waybill_and_case_metadata_do_not_open_private_reads(self):
        for route, expected in (("waybill", {"ontology:support", "support:waybills"}),
                                ("support_case", {"ontology:support", "support:waybills", "support:policy", "support:case_evidence"})):
            with self.subTest(route=route):
                tools = self.tools("核对这票运单")
                result = self.run_tool(tools, ROUTE, intent=route)
                self.assertEqual({row["asset_id"] for row in result["asset_catalog"]}, expected)
                if route == "waybill":
                    with self.assertRaisesRegex(ValueError, "业务口径尚未加载"):
                        self.run_tool(tools, GET_ASSET, asset_id="support:waybills")
                    self.run_tool(tools, BUSINESS_RULE, rule_id="waybill")
                asset = self.run_tool(tools, GET_ASSET, asset_id="support:waybills")["asset"]
                self.assertEqual(asset["details"]["data_source"], "data/facts/waybills.csv")
                self.assertFalse({MY_WAYBILLS, WAYBILL, CASE_CHECK, WIKI_LOOKUP} & tools.available(tools.state))
                self.assertEqual(tools.state.evidence, {})

    def test_exact_mixed_scope_limits_unavailable_backend_and_requires_its_receipt(self):
        tools = self.tools()
        targets = [{"kind": "help", "as_of": str(TODAY)}, {"kind": "policy", "as_of": POLICY_DAY}]
        result = self.run_tool(tools, ROUTE, intent="support_info", knowledge_targets=targets)
        self.assertEqual(result["knowledge_targets"], targets)
        gap, = result["unavailable_evidence"]
        self.assertEqual(gap["report"]["knowledge_gap"], {**targets[0], "reason": "backend_unavailable"})
        self.assertEqual(gap["report"]["facts"], ())
        self.run_tool(tools, BUSINESS_RULE, rule_id="support_info")
        self.plan(tools, WIKI_INDEX, WIKI_LOOKUP, FINISH)
        self.assertNotIn(SUPPORT_SEARCH, tools.available(tools.state))
        with self.assertRaisesRegex(ValueError, "该资料类型"):
            self.run_tool(tools, WIKI_INDEX, target_date=str(TODAY))
        self.run_tool(tools, WIKI_INDEX)
        policy = self.run_tool(tools, WIKI_LOOKUP, wiki_id="parcel_damage")
        with self.assertRaisesRegex(ValueError, "限制回执"):
            self.run_tool(tools, FINISH, evidence_ids=[policy["evidence_id"]], narrative="只查到了政策。")
        result = self.run_tool(tools, FINISH, evidence_ids=[gap["evidence_id"], policy["evidence_id"]],
                               narrative="只查到了政策，帮助后端不可用。")
        self.assertEqual(result.reply.status, "partial")
        self.assertEqual(result.knowledge_targets, tuple(targets))
        tools.validate_draft(result)
        tools.support.search_many.assert_not_called()

    def test_revision_retires_other_pairs_but_preserves_live_evidence_for_kept_pair(self):
        tools = self.tools()
        policy = {"kind": "policy", "as_of": POLICY_DAY}
        first_help = {"kind": "help", "as_of": str(TODAY)}
        revised_help = {"kind": "help", "as_of": "2026-12-20"}
        start = self.run_tool(tools, ROUTE, intent="support_info", knowledge_targets=[policy, first_help])
        old_gap = start["unavailable_evidence"][0]["evidence_id"]
        self.run_tool(tools, BUSINESS_RULE, rule_id="support_info")
        self.plan(tools, WIKI_INDEX, WIKI_LOOKUP, FINISH)
        self.run_tool(tools, WIKI_INDEX)
        retained = self.run_tool(tools, WIKI_LOOKUP, wiki_id="parcel_damage")["evidence_id"]
        old_draft = self.run_tool(tools, FINISH, evidence_ids=[old_gap, retained], narrative="旧范围。")
        with self.assertRaises(ValueError):
            self.run_tool(tools, ROUTE, intent="support_info", knowledge_targets=[policy, revised_help])
        corrected = self.run_tool(tools, ROUTE, intent="support_info", knowledge_targets=[policy, revised_help],
                                  revise_knowledge=True)
        new_gap = corrected["unavailable_evidence"][0]["evidence_id"]
        self.assertEqual(tools.available(tools.state), {PLAN, ROUTE, GET_ASSET})
        self.assertIn(old_gap, tools.state.invalid_evidence)
        self.assertNotIn(retained, tools.state.invalid_evidence)
        with self.assertRaisesRegex(ValueError, "已纠正"):
            tools.validate_draft(old_draft)
        self.plan(tools, FINISH)
        with self.assertRaisesRegex(ValueError, "已纠正"):
            self.run_tool(tools, FINISH, evidence_ids=[old_gap, retained, new_gap], narrative="不能用旧回执。")
        draft = self.run_tool(tools, FINISH, evidence_ids=[retained, new_gap], narrative="已核验政策；新日期的帮助无法查证。")
        self.assertEqual(draft.reply.status, "partial")

    def test_revision_preserves_search_budget_and_allows_audited_gap_after_exhaustion(self):
        tools = self.tools()
        tools.support = SupportKnowledge(models=FixtureNeuralSearch())
        self.addCleanup(tools.support.db.close)
        self.run_tool(tools, ROUTE, intent="support_info", knowledge_scope="help", policy_dates=[])
        self.run_tool(tools, BUSINESS_RULE, rule_id="support_info")
        self.plan(tools, SUPPORT_SEARCH, FINISH)
        search = {"collection": "help", "queries": ["地址写错改地址"]}
        self.run_tool(tools, SUPPORT_SEARCH, **search)
        dates = ["2026-12-20", "2026-12-21"]
        revised = self.run_tool(tools, ROUTE, intent="support_info", revise_knowledge=True,
                                knowledge_targets=[{"kind": "help", "as_of": day} for day in dates])
        self.assertEqual(tools.state.support_searches, 1)
        gaps = {row["report"]["knowledge_gap"]["as_of"]: row for row in revised["unavailable_evidence"]}
        self.assertEqual(set(gaps), set(dates))
        self.assertTrue(all(row["report"]["knowledge_gap"]["reason"] == "search_limit" for row in gaps.values()))
        self.plan(tools, SUPPORT_SEARCH, FINISH)
        with self.assertRaisesRegex(ValueError, "仍有检索次数"):
            self.run_tool(tools, FINISH, evidence_ids=[row["evidence_id"] for row in gaps.values()], narrative="没有查证。")
        selected = self.run_tool(tools, SUPPORT_SEARCH, **search, as_of=dates[1])
        draft = self.run_tool(tools, FINISH, evidence_ids=[gaps[dates[0]]["evidence_id"], selected["evidence_id"]],
                              narrative="仅核实了后一日期；检索次数已用尽。")
        self.assertEqual(draft.reply.status, "partial")
        self.assertNotIn(SUPPORT_SEARCH, tools.available(tools.state))

    def test_entirely_unavailable_scope_can_be_submitted_without_search(self):
        tools = self.tools(wiki=False)
        request = self.run_tool(tools, ROUTE, intent="support_info", knowledge_scope="policy", policy_dates=[])
        gap, = request["unavailable_evidence"]
        self.run_tool(tools, BUSINESS_RULE, rule_id="support_info")
        self.plan(tools, FINISH)
        self.assertNotIn(WIKI_INDEX, tools.available(tools.state))
        result = self.run_tool(tools, FINISH, evidence_ids=[gap["evidence_id"]], narrative="政策 Wiki 不可用，未能核实。")
        self.assertEqual(result.reply.status, "insufficient_data")
        self.assertNotIn("wiki_policy", gap["report"])

    def test_case_conditions_must_match_assessments_and_come_from_policy(self):
        tools = self.tools("WB-1003 能申请破损补偿吗？")
        self.run_tool(tools, ROUTE, intent="support_case", waybill_number="WB-1003")
        self.plan(tools, WAYBILL, WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK, FINISH)
        number = self.run_tool(tools, WAYBILL, number="WB-1003")["evidence_id"]
        self.run_tool(tools, WIKI_INDEX)
        policy = self.run_tool(tools, WIKI_LOOKUP, wiki_id="parcel_damage")
        source = policy["evidence_id"]
        original = policy["report"]["wiki_policy"]
        quote = "提交外包装及破损照片和价值凭证；开箱录像有则提供，并非必填。"
        wiki_summary = tools.policy_wiki.list_index(TODAY, customer="customer-alice", tenant_id="logistics")
        wiki_summary = next(row["summary"] for row in wiki_summary if row["wiki_id"] == "parcel_damage")
        self.assertNotIn(wiki_summary, "\n".join(section["text"] for section in original["sections"]))
        assessed = [{"check": "value_proof", "decision": "missing", "reason": "没有价值凭证。"}]
        conditions = [{"check": "value_proof", "policy_evidence_id": source, "quote": quote}]
        args = {"waybill_evidence": number, "policy_evidence_ids": [source], "conditions": conditions,
                "assessments": assessed}
        with self.assertRaisesRegex(ValueError, "一一对应"):
            self.run_tool(tools, CASE_CHECK, **{**args, "assessments": [{**assessed[0], "check": "unrelated"}]})
        with self.assertRaisesRegex(ValueError, "逐字原文"):
            self.run_tool(tools, CASE_CHECK, **{**args, "conditions": [{**conditions[0], "quote": wiki_summary}]})
        checked = self.run_tool(tools, CASE_CHECK, **args)["report"]["case_check"]
        self.assertEqual((checked["conditions"], checked["outcome"]), (conditions, "missing"))
        self.assertEqual(checked["policy_evidence_ids"], [source])
        not_applicable = [{**assessed[0], "decision": "not_applicable", "reason": "该分支不适用。"}]
        result = self.run_tool(tools, CASE_CHECK, **{**args, "assessments": not_applicable})
        self.assertEqual(result["report"]["case_check"]["outcome"], "not_applicable")
        self.assertEqual(result["status"], "partial")

    def test_case_selection_comes_from_draft_even_when_list_is_not_latest(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        copyfile(DEFAULT_FACTS_ROOT / WAYBILLS_FILENAME, root / WAYBILLS_FILENAME)
        tools = self.tools("我有破损包裹，可以申请补偿吗？", root=root)
        self.run_tool(tools, ROUTE, intent="support_case")
        self.plan(tools, MY_WAYBILLS, WIKI_INDEX, WIKI_LOOKUP, FINISH)
        listed = self.run_tool(tools, MY_WAYBILLS)["evidence_id"]
        self.run_tool(tools, WIKI_INDEX)
        policy = self.run_tool(tools, WIKI_LOOKUP, wiki_id="parcel_damage")["evidence_id"]
        draft = self.run_tool(tools, FINISH, evidence_ids=[listed, policy], narrative="请选择一票。")
        tools.remember_case_selection(draft.reply, draft=ReportDraft(draft.reply, {policy: draft.evidence[policy]}))
        self.assertIsNone(tools.state.pending_case)
        tools.validate_draft(draft)
        tools.remember_case_selection(draft.reply, draft=draft)
        self.assertEqual(tools.state.pending_case, {"question": tools.question})
        with edit_waybill_fixture(root) as rows:
            rows[:] = [row for row in rows if row["id"] != "WB-1003"]
        with self.assertRaisesRegex(ValueError, "列表已更新"):
            tools.validate_draft(draft)

    def test_monthly_cache_reselection_updates_latest_without_reading_again(self):
        monthly = Mock(side_effect=[Report("complete", ("first",), (), "test"),
                                    Report("complete", ("second",), (), "test")])
        tools = self.tools(monthly=monthly)
        self.run_tool(tools, ROUTE, intent="sales")
        self.run_tool(tools, BUSINESS_RULE, rule_id="sales")
        self.plan(tools, MONTHLY, FINISH)
        first = self.run_tool(tools, MONTHLY, kind="actuals", period="2026-06")
        second = self.run_tool(tools, MONTHLY, kind="actuals", period="2026-05")
        self.assertEqual(tools.state.latest, second["evidence_id"])
        self.assertEqual(self.run_tool(tools, MONTHLY, kind="actuals", period="2026-06"), first)
        self.assertEqual(tools.state.latest, first["evidence_id"])
        self.assertEqual(monthly.call_count, 2)
        self.assertEqual(self.run_tool(tools, FINISH, evidence_ids=[first["evidence_id"]], narrative="只引用当前查询。").reply.status,
                         "complete")
