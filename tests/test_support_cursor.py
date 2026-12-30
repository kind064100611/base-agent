"""Offline cursor tests over separate help and policy source documents."""
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent import Agent, ModelBudgetExceeded
from agent_tools import BUSINESS_RULE, CASE_CHECK, FINISH, PLAN, ROUTE, SUPPORT_SEARCH, WAYBILL, RequestTools
from data import BusinessData
from gateway import Gateway
from rag_tool.knowledge import ROOT, SupportKnowledge
from tests.test_agent import finish, tool_message


READ = "read_section_chunks"
TODAY = date(2026, 12, 29)
ROUTE_ARGS = {"intent": "support_info", "policy_dates": []}
RULE_ARGS = {"rule_id": "support_info"}
PLAN_ARGS = {"steps": [{"tools": [SUPPORT_SEARCH], "action": "查找条款；如证据尚不足，按来源顺序续读。"},
                       {"tools": [FINISH], "action": "汇总已核验的资料。"}]}
ANCHORS = {"help": ("查询入口", "下载步骤"), "policy": ("赔偿计算", "不适用情形")}
HELP_TAIL = "月度资料编号"
POLICY_TAIL = "按季度独立编号"


class CursorRanker:
    """Use real recall with deterministic positive anchors at indices 1 and 2."""

    def __init__(self):
        self.query_batches = []

    @staticmethod
    def offsets(text):
        return [(i, i + 1) for i, char in enumerate(text) if not char.isspace()]

    def embed(self, texts, *, query=False):
        if query:
            self.query_batches.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    @staticmethod
    def rerank(query, passages):
        # Prefer the second anchor so rank order differs from source order.
        score = 0.97 if query in {pair[1] for pair in ANCHORS.values()} else 0.86
        return [score if query in passage else 0.01 for passage in passages]


class SupportCursorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for filename in ("help.md", "policy.md", "publication.csv"):
            copyfile(ROOT / filename, self.root / filename)
        (self.root / "waybills.json").write_text(json.dumps([{
            "id": "WB-1003", "owner": "customer-alice", "status": "包装破损", "scanned_at": "2026-12-29",
            "stage": "in_transit", "incident": "damage", "incident_on": str(TODAY),
        }], ensure_ascii=False), encoding="utf-8")
        self.models = CursorRanker()
        self.kb = SupportKnowledge(root=self.root, models=self.models)
        self.addCleanup(self.kb.db.close)
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)

    def request_tools(self):
        tools = RequestTools("请查自提包裹帮助和政策。", TODAY.year, self.data, Mock(),
                             today=TODAY, support=self.kb, customer="customer-alice")
        for name, args in ((ROUTE, ROUTE_ARGS), (BUSINESS_RULE, RULE_ARGS), (PLAN, PLAN_ARGS)):
            tools.prepare_batch({name: args})
            tools.invoke(name, args)
        return tools

    def invoke(self, tools, name, args):
        tools.prepare_batch({name: args})
        return tools.invoke(name, args)

    @staticmethod
    def search_args(collection):
        return {"collection": collection, "queries": list(ANCHORS[collection])}

    @staticmethod
    def read_args(receipt, page, end_index):
        return {"evidence_id": receipt["evidence_id"], "parent_id": page["parent_id"],
                "start_index": page["end_index"] + 1, "end_index": end_index}

    def assert_page(self, receipt, collection, start, end):
        self.assertEqual(receipt["status"], "complete")
        retrieval = receipt["report"]["retrieval"]
        self.assertEqual(retrieval["collection"], collection)
        self.assertEqual(retrieval["as_of"], str(TODAY))
        page, = retrieval["section_pages"]
        self.assertEqual(page["document_id"], f"cursor-{collection}")
        self.assertEqual(page["document_version"], "v1")
        self.assertEqual(Path(page["source_uri"].partition("#")[0]).name, f"{collection}.md")
        self.assertEqual(page["acl"], "public")
        self.assertEqual((page["start_index"], page["end_index"], page["total_chunks"]), (start, end, 6))
        self.assertEqual([chunk["chunk_index"] for chunk in page["chunks"]], list(range(start, end + 1)))
        chunk_ids = [chunk["chunk_id"] for chunk in page["chunks"]]
        self.assertEqual(len(set(chunk_ids)), len(chunk_ids))
        for chunk in page["chunks"]:
            self.assertEqual(chunk["checksum"], sha256(chunk["text"].encode()).hexdigest())
        return page

    def test_help_react_reads_only_until_it_has_the_missing_answer(self):
        client = Mock()
        gateway = Gateway("test-model", client, today=lambda: TODAY, support=self.kb, customer="customer-alice")
        send = client.with_options.return_value.messages.create
        prefix = [tool_message(call) for call in ((ROUTE, ROUTE_ARGS), (BUSINESS_RULE, RULE_ARGS), (PLAN, PLAN_ARGS),
                                                (SUPPORT_SEARCH, self.search_args("help")))]
        evidence_ids = []

        def respond(**request):
            turn = send.call_count
            offered = {tool["name"] for tool in request["tools"]}
            if turn < 5:
                self.assertNotIn(READ, offered)
                return prefix[turn - 1]
            if turn == 7:
                self.assertEqual(offered, {"review_report"})
                audit = json.loads(request["messages"][0]["content"])
                self.assertEqual(set(audit["evidence"]), set(evidence_ids))
                self.assertNotIn(HELP_TAIL, json.dumps(audit, ensure_ascii=False))
                return tool_message(("review_report", {"approved": True, "scope_matches": True, "issue": ""}))

            feedback = request["messages"][-1]["content"][0]
            self.assertFalse(feedback.get("is_error", False), feedback["content"])
            receipt = json.loads(feedback["content"])
            evidence_ids.append(receipt["evidence_id"])
            self.assertNotIn(HELP_TAIL, feedback["content"])
            if turn == 5:
                self.assertIn(READ, offered)
                page = self.assert_page(receipt, "help", 0, 2)
                for chunk, heading in zip(page["chunks"], ("适用范围", *ANCHORS["help"]), strict=True):
                    self.assertIn(heading, chunk["text"])
                self.assertIn("和「保存 PDF」", page["chunks"][2]["text"])
                self.assertNotIn("两个工作日内发送", feedback["content"])
                return tool_message((READ, self.read_args(receipt, page, page["end_index"] + 2)))
            self.assertEqual(turn, 6)
            page = self.assert_page(receipt, "help", 3, 4)
            self.assertIn("两个工作日内发送", page["chunks"][0]["text"])
            return finish(*evidence_ids, narrative="从服务中心的自提记录下载回执，补发需要两个工作日。")

        send.side_effect = respond
        result = Agent(gateway, self.data).ask("自提回执从哪里下载？如果下载失败，补发需要等多久？")
        self.assertEqual(result.status, "complete", result.text)
        self.assertIn("两个工作日", result.text)
        self.assertNotIn(HELP_TAIL, result.text)
        self.assertEqual(send.call_count, 7)
        self.assertEqual(self.models.query_batches, [list(ANCHORS["help"])])

    def test_policy_read_keeps_atomic_list_and_stops_with_unread_tail(self):
        tools = self.request_tools()
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args("policy"))
        initial = self.assert_page(first, "policy", 0, 2)
        self.assertIn("三十元", initial["chunks"][1]["text"])
        exclusions = initial["chunks"][2]["text"]
        for text in ("不适用情形", "1. 包装有正常搬运磨损", "2. 损坏是在客户拆包后才发生的。"):
            self.assertIn(text, exclusions)
        self.assertNotIn("七个自然日", json.dumps(first, ensure_ascii=False))

        next_receipt = self.invoke(tools, READ, self.read_args(first, initial, 3))
        next_page = self.assert_page(next_receipt, "policy", 3, 3)
        self.assertEqual(next_page["parent_id"], initial["parent_id"])
        self.assertEqual(next_page["source_uri"], initial["source_uri"])
        self.assertIn("七个自然日", next_page["chunks"][0]["text"])
        self.assertNotIn("复核结果通过", json.dumps(next_receipt, ensure_ascii=False))
        draft = self.invoke(tools, FINISH, {"evidence_ids": [first["evidence_id"], next_receipt["evidence_id"]],
                                           "narrative": "包装修复费用上限三十元，复核须在收到通知后七个自然日内提出。"})
        self.assertEqual(draft.reply.status, "complete", draft.reply.text)
        self.assertNotIn(POLICY_TAIL, draft.reply.text)
        self.assertEqual(self.models.query_batches, [list(ANCHORS["policy"])])

    def test_case_can_plan_from_partial_policy_but_must_finish_reading_before_verification(self):
        tools = RequestTools("核查 WB-1003 的外包装破损", TODAY.year, self.data, Mock(), today=TODAY,
                             support=self.kb, customer="customer-alice")
        self.invoke(tools, ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args("policy"))
        initial, = first["report"]["retrieval"]["section_pages"]
        second = self.invoke(tools, READ, self.read_args(first, initial, 4))
        continued, = second["report"]["retrieval"]["section_pages"]
        self.assertEqual((initial["start_index"], continued["end_index"], continued["total_chunks"]), (0, 4, 6))
        self.assertEqual(second["report"]["cursor_from"], first["evidence_id"])
        plan = {"steps": [{"tools": [WAYBILL], "action": "据已读条款查本票事实。"}]}
        with self.assertRaises(ValueError):
            self.invoke(tools, PLAN, {**plan, "policy_evidence_ids": [second["evidence_id"]]})
        read_ids = [first["evidence_id"], second["evidence_id"]]
        self.invoke(tools, PLAN, {**plan, "policy_evidence_ids": read_ids[:1]})
        waybill = self.invoke(tools, WAYBILL, {"number": "WB-1003"})
        check = {"waybill_evidence": waybill["evidence_id"], "policy_evidence_ids": read_ids,
                 "assessments": [{"check": "scope_confirmed", "decision": "met", "reason": "适用范围已核对"}]}
        with self.assertRaises(ValueError):
            self.invoke(tools, CASE_CHECK, check)
        draft = self.invoke(tools, FINISH, {"evidence_ids": [*read_ids, waybill["evidence_id"]],
                                           "narrative": "已确认赔付三十元。"})
        self.assertEqual(draft.reply.status, "insufficient_data")
        self.assertNotIn("已确认赔付三十元", draft.reply.text)
        self.assertIn("建议由人工继续核查", draft.reply.text)
        last = self.invoke(tools, READ, self.read_args(second, continued, 5))
        with self.assertRaisesRegex(ValueError, "前一份回执"):
            self.invoke(tools, CASE_CHECK, {**check, "policy_evidence_ids": [read_ids[0], last["evidence_id"]]})
        verified = self.invoke(tools, CASE_CHECK, {**check, "policy_evidence_ids": [*read_ids, last["evidence_id"]]})
        self.assertEqual(verified["report"]["case_check"]["outcome"], "ready")

    def test_case_interrupted_with_unread_policy_does_not_decide_compensation(self):
        client = Mock()
        gateway = Gateway("test-model", client, today=lambda: TODAY, support=self.kb, customer="customer-alice")
        send = client.with_options.return_value.messages.create
        send.side_effect = [
            tool_message((ROUTE, {"intent": "support_case", "waybill_number": "WB-1003"})),
            tool_message((SUPPORT_SEARCH, self.search_args("policy"))),
            tool_message((PLAN, {"policy_evidence_ids": ["e1"],
                                 "steps": [{"tools": [WAYBILL], "action": "据已读条款查本票事实。"}]})),
            tool_message((WAYBILL, {"number": "WB-1003"})),
            ModelBudgetExceeded("时间预算已耗尽。"),
        ]
        result = Agent(gateway, self.data).ask("WB-1003 自提包裹外包装破损能赔多少？")
        self.assertEqual(result.status, "budget_exhausted", result.text)
        self.assertIn("人工", result.text)
        self.assertNotIn("三十元", result.text)
        self.assertEqual(send.call_count, 5)

    def test_receipt_rejects_forged_cross_document_skipped_and_repeated_ranges(self):
        tools = self.request_tools()
        help_receipt = self.invoke(tools, SUPPORT_SEARCH, self.search_args("help"))
        help_page = self.assert_page(help_receipt, "help", 0, 2)
        policy_receipt = self.invoke(tools, SUPPORT_SEARCH, self.search_args("policy"))
        policy_page = self.assert_page(policy_receipt, "policy", 0, 2)
        params = self.read_args(help_receipt, help_page, 4)
        for update in ({"evidence_id": "e999"}, {"parent_id": "forged"}, {"parent_id": policy_page["parent_id"]},
                       {"start_index": 4}, {"end_index": 6}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.invoke(tools, READ, {**params, **update})
        second = self.invoke(tools, READ, {**params, "start_index": 2})
        self.assert_page(second, "help", 3, 4)
        with self.assertRaisesRegex(ValueError, "该区间已读取；未读索引：5"):
            self.invoke(tools, READ, params)
        self.assertEqual(tools.state.section_reads, 1)
        third = self.invoke(tools, READ, {**params, "start_index": 2, "end_index": 5})
        self.assert_page(third, "help", 5, 5)
        self.assertEqual(third["report"]["cursor_from"], second["evidence_id"])

    def test_overlap_is_trimmed_before_the_three_new_chunk_limit(self):
        tools = self.request_tools()
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args("help"))
        page = self.assert_page(first, "help", 0, 2)
        following = self.invoke(tools, READ, {**self.read_args(first, page, 5), "start_index": 1})
        self.assert_page(following, "help", 3, 5)
        self.assertEqual(tools.state.section_reads, 1)

    def test_revalidation_compares_saved_page_to_the_actual_source_chunks(self):
        first = self.invoke(self.request_tools(), SUPPORT_SEARCH, self.search_args("help"))
        receipt = first["report"]["retrieval"]
        row = receipt["section_pages"][0]["chunks"][0]
        row["text"] = "不是源文件里的正文。"
        row["checksum"] = sha256(row["text"].encode()).hexdigest()
        cold = SupportKnowledge(root=self.root, models=CursorRanker())
        self.addCleanup(cold.db.close)
        for kb in (self.kb, cold):
            with self.assertRaisesRegex(ValueError, "游标的范围或正文已失效"):
                kb.validate_retrieval(receipt, "customer-alice")

    def test_cursor_revalidates_source_file(self):
        tools = self.request_tools()
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args("help"))
        page = self.assert_page(first, "help", 0, 2)
        path = self.root / "help.md"
        original = path.read_text(encoding="utf-8")
        self.assertIn("两个工作日内发送", original)
        path.write_text(original.replace("两个工作日内发送", "三个工作日内发送", 1), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.invoke(tools, READ, self.read_args(first, page, 3))

    def test_cursor_revalidates_document_acl(self):
        tools = self.request_tools()
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args("help"))
        page = self.assert_page(first, "help", 0, 2)
        path = self.root / "publication.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        entry, = [row for row in rows if row["id"] == "cursor-help"]
        entry["acl"] = "customer-bob"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(ValueError):
            self.invoke(tools, READ, self.read_args(first, page, 3))

        reloaded = SupportKnowledge(root=self.root, models=CursorRanker())
        self.addCleanup(reloaded.db.close)
        denied = reloaded.search_many("help", list(ANCHORS["help"]), TODAY, customer="customer-alice")
        self.assertNotIn("cursor-help", {candidate["document_id"] for candidate in denied["candidates"]})
        allowed = reloaded.search_many("help", list(ANCHORS["help"]), TODAY, customer="customer-bob")
        self.assertEqual([match["document_id"] for match in allowed["matches"]], ["cursor-help"])


if __name__ == "__main__":
    unittest.main()
