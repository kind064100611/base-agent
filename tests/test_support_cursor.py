"""Offline cursor tests over the help source document."""
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent import Agent
from agent_tools import BUSINESS_RULE, FINISH, PLAN, ROUTE, SUPPORT_SEARCH, RequestTools
from data_tool.layout import DEFAULT_POLICY_ROOT
from data_tool.sales import BusinessData
from gateway import Gateway
from rag_tool.knowledge import ROOT, SupportKnowledge
from tests.test_agent import finish, tool_message


READ = "read_section_chunks"
TODAY = date(2026, 12, 29)
TARGETS = [{"kind": "help", "as_of": str(TODAY)}]
ROUTE_ARGS = {"intent": "support_info", "knowledge_targets": TARGETS}
RULE_ARGS = {"rule_id": "support_info"}
PLAN_ARGS = {"steps": [{"tools": [SUPPORT_SEARCH], "action": "查找帮助；如证据尚不足，按来源顺序续读。"},
                       {"tools": [FINISH], "action": "汇总已核验的资料。"}]}
ANCHORS = ("查询入口", "下载步骤")
HELP_TAIL = "月度资料编号"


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
        score = 0.97 if query == ANCHORS[1] else 0.86
        return [score if query in passage else 0.01 for passage in passages]


class SupportCursorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for filename in ("help.md", "publication.csv"):
            copyfile(ROOT / filename, self.root / filename)
        self.models = CursorRanker()
        self.kb = SupportKnowledge(root=self.root, models=self.models)
        self.addCleanup(self.kb.db.close)
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)

    def request_tools(self):
        tools = RequestTools("请查自提包裹帮助。", TODAY.year, self.data, Mock(),
                             today=TODAY, support=self.kb, customer="customer-alice")
        for name, args in ((ROUTE, ROUTE_ARGS), (BUSINESS_RULE, RULE_ARGS), (PLAN, PLAN_ARGS)):
            tools.prepare_batch([(name, args)])
            tools.invoke(name, args)
        return tools

    def invoke(self, tools, name, args):
        tools.prepare_batch([(name, args)])
        return tools.invoke(name, args)

    @staticmethod
    def search_args(*queries):
        return {"collection": "help", "queries": list(queries or ANCHORS)}

    @staticmethod
    def read_args(receipt, page, end_index):
        return {"evidence_id": receipt["evidence_id"], "parent_id": page["parent_id"],
                "start_index": page["end_index"] + 1, "end_index": end_index}

    def assert_page(self, receipt, start, end):
        self.assertEqual(receipt["status"], "complete")
        retrieval = receipt["report"]["retrieval"]
        self.assertEqual(retrieval["collection"], "help")
        self.assertEqual(retrieval["as_of"], str(TODAY))
        page, = retrieval["section_pages"]
        self.assertEqual(page["document_id"], "cursor-help")
        self.assertEqual(page["document_version"], "v1")
        self.assertEqual(Path(page["source_uri"].partition("#")[0]).name, "help.md")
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
                                                (SUPPORT_SEARCH, self.search_args()))]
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
                self.assertEqual(audit["knowledge_targets"], TARGETS)
                self.assertEqual(set(audit["evidence"]), set(evidence_ids))
                self.assertNotIn(HELP_TAIL, json.dumps(audit, ensure_ascii=False))
                return tool_message(("review_report", {"approved": True, "scope_matches": True, "answer_complete": True, "issue": ""}))

            feedback = request["messages"][-1]["content"][0]
            self.assertFalse(feedback.get("is_error", False), feedback["content"])
            receipt = json.loads(feedback["content"])
            evidence_ids.append(receipt["evidence_id"])
            self.assertNotIn(HELP_TAIL, feedback["content"])
            if turn == 5:
                self.assertIn(READ, offered)
                page = self.assert_page(receipt, 0, 2)
                for chunk, heading in zip(page["chunks"], ("适用范围", *ANCHORS), strict=True):
                    self.assertIn(heading, chunk["text"])
                self.assertIn("和「保存 PDF」", page["chunks"][2]["text"])
                self.assertNotIn("两个工作日内发送", feedback["content"])
                return tool_message((READ, self.read_args(receipt, page, page["end_index"] + 2)))
            self.assertEqual(turn, 6)
            page = self.assert_page(receipt, 3, 4)
            self.assertIn("两个工作日内发送", page["chunks"][0]["text"])
            return finish(*evidence_ids, narrative="从服务中心的自提记录下载回执，补发需要两个工作日。")

        send.side_effect = respond
        result = Agent(gateway, self.data).ask("自提回执从哪里下载？如果下载失败，补发需要等多久？")
        self.assertEqual(result.status, "complete", result.text)
        self.assertIn("两个工作日", result.text)
        self.assertNotIn(HELP_TAIL, result.text)
        self.assertEqual(send.call_count, 7)
        self.assertEqual(self.models.query_batches, [list(ANCHORS)])

    def test_help_search_keeps_ordered_list_in_one_chunk(self):
        tools = self.request_tools()
        receipt = self.invoke(tools, SUPPORT_SEARCH, self.search_args("本人领取时"))
        self.assertEqual(receipt["status"], "complete")
        page, = receipt["report"]["retrieval"]["section_pages"]
        self.assertEqual(page["title_path"][-1], "站点领取及委托代领")
        self.assertEqual((page["start_index"], page["end_index"], page["total_chunks"]), (0, 1, 2))
        for text in ("1. 本人领取时", "2. 委托他人领取时", "3. 无法在保管期限内取件时"):
            self.assertIn(text, page["chunks"][1]["text"])

    def test_receipt_rejects_forged_cross_document_skipped_and_repeated_ranges(self):
        tools = self.request_tools()
        help_receipt = self.invoke(tools, SUPPORT_SEARCH, self.search_args())
        help_page = self.assert_page(help_receipt, 0, 2)
        tracking_receipt = self.invoke(tools, SUPPORT_SEARCH, self.search_args("按运单号查看物流轨迹"))
        tracking_page, = tracking_receipt["report"]["retrieval"]["section_pages"]
        self.assertEqual(tracking_page["document_id"], "help-tracking")
        params = self.read_args(help_receipt, help_page, 4)
        for update in ({"evidence_id": "e999"}, {"parent_id": "forged"}, {"parent_id": tracking_page["parent_id"]},
                       {"start_index": 4}, {"end_index": 6}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.invoke(tools, READ, {**params, **update})
        second = self.invoke(tools, READ, {**params, "start_index": 2})
        self.assert_page(second, 3, 4)
        with self.assertRaisesRegex(ValueError, "该区间已读取；未读索引：5"):
            self.invoke(tools, READ, params)
        self.assertEqual(tools.state.section_reads, 1)
        third = self.invoke(tools, READ, {**params, "start_index": 2, "end_index": 5})
        self.assert_page(third, 5, 5)
        self.assertEqual(third["report"]["cursor_from"], second["evidence_id"])

    def test_overlap_is_trimmed_before_the_three_new_chunk_limit(self):
        tools = self.request_tools()
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args())
        page = self.assert_page(first, 0, 2)
        following = self.invoke(tools, READ, {**self.read_args(first, page, 5), "start_index": 1})
        self.assert_page(following, 3, 5)
        self.assertEqual(tools.state.section_reads, 1)

    def test_revalidation_compares_saved_page_to_the_actual_source_chunks(self):
        first = self.invoke(self.request_tools(), SUPPORT_SEARCH, self.search_args())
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
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args())
        page = self.assert_page(first, 0, 2)
        path = self.root / "help.md"
        original = path.read_text(encoding="utf-8")
        self.assertIn("两个工作日内发送", original)
        path.write_text(original.replace("两个工作日内发送", "三个工作日内发送", 1), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.invoke(tools, READ, self.read_args(first, page, 3))

    def test_cursor_ignores_non_help_publication_changes(self):
        tools = self.request_tools()
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args())
        page = self.assert_page(first, 0, 2)
        policy = self.root / "policy"
        policy.mkdir()
        path = policy / "publication.csv"
        copyfile(DEFAULT_POLICY_ROOT / "publication.csv", path)
        original = path.read_text(encoding="utf-8")
        self.assertIn("policy,", original)
        path.write_text(original.replace("policy,", "archived,", 1), encoding="utf-8")
        following = self.invoke(tools, READ, self.read_args(first, page, 3))
        self.assert_page(following, 3, 3)

    def test_cursor_revalidates_document_acl(self):
        tools = self.request_tools()
        first = self.invoke(tools, SUPPORT_SEARCH, self.search_args())
        page = self.assert_page(first, 0, 2)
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
        denied = reloaded.search_many("help", list(ANCHORS), TODAY, customer="customer-alice")
        self.assertNotIn("cursor-help", {candidate["document_id"] for candidate in denied["candidates"]})
        allowed = reloaded.search_many("help", list(ANCHORS), TODAY, customer="customer-bob")
        self.assertEqual([match["document_id"] for match in allowed["matches"]], ["cursor-help"])


if __name__ == "__main__":
    unittest.main()
