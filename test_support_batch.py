import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from support_rag import MAX_SEARCH_QUERY_LENGTH, PARENT_CONTEXT_TOKEN_BUDGET, SupportKnowledge


class BatchSearchModels:
    """Make scores predictable while exercising real SQLite FTS5 and vec0 recall."""

    def __init__(self, scores):
        self.scores = scores
        self.query_batches = []
        self.reranked = []

    @staticmethod
    def offsets(text):
        return [(i, i + 1) for i, char in enumerate(text) if not char.isspace()]

    def embed(self, texts, *, query=False):
        if query:
            self.query_batches.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    def rerank(self, query, passages):
        self.reranked.extend(passages)
        return [max((score for term, score in self.scores[query].items() if term in passage), default=0.01)
                for passage in passages]


class SupportBatchTests(unittest.TestCase):
    TODAY = date(2026, 12, 29)

    @staticmethod
    def document(doc_id, body, **fields):
        return {"id": doc_id, "title": doc_id, "collection": "help", "topic": "delivery", "version": "v1",
                "valid_from": "2026-01-01", "sections": [{"heading": "Instructions", "body": body}], **fields}

    def knowledge(self, docs, scores, **config):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "documents.json").write_text(json.dumps(docs), encoding="utf-8")
        (root / "waybills.json").write_text("[]", encoding="utf-8")
        path = root / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        models = BatchSearchModels(scores)
        kb = SupportKnowledge(path, root=root, models=models)
        self.addCleanup(kb.db.close)
        return kb, models

    def test_best_child_across_queries_represents_each_parent_once_with_whole_original(self):
        original = "needle opening.\n\n" + "Additional context for the complete original text. " * 35 + "\n\nspear ending."
        docs = [self.document("primary", original), self.document("secondary", "anchor guidance."),
                self.document("tertiary", "receipt guidance.")]
        scores = {"needle": {"needle": 0.96}, "spear anchor": {"spear": 0.99, "anchor": 0.91},
                  "receipt": {"receipt": 0.82}}
        kb, models = self.knowledge(docs, scores, recall_k=4, top_k=4)
        queries = list(scores)
        receipt = kb.search_many("help", queries, self.TODAY)

        self.assertEqual(models.query_batches, [queries])
        self.assertGreaterEqual(len(models.offsets(original)), 1297)
        first, second = receipt["matches"]
        self.assertEqual([(row["document_id"], row["rerank_score"]) for row in (first, second)],
                         [("primary", 0.99), ("secondary", 0.91)])
        self.assertIn("spear", first["text"])
        self.assertNotEqual(first["text"], original)
        self.assertEqual(receipt["parent_contexts"], [{"parent_id": first["parent_id"], "text": original}])
        self.assertEqual(receipt["config"]["top_k"], 2)
        self.assertLessEqual(len(receipt["candidates"]), 4)
        by_id = {row["chunk_id"]: row for row in receipt["candidates"]}
        self.assertEqual(len(by_id), len(receipt["candidates"]))
        for hit in (first, second):
            self.assertEqual(by_id[hit["chunk_id"]], {key: val for key, val in hit.items() if key not in ("text", "rank")})

    def test_both_recall_paths_filter_before_reranking(self):
        docs = [self.document("eligible", "needle anchor public guidance."),
                self.document("private", "needle anchor private guidance.", acl="customer-alice"),
                self.document("expired", "needle anchor expired guidance.", valid_to="2026-12-28"),
                self.document("future", "needle anchor future guidance.", valid_from="2026-12-30"),
                self.document("mismatch", "needle anchor unrelated guidance.", topic="refund"),
                self.document("foreign", "needle anchor foreign guidance.", tenant_id="other")]
        kb, models = self.knowledge(docs, {"needle": {"needle": 0.9}, "anchor": {"anchor": 0.8}})
        queries = ["needle", "anchor"]
        denied = kb.search_many("help", queries, self.TODAY, topic="delivery", customer="customer-bob")
        for key in ("candidates", "matches"):
            self.assertEqual({row["document_id"] for row in denied[key]}, {"eligible"})
        self.assertTrue(all(passage.startswith("Instructions eligible\n") for passage in models.reranked))
        for rank in ("lexical_rank", "vector_rank"):
            self.assertEqual(denied["matches"][0][rank], 1)
        allowed = kb.search_many("help", queries, self.TODAY, topic="delivery", customer="customer-alice")
        self.assertEqual({row["document_id"] for row in allowed["matches"]}, {"eligible", "private"})

    def test_parent_budget_is_aggregate_and_omissions_remain_policy_gaps(self):
        first = "needle heading. " + "Original primary context. " * 110 + "Primary conclusion."
        second = "anchor heading. " + "Original secondary context. " * 110 + "Secondary conclusion."
        doc = self.document("rules", "", collection="policy", sections=[
            {"heading": "Primary", "body": first}, {"heading": "Secondary", "body": second},
        ])
        kb, models = self.knowledge([doc], {"needle": {"needle": 0.99}, "anchor": {"anchor": 0.95}})
        sizes = [len(models.offsets(body)) for body in (first, second)]
        self.assertLess(max(sizes), PARENT_CONTEXT_TOKEN_BUDGET)
        self.assertGreater(sum(sizes), PARENT_CONTEXT_TOKEN_BUDGET)
        result = kb.search_many("policy", ["needle", "anchor"], self.TODAY)
        self.assertEqual([row["title_path"][-1] for row in result["matches"]], ["Primary", "Secondary"])
        self.assertEqual(result["parent_contexts"], [{"parent_id": result["matches"][0]["parent_id"], "text": first}])
        self.assertEqual(kb.missing_policy_sections(result, {"rules": ("Primary", "Secondary")}), ["Secondary"])

    def test_query_bounds_lower_top_k_and_single_query_wrapper(self):
        kb, models = self.knowledge([self.document("primary", "needle guidance."),
                                     self.document("secondary", "anchor guidance.")],
                                    {"needle": {"needle": 0.9}, "anchor": {"anchor": 0.8}}, top_k=1)
        for invalid in ("needle", [], ["needle"] * 4, ["needle", " \n"], [None], ["x" * (MAX_SEARCH_QUERY_LENGTH + 1)]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                kb.search_many("help", invalid, self.TODAY)
        self.assertEqual(models.query_batches, [])
        result = kb.search_many("help", ["needle", " needle ", "anchor"], self.TODAY)
        self.assertEqual(models.query_batches, [["needle", "anchor"]])
        self.assertEqual(result["config"]["top_k"], 1)
        self.assertEqual([row["document_id"] for row in result["matches"]], ["primary"])
        self.assertEqual(kb.search("help", "needle", self.TODAY), kb.search_many("help", ["needle"], self.TODAY))


if __name__ == "__main__":
    unittest.main()
