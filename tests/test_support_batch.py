import csv
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_tool.knowledge import INITIAL_WINDOW, MAX_SEARCH_QUERY_LENGTH, SupportKnowledge


PUBLICATION_FIELDS = ("collection", "heading", "id", "topic", "version", "effective_at", "expires_at", "tenant_id", "acl")


def write_corpus(root, articles):
    entries = "\n".join(f'## {row["heading"]}\n\n{body}\n' for row, body in articles)
    (root / "help.md").write_text(f"# Help\n\n{entries}", encoding="utf-8")
    defaults = {"version": "v1", "effective_at": "2026-01-01", "expires_at": "", "tenant_id": "logistics", "acl": "public"}
    with (root / "publication.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PUBLICATION_FIELDS)
        writer.writeheader()
        writer.writerows({**defaults, **row} for row, _ in articles)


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
    def document(doc_id, body, *, section="Instructions", **fields):
        row = {"id": doc_id, "heading": doc_id.capitalize(), "topic": "delivery", "collection": "help", **fields}
        return row, f"### {section}\n\n{body}"

    def knowledge(self, docs, scores, **config):
        root = Path(self.enterContext(TemporaryDirectory()))
        write_corpus(root, docs)
        path = root / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        models = BatchSearchModels(scores)
        kb = SupportKnowledge(path, root=root, models=models)
        self.addCleanup(kb.db.close)
        return kb, models

    def test_json_chunk_settings_control_indexed_text_and_receipts(self):
        text = "".join(chr(0x4E00 + index) for index in range(90))
        kb, models = self.knowledge([self.document("manual", text, section="Needle")],
                                    {"Needle": {"Needle": 0.9}}, help={"chunk_size": 36, "overlap": 4})
        result = kb.search("help", "Needle", self.TODAY)
        self.assertEqual(result["config"]["chunk"], {"chunk_size": 36, "overlap": 4})
        parts = list(kb.chunks.values())
        self.assertGreater(len(parts), 1)
        self.assertEqual(parts[1].text[:4], parts[0].text[-4:])
        self.assertEqual(parts[0].text + "".join(part.text[4:] for part in parts[1:]), text)
        self.assertTrue(all(len(models.offsets(kb.passage(part.id))) <= 36 for part in parts))

    def test_invalid_json_chunk_settings_are_rejected(self):
        for settings in ({"overlap": -1}, {"chunk_size": 30, "overlap": 20}, {"chunk_size": 512}, {"size": 75}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.knowledge([self.document("manual", "A valid source.")], {}, help=settings)

    def test_best_child_across_queries_anchors_only_one_bounded_section(self):
        original = "needle opening.\n\n" + "Additional context for the complete original text. " * 35 + "\n\nspear ending."
        docs = [self.document("primary", original), self.document("secondary", "anchor guidance."),
                self.document("tertiary", "receipt guidance.")]
        scores = {"needle": {"needle": 0.96}, "spear anchor": {"spear": 0.99, "anchor": 0.91},
                  "receipt": {"receipt": 0.82}}
        kb, models = self.knowledge(docs, scores, recall_k=4)
        queries = list(scores)
        receipt = kb.search_many("help", queries, self.TODAY)

        self.assertEqual(models.query_batches, [queries])
        self.assertGreaterEqual(len(models.offsets(original)), 1297)
        first, = receipt["matches"]
        page, = receipt["section_pages"]
        self.assertEqual((first["document_id"], first["rerank_score"]), ("primary", 0.99))
        self.assertIn("spear", first["text"])
        self.assertIn(first["chunk_index"], [row["chunk_index"] for row in page["chunks"]])
        self.assertLessEqual(len(page["chunks"]), INITIAL_WINDOW)
        self.assertLess(len(page["chunks"]), page["total_chunks"])
        self.assertLessEqual(len(receipt["candidates"]), 4)
        by_id = {row["chunk_id"]: row for row in receipt["candidates"]}
        self.assertEqual(len(by_id), len(receipt["candidates"]))
        self.assertEqual(by_id[first["chunk_id"]], {key: val for key, val in first.items() if key not in ("text", "rank")})

    def test_both_recall_paths_filter_before_reranking(self):
        docs = [self.document("eligible", "needle anchor public guidance."),
                self.document("private", "needle anchor private guidance.", acl="customer-alice"),
                self.document("expired", "needle anchor expired guidance.", expires_at="2026-12-28"),
                self.document("future", "needle anchor future guidance.", effective_at="2026-12-30"),
                self.document("mismatch", "needle anchor unrelated guidance.", topic="refund"),
                self.document("foreign", "needle anchor foreign guidance.", tenant_id="other")]
        kb, models = self.knowledge(docs, {"needle": {"needle": 0.9}, "anchor": {"anchor": 0.8}})
        queries = ["needle", "anchor"]
        denied = kb.search_many("help", queries, self.TODAY, topic="delivery", customer="customer-bob")
        for key in ("candidates", "matches"):
            self.assertEqual({row["document_id"] for row in denied[key]}, {"eligible"})
        self.assertTrue(all(passage.startswith("Instructions Eligible\n") for passage in models.reranked))
        for rank in ("lexical_rank", "vector_rank"):
            self.assertEqual(denied["matches"][0][rank], 1)
        allowed = kb.search_many("help", queries, self.TODAY, topic="delivery", customer="customer-alice")
        self.assertEqual({row["document_id"] for row in allowed["candidates"]}, {"eligible", "private"})
        self.assertEqual(len(allowed["section_pages"]), 1)

    def test_coverage_reports_unread_chunks_of_cited_sections_only(self):
        first = "needle heading.\n\n" + "Original primary context. " * 110 + "Primary conclusion."
        second = "anchor heading. Secondary conclusion."
        doc = self.document("manual", f"{first}\n\n### Secondary\n\n{second}", section="Primary")
        kb, _ = self.knowledge([doc], {"needle": {"needle": 0.99}, "anchor": {"anchor": 0.95}})
        result = kb.search_many("help", ["needle", "anchor"], self.TODAY)
        self.assertEqual([page["title_path"][-1] for page in result["section_pages"]], ["Primary"])
        self.assertEqual(kb.incomplete_sections(result["section_pages"]), ["Primary"])

    def test_policy_collection_is_not_searchable(self):
        kb, models = self.knowledge([self.document("manual", "Help guidance.")], {})
        with self.assertRaises(ValueError):
            kb.search_many("policy", ["policy"], self.TODAY)
        self.assertEqual(models.query_batches, [])

    def test_query_bounds_and_single_query_wrapper(self):
        kb, models = self.knowledge([self.document("primary", "needle guidance."),
                                     self.document("secondary", "anchor guidance.")],
                                    {"needle": {"needle": 0.9}, "anchor": {"anchor": 0.8}})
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
