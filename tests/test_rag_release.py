import csv
from datetime import date
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rag_tool import knowledge
from tests.test_support_batch import BatchSearchModels, write_corpus


class RAGReleaseTests(unittest.TestCase):
    today = date(2026, 12, 30)

    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory()))
        self.root = base / "help"
        self.root.mkdir()
        self.index = base / ".business-state" / "help.sqlite3"
        self.config = base / "rag.json"
        self.config.write_text("{}", encoding="utf-8")
        self.models = BatchSearchModels({"needle": {"needle": 0.9}})
        self.kwargs = {"root": self.root, "index_path": self.index, "models": self.models}
        write_corpus(self.root, [({"collection": "help", "id": "manual", "heading": "Manual", "topic": "delivery"},
                                  "### Instructions\n\nneedle original guidance.")])

    def build(self):
        return knowledge.build_index(self.config, **self.kwargs)

    def open(self, **options):
        kb = knowledge.SupportKnowledge.open_prebuilt(self.config, **self.kwargs, **options)
        self.addCleanup(kb.close)
        return kb

    def search(self, kb, **options):
        return kb.search("help", "needle", self.today, **options)

    def edit_help(self, old, new):
        path = self.root / "help.md"
        path.write_text(path.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")

    def test_missing_release_requires_explicit_build_and_keeps_disabled_handle(self):
        with patch.object(knowledge, "_compile", side_effect=AssertionError("unexpected build")):
            with self.assertRaisesRegex(knowledge.RAGSetupError, "python -m rag_tool build"):
                self.open()
            kb = self.open(allow_unavailable=True)
            self.assertEqual((kb.root, kb.tenant_id), (self.root, knowledge.DEFAULT_TENANT))
            self.assertFalse(kb.ready)
            self.assertFalse(kb.refresh_if_changed())
            with self.assertRaisesRegex(knowledge.RAGSetupError, "python -m rag_tool build"):
                self.search(kb)
        self.assertFalse(self.index.exists())
        self.build()
        with patch.object(knowledge, "build_index", side_effect=AssertionError("unexpected rebuild")):
            self.assertTrue(kb.refresh_if_changed())
            self.assertTrue(kb.ready)
            self.assertEqual(self.search(kb)["matches"][0]["document_id"], "manual")

    def test_prebuilt_open_and_lookups_never_build_or_read_unchanged_sources(self):
        self.build()
        with (patch.object(knowledge, "_compile", side_effect=AssertionError("unexpected build")),
              patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected source read")),
              patch.object(self.models, "embed", wraps=self.models.embed) as embed):
            kb = self.open()
            self.assertTrue(kb.db.readonly("main"))
            self.assertTrue(kb.ready)
            self.assertFalse(kb.refresh_if_changed())
            self.assertEqual(embed.call_count, 0)
            receipt = self.search(kb)
            kb.validate_retrieval(receipt, None)
            embed.assert_called_once_with(["needle"], query=True)
        self.assertEqual(receipt["matches"][0]["lexical_rank"], 1)
        self.assertEqual(receipt["matches"][0]["vector_rank"], 1)
        self.assertEqual(receipt["matches"][0]["source_uri"], "data/knowledge/help/help.md#manual")

    def test_model_revision_mismatch_requires_explicit_rebuild(self):
        self.build()
        name, _ = knowledge.MODELS["embedding"]
        with (patch.dict(knowledge.MODELS, {"embedding": (name, "new-revision")}),
              patch.object(knowledge, "_compile", side_effect=AssertionError("unexpected build"))):
            with self.assertRaisesRegex(knowledge.RAGSetupError, "python -m rag_tool build"):
                self.open()
            kb = self.open(allow_unavailable=True)
            self.assertFalse(kb.ready)

    def test_legacy_index_requires_explicit_rebuild_for_new_citations(self):
        self.build()
        db = sqlite3.connect(self.index)
        try:
            with db:
                db.execute("UPDATE manifest SET data = json_set(data, '$.version', 1)")
                db.execute("UPDATE documents SET data = json_set(data, '$.source', 'data/support/help.md#manual')")
        finally:
            db.close()
        with (patch.object(knowledge, "build_index", side_effect=AssertionError("unexpected rebuild")),
              self.assertRaisesRegex(knowledge.RAGSetupError, "python -m rag_tool build")):
            self.open()
        self.build()
        self.assertEqual(self.search(self.open())["matches"][0]["source_uri"], "data/knowledge/help/help.md#manual")

    def test_policy_only_changes_do_not_rebuild_or_invalidate_help(self):
        self.build()
        kb = self.open()
        receipt = self.search(kb)
        old_inode = self.index.stat().st_ino
        policy_root = self.root.with_name("policy")
        policy_root.mkdir()
        (policy_root / "policy.md").write_text("new policy wording", encoding="utf-8")
        with (policy_root / "publication.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(knowledge.PUBLICATION_COLUMNS)
            writer.writerow(["policy", "New version", "unrelated-policy", "claims", "v2",
                             "2026-12-30", "", "logistics", "public"])
        with patch.object(knowledge, "build_index", side_effect=AssertionError("unexpected rebuild")):
            kb.validate_retrieval(receipt, None)
            self.assertTrue(kb.ready)
            self.assertFalse(kb.refresh_if_changed())
            self.assertEqual(self.search(kb), receipt)
        self.assertEqual(self.index.stat().st_ino, old_inode)

    def test_changed_help_refuses_queries_until_explicit_boundary_refresh(self):
        self.build()
        kb = self.open()
        old_db = kb.db
        old = self.search(kb)
        self.edit_help("original", "updated")
        with patch.object(knowledge, "build_index", side_effect=AssertionError("query attempted rebuild")):
            self.assertFalse(kb.ready)
            with self.assertRaisesRegex(ValueError, "帮助正文已变更"):
                self.search(kb)
            with self.assertRaises(ValueError):
                kb.validate_retrieval(old, None)
        self.assertEqual(self.models.query_batches, [["needle"]])
        self.assertTrue(kb.refresh_if_changed())
        self.assertTrue(kb.ready)
        self.assertIsNot(kb.db, old_db)
        self.assertIn("updated", self.search(kb)["matches"][0]["text"])
        with self.assertRaisesRegex(ValueError, "历史资料已变更"):
            kb.validate_retrieval(old, None)
        self.assertFalse(kb.refresh_if_changed())

    def test_acl_revocation_fails_closed_before_and_after_refresh(self):
        self.build()
        kb = self.open()
        receipt = self.search(kb, customer="customer-bob")
        publication = self.root / "publication.csv"
        publication.write_text(publication.read_text(encoding="utf-8").replace("public", "customer-alice"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "帮助发布元数据已变更"):
            kb.validate_retrieval(receipt, "customer-bob")
        self.assertTrue(kb.refresh_if_changed())
        with self.assertRaisesRegex(ValueError, "当前无权访问"):
            kb.validate_retrieval(receipt, "customer-bob")
        self.assertFalse(self.search(kb, customer="customer-bob")["candidates"])
        self.assertTrue(self.search(kb, customer="customer-alice")["matches"])

    def test_effective_config_change_is_applied_but_formatting_only_is_ignored(self):
        self.build()
        kb = self.open()
        self.config.write_text("{\n}\n", encoding="utf-8")
        self.assertFalse(kb.refresh_if_changed())
        self.config.write_text('{"help": {"chunk_size": 75}, "min_score": 0.95}', encoding="utf-8")
        self.assertFalse(kb.ready)
        self.assertTrue(kb.refresh_if_changed())
        receipt = self.search(kb)
        self.assertEqual(receipt["config"]["chunk"]["chunk_size"], 75)
        self.assertEqual(receipt["config"]["min_score"], 0.95)
        self.assertFalse(receipt["matches"])

    def test_failed_rebuild_keeps_previous_artifact_but_blocks_stale_results(self):
        self.build()
        kb = self.open()
        old_db = kb.db
        old_bytes = self.index.read_bytes()
        self.edit_help("## Manual", "## Unpublished")
        with self.assertRaisesRegex(knowledge.RAGSetupError, "发布元数据不匹配"):
            kb.refresh_if_changed()
        self.assertFalse(kb.ready)
        self.assertIs(kb.db, old_db)
        self.assertEqual(self.index.read_bytes(), old_bytes)
        self.assertEqual(list(self.index.parent.iterdir()), [self.index])
        with patch.object(knowledge, "build_index", side_effect=AssertionError("unchanged failure retried")):
            self.assertFalse(kb.refresh_if_changed())
            with self.assertRaises(ValueError):
                self.search(kb)
        self.edit_help("## Unpublished", "## Manual")
        self.edit_help("original", "repaired")
        self.assertTrue(kb.refresh_if_changed())
        self.assertIn("repaired", self.search(kb)["matches"][0]["text"])

    def test_refresh_does_not_swap_to_stale_external_release_when_rebuild_fails(self):
        self.build()
        kb = self.open()
        old_db = kb.db
        external = self.index.with_suffix(".replacement")
        external.write_bytes(self.index.read_bytes())
        external.replace(self.index)
        self.edit_help("## Manual", "## Unpublished")
        with self.assertRaises(knowledge.RAGSetupError):
            kb.refresh_if_changed()
        self.assertIs(kb.db, old_db)
        self.assertFalse(kb.ready)

    def test_model_failure_is_reported_as_setup_error_and_keeps_release(self):
        self.build()
        kb = self.open()
        old_inode = self.index.stat().st_ino
        self.edit_help("original", "updated")
        with patch.object(self.models, "embed", side_effect=RuntimeError("model failed")):
            with self.assertRaisesRegex(knowledge.RAGSetupError, "model failed"):
                kb.refresh_if_changed()
        self.assertEqual(self.index.stat().st_ino, old_inode)
        self.assertFalse(kb.ready)
        self.build()
        self.assertTrue(kb.refresh_if_changed())
        self.assertTrue(kb.ready)

    def test_refresh_uses_already_rebuilt_matching_release(self):
        self.build()
        kb = self.open()
        self.edit_help("original", "offline published")
        self.build()
        with patch.object(knowledge, "build_index", side_effect=AssertionError("unexpected rebuild")):
            self.assertTrue(kb.refresh_if_changed())
        self.assertIn("offline published", self.search(kb)["matches"][0]["text"])
