"""Regression tests for structural section identity and parent expansion."""
from datetime import date
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from rag_tool.chunks import parse_sections
from rag_tool.knowledge import ChunkConfig, Document, SupportKnowledge, chunks
from tests.test_support_batch import write_corpus


DOC = {"id": "sections", "topic": "example", "collection": "help", "title": "Manual",
       "version": "v1", "valid_from": "2026-01-01"}


class LocalSearchStub:
    @staticmethod
    def offsets(text):
        return [match.span() for match in re.finditer(r"\S", text)]

    @staticmethod
    def embed(texts, *, query=False):
        return [[1.0, 0.0] for _ in texts]

    @staticmethod
    def rerank(query, passages):
        return [float(query in passage) for passage in passages]


class SupportSectionTests(unittest.TestCase):
    def file_chunks(self, suffix, text):
        _, sections = parse_sections(text, suffix)
        doc = Document.model_validate({**DOC, "sections": sections})
        return list(chunks(doc, ChunkConfig(chunk_size=300, overlap=0), LocalSearchStub.offsets))

    def assert_distinct_parents(self, parts, expected_path):
        self.assertEqual([part.metadata()["title_path"] for part in parts], [expected_path] * len(parts))
        self.assertEqual(len({part.parent_id for part in parts}), len(parts))
        self.assertEqual(len({part.id for part in parts}), len(parts))

    def test_markdown_repeated_empty_branches_and_leaves_have_stable_ids(self):
        branch = "# Branch\n## Details\n### Step\nSame text.\n"
        second = "### Step\nAnother step.\n"
        original = self.file_chunks(".md", branch + second + branch)
        self.assertEqual([part.text for part in original], ["Same text.", "Another step.", "Same text."])
        self.assert_distinct_parents(original, ["Manual", "Branch", "Details", "Step"])

        unrelated = "# Other\n## Details\n### Step\nUnrelated.\n"
        updated = self.file_chunks(".md", branch + second + unrelated + branch)
        self.assertEqual([(part.id, part.parent_id) for part in original],
                         [(part.id, part.parent_id) for part in updated if part.text != "Unrelated."])

    def test_markdown_atx_requires_space_and_preserves_literal_hashes(self):
        preamble = "#no separator\n####### too many\n    # code"
        text = f"{preamble}\n   ##\tC# ###\t\nBody\n### Escaped \\###\nMore"
        _, sections = parse_sections(text, ".md")
        self.assertEqual([(s.parents, s.heading, s.body) for s in sections], [
            ((), "正文", preamble),
            ((), "C#", "Body"),
            (("C#",), "Escaped \\###", "More"),
        ])

    def test_markdown_fences_only_close_on_matching_marker_and_length(self):
        text = ("# Chapter\n~~~~md\n```\n## wrong marker\n~~~\n## too short\n"
                "~~~~ not a closer\n## still inside\n~~~~~\n"
                "```md\n~~~\n## still backtick fenced\n```\n## Real\nvisible text\n")
        _, sections = parse_sections(text, ".md")
        self.assertEqual([(part.parents, part.heading) for part in sections], [((), "Chapter"), (("Chapter",), "Real")])
        self.assertIn("## still backtick fenced", sections[0].body)
        self.assertEqual(sections[1].body, "visible text")

    def test_markdown_setext_levels_and_horizontal_rules_keep_source_body(self):
        text = ("Intro\r\n\r\n---\r\n\r\nTop\r\n===\r\n"
                "intro line  \r\n\tindented continuation\r\n\r\n"
                "Second line of a\r\nmultiline title\r\n--- \r\n"
                "details\r\n\r\n- - -\r\n\r\n---\r\n# End ### \r\nlast")
        _, sections = parse_sections(text, ".md")
        self.assertEqual([(s.parents, s.heading, s.body) for s in sections], [
            ((), "正文", "Intro\n\n---"),
            ((), "Top", "intro line  \n\tindented continuation"),
            (("Top",), "Second line of a\nmultiline title", "details\n\n- - -\n\n---"),
            ((), "End", "last"),
        ])

    def test_markdown_only_uses_top_level_headings_to_split_sections(self):
        body = ("- list text\n  ## list heading\n  list title\n  ===\n"
                "  ```\n  # list fence title\n"
                "\n> quote text\n> ---\n> # quoted title\n\n"
                "- lazy list item\nlazy continuation\n---\n\n"
                "    code text\n    # indented code\n    ===\n\n"
                "<!--\n# commented title\ncomment text\n===\n-->\n\n"
                "```\nfenced text\n===\n# fenced title\n```\n===")
        _, sections = parse_sections(f"# Chapter\n{body}\n\n## Valid\nvisible", ".md")
        self.assertEqual([(s.parents, s.heading, s.body) for s in sections], [
            ((), "Chapter", body),
            (("Chapter",), "Valid", "visible"),
        ])

    def test_markdown_outdented_list_and_empty_item_do_not_hide_headings(self):
        text = ("# Chapter\n- Bullet\n2. Ordered\n  ## First\nfirst body\n\n"
                "-\n\n  ## Second\nsecond body\n")
        _, sections = parse_sections(text, ".md")
        self.assertEqual([(s.parents, s.heading, s.body) for s in sections], [
            ((), "Chapter", "- Bullet\n2. Ordered"),
            (("Chapter",), "First", "first body\n\n-"),
            (("Chapter",), "Second", "second body"),
        ])

    def test_markdown_mixed_heading_styles_keep_ids_and_reset_levels(self):
        branch = "Branch\n===\n## Details\n### Step\nSame text.\n\n"
        repeated = "# Branch\nDetails\n---\n### Step\nSame text.\n\n"
        original = self.file_chunks(".md", branch + repeated)
        self.assertEqual(len(original), 2)
        self.assert_distinct_parents(original, ["Manual", "Branch", "Details", "Step"])

        unrelated = "# Other\n## Details\n### Step\nUnrelated.\n\n"
        updated = self.file_chunks(".md", repeated + unrelated + branch)
        self.assertEqual([(p.id, p.parent_id) for p in original],
                         [(p.id, p.parent_id) for p in updated if p.text == "Same text."])

    def test_html_keeps_blank_parent_headings_and_ignores_literal_heading_markers(self):
        branch = "<h1><em>Chapter</em></h1><h2></h2><h3>Step</h3><pre># not an HTML heading</pre>"
        parts = self.file_chunks(".html", branch + branch)
        self.assertEqual([part.text for part in parts], ["# not an HTML heading"] * 2)
        self.assert_distinct_parents(parts, ["Manual", "Chapter", "未命名", "Step"])
        markdown = self.file_chunks(".md", "# Chapter\n##\n### Step\ntext\n")
        self.assertEqual(markdown[0].metadata()["title_path"], ["Manual", "Chapter", "未命名", "Step"])

    def test_text_groups_inline_clauses_under_their_actual_chapter(self):
        text = "第一章 范围\n第一节 处理\n第一条：第二条规定不适用\n第一章 范围\n第一节 处理\n第一条：原文乙。\n"
        parts = self.file_chunks(".txt", text)
        self.assertEqual([part.text for part in parts], ["第二条规定不适用", "原文乙。"])
        self.assert_distinct_parents(parts, ["Manual", "第一章 范围", "第一节 处理", "第一条"])

    def test_python_uses_actual_ast_scope_even_when_classes_and_functions_repeat(self):
        branch = ("class Policy:\n    class Rules:\n        def step(self):\n"
                  "            def detail():\n                return 42\n            return detail()\n")
        original = self.file_chunks(".py", branch + branch)
        self.assertEqual(len(original), 4)
        self.assert_distinct_parents(original[::2], ["Manual", "Policy", "Rules", "step"])
        self.assert_distinct_parents(original[1::2], ["Manual", "Policy", "Rules", "step", "detail"])
        self.assertEqual([part.text for part in original[1::2]], ["def detail():\n                return 42"] * 2)
        unrelated = "class Other:\n    def detail(self):\n        return 23\n"
        updated = self.file_chunks(".py", branch + unrelated + branch)
        self.assertEqual([part.id for part in original], [part.id for part in updated if "23" not in part.text])

    def test_inline_sections_count_occurrences_only_among_same_title_and_parent(self):
        repeated = {"parents": ["Branch"], "heading": "Step", "body": "Same text."}
        separate = {**repeated, "parents": ["Other"], "body": "Other branch."}
        original = Document.model_validate({**DOC, "sections": [repeated, repeated]})
        updated = Document.model_validate({**DOC, "sections": [separate, repeated, repeated]})
        config = ChunkConfig(chunk_size=300, overlap=0)
        original_parts = list(chunks(original, config, LocalSearchStub.offsets))
        self.assert_distinct_parents(original_parts, ["Manual", "Branch", "Step"])
        self.assertEqual([part.id for part in original_parts],
                         [part.id for part in list(chunks(updated, config, LocalSearchStub.offsets))[1:]])

    def test_untitled_inline_parent_id_differs_from_literal_display_label(self):
        sections = [{"parents": [title], "heading": "Step", "body": "Same text."} for title in ("", "未命名")]
        doc = Document.model_validate({**DOC, "sections": sections})
        parts = list(chunks(doc, ChunkConfig(chunk_size=300, overlap=0), LocalSearchStub.offsets))
        self.assert_distinct_parents(parts, ["Manual", "未命名", "Step"])

    def test_search_and_cursor_stay_in_the_original_same_named_section(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "waybills.json").write_text("[]", encoding="utf-8")
        bodies = {fruit: f"{fruit} evidence!\n\n" + (f"Context for {fruit}. " * 16).strip()
                  for fruit in ("apricot", "boysenberry")}
        sections = "\n\n".join(f"### Chapter\n\n#### Step\n\n{body}" for body in bodies.values())
        write_corpus(root, [({"collection": "help", "heading": "Manual", "id": "sections", "topic": "example"},
                             sections)])
        kb = SupportKnowledge(root=root, models=LocalSearchStub())
        self.addCleanup(kb.db.close)
        parent_ids = set()
        for fruit, body in bodies.items():
            with self.subTest(fruit=fruit):
                result = kb.search("help", f"{fruit} evidence!", date(2026, 12, 29))
                match, = result["matches"]
                parent_ids.add(match["parent_id"])
                self.assertEqual(match["title_path"], ["Manual", "Chapter", "Step"])
                self.assertNotEqual(match["text"], body)
                page, = result["section_pages"]
                self.assertEqual(page["parent_id"], match["parent_id"])
                self.assertTrue(all(fruit in row["text"] for row in page["chunks"]))
                next_index = page["end_index"] + 1
                self.assertLess(next_index, page["total_chunks"])
                following = kb.read_section(result, page["parent_id"], next_index, next_index)
                self.assertIn(fruit, following["section_pages"][0]["chunks"][0]["text"])
        self.assertEqual(len(parent_ids), 2)
