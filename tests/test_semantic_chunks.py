"""Semantic units used by support retrieval and cursor reads."""
import re
import unittest

from rag_tool.chunks import parse_sections, semantic_chunks


def char_offsets(text):
    return [match.span() for match in re.finditer(r"\S", text)]


class SemanticChunkTests(unittest.TestCase):
    def assert_chunks(self, text, expected, size=200):
        parts = list(semantic_chunks(text, size, char_offsets, overlap=0))
        self.assertEqual(parts, expected)
        cursor = 0
        for part in parts:
            self.assertTrue(part.strip())
            self.assertLessEqual(len(char_offsets(part)), size)
            start = text.find(part, cursor)
            self.assertGreaterEqual(start, cursor)  # Each chunk is a later, contiguous source slice.
            self.assertFalse(text[cursor:start].strip())
            cursor = start + len(part)
        self.assertFalse(text[cursor:].strip())

    def test_distinct_semantic_units_remain_separate_even_when_they_could_fit_together(self):
        paragraph = "A condition on line one\nand its conclusion on line two."
        items = ("1. First requirement\n   Continuation with its exception\n"
                 "\n   - Nested requirement\n\n2. Second requirement")
        clauses = "（一）材料有效。\n（二）材料齐全。"
        bullets = "所需材料：\n- Evidence\n- Receipt"
        table = "| 条件 | 结论 |\n| :--- | ---: |\n| 已签字 | 可受理 |"
        fence = "~~~~md\nA literal heading follows.\n\n## Fake heading\n~~~\n~~~~~"
        text = f"# Real heading\n{paragraph}\n\n{items}\n\n{clauses}\n\n{bullets}\n\n{table}\n\n{fence}"
        _, sections = parse_sections(text, ".md")
        self.assertEqual([section.heading for section in sections], ["Real heading"])
        self.assert_chunks(sections[0].body, [paragraph, items, clauses, bullets, table, fence])

    def test_micro_titles_attach_to_following_content_without_capturing_the_previous_paragraph(self):
        parts = ["一般情况。", "【适用范围】\n\n本规则适用于新申请。", "**例外情况**\n- 资料不全\n- 审核未完成", "以上均需核验。"]
        self.assert_chunks("\n".join(parts[:-1]) + "\n\n" + parts[-1], parts)

    def test_micro_title_stays_with_first_sentence_of_oversized_paragraph(self):
        self.assert_chunks("【范围】\n先登记。后续步骤待复核。", ["【范围】\n先登记。", "后续步骤待复核。"], size=8)
        self.assert_chunks("【范围】\n先登记。后续步骤待复核。", ["【范围】\n先登记。", "后续步骤待复核。"], size=12)

    def test_oversized_paragraph_uses_chinese_and_ascii_sentence_ends(self):
        self.assert_chunks("甲方完成；乙方复核。最终确认！", ["甲方完成；", "乙方复核。", "最终确认！"], size=6)
        self.assert_chunks("Cost is 3.5. File it! Keep it?", ["Cost is 3.5.", "File it!", "Keep it?"], size=10)

    def test_hard_limit_used_only_for_an_oversized_sentence(self):
        self.assert_chunks("First.\nabcdefghijkl.\nLast.", ["First.", "abcdef", "ghijkl", ".\nLast."], size=6)

    def test_isolated_token_counts_are_checked_again_after_a_hard_split(self):
        def offsets(text):
            if text == "ab":
                return [(0, 1), (0, 1), (1, 2)]
            if text == "abcde":
                return [(0, 1), (1, 2), (2, 5)]
            return char_offsets(text)

        self.assertEqual(list(semantic_chunks("abcde", 2, offsets, overlap=0)), ["a", "bc", "de"])

    def test_over_budget_lists_keep_logical_items_and_indentation(self):
        part1 = "1. Alpha\n   continues"
        part2 = "2. Bravo\n   - Nested"
        part3 = "3. Charlie"
        self.assert_chunks(f"{part1}\n\n{part2}\n{part3}", [part1, part2, part3], size=18)
        self.assert_chunks("（一）这是首项\n（二）这是次项\n（三）这是末项",
                           ["（一）这是首项", "（二）这是次项", "（三）这是末项"], size=8)
        self.assert_chunks("- Long item\n  Detail.\n  Result.", ["- Long item", "  Detail.", "  Result."], size=9)

    def test_over_budget_tables_split_at_rows_and_keep_header_with_separator(self):
        header = "Key | Value\n--- | ---"
        row1 = "a | alpha"
        row2 = "b | bravo"
        self.assert_chunks(f"{header}\n{row1}\n{row2}", [f"{header}\n{row1}", row2], size=23)
        self.assert_chunks(f"{header}\n{row1}", ["Key | Value", "--- | ---", row1], size=9)

    def test_oversized_fence_splits_at_code_lines_without_synthetic_markers(self):
        fence = "~~~\nabc\n\nxyz\nendfoo\n~~~"
        self.assert_chunks(fence, ["~~~\nabc\n\nxyz", "endfoo\n~~~"], size=9)
        self.assert_chunks("```\n\n- not a list\n\n## not a heading", ["```\n\n- not a list\n\n## not a heading"])

    def test_repeated_units_keep_both_source_occurrences(self):
        self.assert_chunks("Repeated paragraph.\n\nRepeated paragraph.", ["Repeated paragraph."] * 2)

    def test_overlap_only_carries_source_text_within_an_oversized_block(self):
        text = "Start.\n\nabcdefghijklmnop\n\nEnd."
        self.assertEqual(list(semantic_chunks(text, 7, char_offsets, overlap=2)),
                         ["Start.", "abcde", "defghij", "ijklmno", "nop", "End."])
        self.assertEqual(list(semantic_chunks(text, 7, char_offsets, overlap=0)),
                         ["Start.", "abcdefg", "hijklmn", "op", "End."])

    def test_blank_input_and_nonpositive_budget(self):
        self.assert_chunks(" \t\n\n", [])
        with self.assertRaises(ValueError):
            list(semantic_chunks("paragraph", 0, char_offsets, overlap=0))


if __name__ == "__main__":
    unittest.main()
