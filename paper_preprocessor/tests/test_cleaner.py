import unittest

from paper_preprocessor.cleaners.text_cleaner import (
    clean_block_text,
    fix_hyphenation,
    merge_broken_lines,
    normalize_whitespace,
    remove_duplicated_lines,
    strip_page_number_lines,
)


class TestHyphenation(unittest.TestCase):
    def test_fixes_split_word(self):
        self.assertEqual(fix_hyphenation("infor-\nmation"), "information")

    def test_leaves_normal_hyphen_alone(self):
        # A hyphen NOT at a line break (e.g. "state-of-the-art") must survive untouched.
        text = "state-of-the-art results"
        self.assertEqual(fix_hyphenation(text), text)

    def test_multiple_hyphenations(self):
        text = "self-\nsupervised learn-\ning"
        self.assertEqual(fix_hyphenation(text), "self-supervised learning")


class TestMergeBrokenLines(unittest.TestCase):
    def test_merges_mid_sentence_break(self):
        text = "This is a sentence that\nwraps across a line."
        self.assertEqual(merge_broken_lines(text), "This is a sentence that wraps across a line.")

    def test_preserves_paragraph_break(self):
        text = "First paragraph.\n\nSecond paragraph."
        self.assertIn("\n\n", merge_broken_lines(text))

    def test_preserves_break_after_sentence_punctuation(self):
        text = "End of sentence.\nStart of new one."
        self.assertIn("\n", merge_broken_lines(text))


class TestWhitespaceNormalization(unittest.TestCase):
    def test_collapses_multiple_spaces(self):
        self.assertEqual(normalize_whitespace("a    b"), "a b")

    def test_collapses_excess_blank_lines(self):
        result = normalize_whitespace("a\n\n\n\n\nb")
        self.assertEqual(result, "a\n\nb")


class TestDuplicateLineRemoval(unittest.TestCase):
    def test_removes_consecutive_duplicates(self):
        text = "Header\nHeader\nBody text"
        self.assertEqual(remove_duplicated_lines(text), "Header\nBody text")

    def test_keeps_non_consecutive_repeats(self):
        text = "A\nB\nA"
        self.assertEqual(remove_duplicated_lines(text), "A\nB\nA")


class TestPageNumberStripping(unittest.TestCase):
    def test_strips_bare_number_line(self):
        text = "Some content\n42\nMore content"
        result = strip_page_number_lines(text)
        self.assertNotIn("42", result)

    def test_keeps_numbers_within_content(self):
        text = "We improved accuracy by 42 percent"
        self.assertIn("42", strip_page_number_lines(text))


class TestCleanBlockText(unittest.TestCase):
    def test_full_pipeline_preserves_numeric_values(self):
        original = "The model achieves an F1 score of 76.8 on the benchmark."
        cleaned = clean_block_text(original)
        self.assertIn("76.8", cleaned)

    def test_full_pipeline_preserves_citation_markers(self):
        original = "This has been shown before [12] and by (Smith et al., 2020)."
        cleaned = clean_block_text(original)
        self.assertIn("[12]", cleaned)
        self.assertIn("(Smith et al., 2020)", cleaned)


if __name__ == "__main__":
    unittest.main()
