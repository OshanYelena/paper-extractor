import unittest

from paper_preprocessor.config import DEFAULT_CONFIG
from paper_preprocessor.models import PageExtraction, TextBlock
from paper_preprocessor.structure.heading_detector import (
    _match_known_heading,
    _numbering_level,
    detect_headings,
)


def make_block(block_id, page, text, font_size=9.0, is_bold=False, bbox=None, reading_order=0):
    return TextBlock(
        block_id=block_id,
        page=page,
        text=text,
        bbox=bbox or [50, 50 + reading_order * 20, 500, 65 + reading_order * 20],
        font_size=font_size,
        is_bold=is_bold,
        reading_order=reading_order,
    )


def make_page(page_num, blocks, height=800.0, width=600.0):
    return PageExtraction(
        page=page_num,
        width=width,
        height=height,
        blocks=blocks,
        raw_text="\n".join(b.text for b in blocks),
    )


class TestNumberingLevel(unittest.TestCase):
    def test_top_level_numbering(self):
        self.assertEqual(_numbering_level("1. Introduction"), 1)

    def test_subsection_numbering(self):
        self.assertEqual(_numbering_level("1.1 Architecture"), 2)

    def test_deep_subsection_numbering(self):
        self.assertEqual(_numbering_level("2.3.1 Details"), 3)

    def test_no_numbering_returns_none(self):
        self.assertIsNone(_numbering_level("Introduction"))

    def test_does_not_consume_heading_text(self):
        # Regression test: an earlier bug consumed the first letter of the
        # heading when stripping the numbering prefix.
        label = _match_known_heading("1. Introduction", DEFAULT_CONFIG)
        self.assertEqual(label, "motivation")


class TestKnownHeadingMatch(unittest.TestCase):
    def test_matches_exact_known_heading(self):
        self.assertEqual(_match_known_heading("Proposed Method", DEFAULT_CONFIG), "proposed_method")

    def test_matches_numbered_known_heading(self):
        self.assertEqual(_match_known_heading("3. Proposed Method", DEFAULT_CONFIG), "proposed_method")

    def test_unknown_heading_returns_none(self):
        self.assertIsNone(_match_known_heading("Random Section Title", DEFAULT_CONFIG))

    def test_does_not_false_positive_on_isolated_word(self):
        # "method" alone should not match "3.2 Technical Details" via loose word matching.
        self.assertIsNone(_match_known_heading("Technical Details", DEFAULT_CONFIG))


class TestDetectHeadings(unittest.TestCase):
    def test_detects_numbered_bold_heading(self):
        blocks = [
            make_block("p1_b1", 1, "1. Introduction", font_size=13, is_bold=True, reading_order=0),
            make_block("p1_b2", 1, "Body paragraph text that is not a heading at all here.",
                       font_size=9.5, is_bold=False, reading_order=1),
        ]
        pages = [make_page(1, blocks)]
        headings = detect_headings(pages, DEFAULT_CONFIG)
        self.assertEqual(len(headings), 1)
        self.assertEqual(headings[0].text, "1. Introduction")
        self.assertEqual(headings[0].normalized_label, "motivation")

    def test_filters_leading_title_and_author_lines(self):
        blocks = [
            make_block("p1_b1", 1, "A Very Long Paper Title About Retrieval", font_size=16, is_bold=True, reading_order=0),
            make_block("p1_b2", 1, "Jane Smith, John Doe", font_size=11, is_bold=False, reading_order=1),
            make_block("p1_b3", 1, "1. Introduction", font_size=13, is_bold=True, reading_order=2),
        ]
        pages = [make_page(1, blocks)]
        headings = detect_headings(pages, DEFAULT_CONFIG)
        texts = [h.text for h in headings]
        self.assertNotIn("A Very Long Paper Title About Retrieval", texts)
        self.assertIn("1. Introduction", texts)

    def test_ignores_multiline_blocks(self):
        blocks = [
            make_block("p1_b1", 1, "This is a\nmultiline block that should not be a heading",
                       font_size=13, is_bold=True, reading_order=0),
        ]
        pages = [make_page(1, blocks)]
        headings = detect_headings(pages, DEFAULT_CONFIG)
        self.assertEqual(len(headings), 0)

    def test_no_headings_in_plain_body_text(self):
        blocks = [
            make_block("p1_b1", 1, "Just a normal paragraph of body text.", font_size=9.5, reading_order=0),
        ]
        pages = [make_page(1, blocks)]
        headings = detect_headings(pages, DEFAULT_CONFIG)
        self.assertEqual(len(headings), 0)


if __name__ == "__main__":
    unittest.main()
