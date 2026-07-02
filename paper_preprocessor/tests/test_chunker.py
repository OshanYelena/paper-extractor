import unittest

from paper_preprocessor.config import PipelineConfig
from paper_preprocessor.models import Section, TextBlock
from paper_preprocessor.structure.chunker import generate_chunks


def make_block(block_id, page, text):
    return TextBlock(
        block_id=block_id,
        page=page,
        text=text,
        bbox=[50, 50, 500, 65],
        font_size=9.5,
        reading_order=0,
    )


class TestChunker(unittest.TestCase):
    def setUp(self):
        self.config = PipelineConfig(MAX_CHUNK_CHARS=100, CHUNK_OVERLAP_CHARS=20)

    def test_single_small_section_produces_one_chunk(self):
        blocks = [make_block("b1", 1, "Short paragraph.")]
        cleaned = {"b1": "Short paragraph."}
        section = Section(
            section_id="sec_001", heading_text="Intro", normalized_label="motivation",
            start_page=1, end_page=1, source_block_ids=["b1"],
        )
        chunks = generate_chunks([section], blocks, cleaned, [], [], [], self.config)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].section_id, "sec_001")

    def test_respects_max_chunk_chars(self):
        long_text = "word " * 40  # 200 chars, > MAX_CHUNK_CHARS=100
        blocks = [make_block("b1", 1, long_text)]
        cleaned = {"b1": long_text.strip()}
        section = Section(
            section_id="sec_001", heading_text="Method", normalized_label="proposed_method",
            start_page=1, end_page=1, source_block_ids=["b1"],
        )
        chunks = generate_chunks([section], blocks, cleaned, [], [], [], self.config)
        for c in chunks:
            self.assertLessEqual(len(c.text), self.config.MAX_CHUNK_CHARS)

    def test_multiple_blocks_grouped_until_limit(self):
        blocks = [make_block(f"b{i}", 1, "x" * 30) for i in range(5)]
        cleaned = {f"b{i}": "x" * 30 for i in range(5)}
        section = Section(
            section_id="sec_001", heading_text="Results", normalized_label="results",
            start_page=1, end_page=1, source_block_ids=[f"b{i}" for i in range(5)],
        )
        chunks = generate_chunks([section], blocks, cleaned, [], [], [], self.config)
        # 5 blocks of 30 chars each: should NOT all be in a single 100-char chunk.
        self.assertGreater(len(chunks), 1)
        total_source_blocks = sum(len(c.source_block_ids) for c in chunks)
        self.assertEqual(total_source_blocks, 5)

    def test_empty_cleaned_text_is_skipped(self):
        blocks = [make_block("b1", 1, "some text")]
        cleaned = {"b1": ""}  # e.g. stripped as a repeated header/footer
        section = Section(
            section_id="sec_001", heading_text="Header", normalized_label="other",
            start_page=1, end_page=1, source_block_ids=["b1"],
        )
        chunks = generate_chunks([section], blocks, cleaned, [], [], [], self.config)
        self.assertEqual(len(chunks), 0)

    def test_chunk_source_block_ids_are_traceable(self):
        blocks = [make_block("b1", 1, "text one"), make_block("b2", 1, "text two")]
        cleaned = {"b1": "text one", "b2": "text two"}
        section = Section(
            section_id="sec_001", heading_text="Discussion", normalized_label="results",
            start_page=1, end_page=1, source_block_ids=["b1", "b2"],
        )
        chunks = generate_chunks([section], blocks, cleaned, [], [], [], self.config)
        all_source_ids = set()
        for c in chunks:
            all_source_ids.update(c.source_block_ids)
        self.assertEqual(all_source_ids, {"b1", "b2"})

    def test_child_sections_are_included(self):
        child_block = make_block("c1", 2, "child section text")
        parent = Section(
            section_id="sec_001", heading_text="Parent", normalized_label="proposed_method",
            start_page=1, end_page=2, source_block_ids=[],
            child_sections=[
                Section(
                    section_id="sec_002", heading_text="Child", normalized_label="technical_details",
                    start_page=2, end_page=2, source_block_ids=["c1"],
                )
            ],
        )
        cleaned = {"c1": "child section text"}
        chunks = generate_chunks([parent], [child_block], cleaned, [], [], [], self.config)
        section_ids = {c.section_id for c in chunks}
        self.assertIn("sec_002", section_ids)


if __name__ == "__main__":
    unittest.main()
