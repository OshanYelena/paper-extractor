import json
import unittest

from paper_preprocessor.models import PaperMetadata, QualityReport, RawExtraction, PDFLoadResult
from paper_preprocessor.quality.faithfulness import (
    numeric_consistency,
    score_faithfulness,
    text_similarity,
    unsupported_additions,
)
from paper_preprocessor.quality.metrics import metadata_score
from paper_preprocessor.quality.quality_report import WEIGHTS


class TestNumericConsistency(unittest.TestCase):
    def test_identical_numbers_score_perfectly(self):
        score, missing = numeric_consistency("F1 score of 76.8", "F1 score of 76.8")
        self.assertEqual(score, 1.0)
        self.assertEqual(missing, [])

    def test_missing_number_detected(self):
        score, missing = numeric_consistency("accuracy improved by 42 percent", "accuracy improved")
        self.assertLess(score, 1.0)
        self.assertIn("42", missing)

    def test_no_numbers_in_original_is_trivially_consistent(self):
        score, missing = numeric_consistency("no numbers here", "still no numbers")
        self.assertEqual(score, 1.0)


class TestUnsupportedAdditions(unittest.TestCase):
    def test_detects_new_number(self):
        additions = unsupported_additions("we tested it", "we tested it 37 times")
        self.assertIn("37", additions)

    def test_no_additions_when_faithful(self):
        additions = unsupported_additions("F1 of 76.8", "F1 score of 76.8")
        self.assertEqual(additions, [])


class TestTextSimilarity(unittest.TestCase):
    def test_identical_text_scores_one(self):
        self.assertEqual(text_similarity("hello world", "hello world"), 1.0)

    def test_very_different_text_scores_low(self):
        self.assertLess(text_similarity("hello world", "completely unrelated content here"), 0.5)


class TestFaithfulnessComposite(unittest.TestCase):
    def test_faithful_repair_scores_high(self):
        original = "The model achieves 76.8 F1 on the benchmark [12]."
        revised = "The model achieves 76.8 F1 on the benchmark [12]."
        result = score_faithfulness(original, revised)
        self.assertGreater(result.overall_score, 0.9)

    def test_hallucinated_content_scores_low(self):
        original = "The model achieves 76.8 F1 on the benchmark."
        revised = "The model achieves 99.9 F1 on a brand new benchmark with 500 examples."
        result = score_faithfulness(original, revised)
        self.assertLess(result.overall_score, 0.75)


class TestQualityWeighting(unittest.TestCase):
    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0, places=6)

    def test_metadata_score_full_when_all_fields_present(self):
        meta = PaperMetadata(
            title="A Paper", authors=["A. Author"], abstract="An abstract.",
            keywords=["x"], year="2024", doi="10.1234/abc", arxiv_id="2401.00001",
            field_confidences={
                "title": 1.0, "authors": 1.0, "abstract": 1.0,
                "year": 1.0, "doi": 1.0, "arxiv_id": 1.0, "keywords": 1.0,
            },
        )
        score, _ = metadata_score(meta)
        self.assertAlmostEqual(score, 1.0, places=3)

    def test_metadata_score_zero_when_empty(self):
        meta = PaperMetadata()
        score, _ = metadata_score(meta)
        self.assertEqual(score, 0.0)


class TestJSONSerialization(unittest.TestCase):
    def test_quality_report_round_trips_through_json(self):
        report = QualityReport(
            paper_id="paper_001",
            overall_quality_score=87.5,
            text_extraction_score=0.9,
            layout_score=0.8,
            section_detection_score=0.85,
            semantic_mapping_score=0.8,
            table_extraction_score=0.7,
            figure_caption_score=0.8,
            equation_extraction_score=0.7,
            metadata_score=0.9,
            source_traceability_score=0.95,
            llm_faithfulness_score=1.0,
            warnings=["example warning"],
        )
        data = json.loads(report.model_dump_json())
        self.assertEqual(data["paper_id"], "paper_001")
        self.assertEqual(data["overall_quality_score"], 87.5)
        restored = QualityReport(**data)
        self.assertEqual(restored, report)

    def test_raw_extraction_round_trips_through_json(self):
        load_result = PDFLoadResult(
            paper_id="paper_001", file_name="x.pdf", file_path="/tmp/x.pdf",
            file_hash="abc123", page_count=1, is_scanned=False, file_size_bytes=1024,
        )
        raw = RawExtraction(paper_id="paper_001", load_result=load_result, pages=[], total_blocks=0, total_chars=0)
        data = json.loads(raw.model_dump_json())
        restored = RawExtraction(**data)
        self.assertEqual(restored.paper_id, "paper_001")
        self.assertEqual(restored.load_result.file_hash, "abc123")


if __name__ == "__main__":
    unittest.main()
