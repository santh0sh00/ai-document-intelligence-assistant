import os
import unittest

from src.info_extractor import extract_key_information
from src.llm_client import chat_completion
from src.rag_pipeline import DocumentRAG
from src.summarizer import generate_summary
from src.utils import chunk_text


class ChunkingTests(unittest.TestCase):
    def test_recursive_sentence_chunking(self) -> None:
        text = (
            "This is the first sentence. This is the second sentence. "
            "This is the third sentence. This is the fourth sentence."
        )

        chunks = chunk_text(text, chunk_size=40, overlap=8)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(len(chunk) <= 55 for chunk in chunks))


class LLMClientTests(unittest.TestCase):
    def test_chat_completion_uses_fallback_without_api_key(self) -> None:
        os.environ.pop("OPENAI_API_KEY", None)
        os.environ.pop("GROK_API_KEY", None)

        response = chat_completion(
            "system prompt",
            "user prompt",
            fallback="fallback response",
        )

        self.assertEqual(response, "fallback response")


class ExtractionAndQATests(unittest.TestCase):
    def test_extraction_finds_content_without_llm(self) -> None:
        text = (
            "On March 3, 2025, Alice Johnson met with the City of Seattle team "
            "to review the project budget for the new transit hub in Portland."
        )

        result = extract_key_information(text)

        self.assertIn("2025", result["dates"])
        self.assertTrue(any("Alice" in item or "Johnson" in item for item in result["names"]))
        self.assertTrue(result["locations"])
        self.assertTrue(result["keywords"])

    def test_summary_uses_heuristics_when_llm_is_unavailable(self) -> None:
        text = (
            "The quarterly review covered staffing changes, budget adjustments, and "
            "the launch of a new customer portal. The team agreed to publish the "
            "results by April 10, 2025."
        )

        summary = generate_summary(text)

        self.assertIn("review", summary.lower())
        self.assertTrue(len(summary) > 20)

    def test_rag_falls_back_to_heuristic_answering(self) -> None:
        rag = DocumentRAG()
        rag.build_index("Alice Johnson met with the City of Seattle team on March 3, 2025.")

        answer = rag.answer_question("What is the last date mentioned?")

        self.assertIn("2025", answer)
