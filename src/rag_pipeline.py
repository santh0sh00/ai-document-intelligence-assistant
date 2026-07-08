
import re

from src.llm_client import chat_completion
from src.utils import chunk_text, clean_text

try:
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma
except ImportError:  # pragma: no cover - optional dependency
    Document = None
    HuggingFaceEmbeddings = None
    Chroma = None

_EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"

_QA_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about a specific document. "
    "Answer using ONLY the context provided below. "
    "When the answer is present, give a direct, concise answer with the relevant detail. "
    "If the answer cannot be found in the context, say so clearly instead of guessing."
)


class DocumentRAG:
    def __init__(self):
        self._chunks: list[str] = []
        self._document_text = ""
        self._vector_store = None
        self._embeddings = None

        if HuggingFaceEmbeddings is not None:
            try:
                self._embeddings = HuggingFaceEmbeddings(model_name=_EMBEDDING_MODEL_NAME)
            except Exception:
                self._embeddings = None

    def build_index(self, document_text: str) -> None:
        self._document_text = clean_text(document_text)
        self._chunks = chunk_text(self._document_text, chunk_size=900, overlap=180)
        if not self._chunks:
            self._vector_store = None
            return

        if self._embeddings is not None and Chroma is not None and Document is not None:
            try:
                docs = [Document(page_content=chunk, metadata={"source": "document"}) for chunk in self._chunks]
                self._vector_store = Chroma.from_documents(
                    documents=docs,
                    embedding=self._embeddings,
                    persist_directory=None,
                )
                return
            except Exception:
                self._vector_store = None

        self._vector_store = None

    def _retrieve(self, question: str, top_k: int = 3) -> list[str]:
        if not self._chunks:
            return []

        if self._vector_store is not None:
            try:
                docs = self._vector_store.similarity_search(question, k=min(top_k, len(self._chunks)))
                return [doc.page_content for doc in docs if getattr(doc, "page_content", "")]
            except Exception:
                pass

        question_terms = set(re.findall(r"\w+", question.lower()))
        if not question_terms:
            return self._chunks[:top_k]

        scored_chunks = []
        for chunk in self._chunks:
            chunk_terms = set(re.findall(r"\w+", chunk.lower()))
            overlap = len(question_terms & chunk_terms)
            if overlap:
                scored_chunks.append((overlap, chunk))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        if not scored_chunks:
            return self._chunks[:top_k]
        return [chunk for _, chunk in scored_chunks[:top_k]]

    def _answer_from_context(self, question: str, relevant_chunks: list[str]) -> str:
        if not relevant_chunks:
            return "The document doesn't contain enough text to answer that."

        context = "\n\n---\n\n".join(relevant_chunks)
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

        response = chat_completion(
            system_prompt=_QA_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            fallback="",
        )
        if response:
            return response

        if re.search(r"date", question, re.IGNORECASE):
            for chunk in relevant_chunks:
                dates = re.findall(
                    r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b|\b(?:19|20)\d{2}\b",
                    chunk,
                )
                if dates:
                    return f"The document mentions: {', '.join(dates)}"

        if re.search(r"who|what|where|when|why|how", question, re.IGNORECASE):
            for chunk in relevant_chunks:
                chunk_lower = chunk.lower()
                if question.lower() in chunk_lower or any(word in chunk_lower for word in re.findall(r"\w+", question.lower())[:3]):
                    return chunk.strip()

        return "I couldn't find a reliable answer in the provided document text."

    def answer_question(self, question: str) -> str:
        relevant_chunks = self._retrieve(question)
        return self._answer_from_context(question, relevant_chunks)
