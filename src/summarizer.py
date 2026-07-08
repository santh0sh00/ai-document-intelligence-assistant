
import re

from src.llm_client import chat_completion
from src.utils import chunk_text, clean_text

# Above this many characters we switch to map-reduce summarization.
_DIRECT_SUMMARY_CHAR_LIMIT = 6000

_SUMMARY_SYSTEM_PROMPT = (
    "You are an expert document analyst. Write a concise, high-quality summary of the document. "
    "Cover the purpose, main findings, key dates, important people or organizations, and any actions or decisions. "
    "Use a clear paragraph or bullet list. Avoid filler. If information is missing, say so briefly."
)


def _fallback_summary(text: str) -> str:
    sentences = [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", text) if segment.strip()]
    preview = " ".join(sentences[:4])
    if len(preview) > 700:
        preview = preview[:700].rsplit(" ", 1)[0] + "..."
    summary = preview or text[:700]
    return f"Summary (fallback): {summary}"


def _summarize_chunk(chunk: str) -> str:
    return chat_completion(
        system_prompt=_SUMMARY_SYSTEM_PROMPT,
        user_prompt=(
            "Summarize the following text into a concise paragraph or bullet list. "
            "Prioritize the main purpose, important facts, named people/organizations, dates, and concrete actions. "
            "Include only information that is present in the text.\n\n"
            f"{chunk}"
        ),
        max_tokens=700,
        fallback=_fallback_summary(chunk),
    )


def generate_summary(document_text: str) -> str:
    if not document_text or not str(document_text).strip():
        return "No text could be extracted from this document."

    cleaned_text = clean_text(str(document_text).strip())
    if len(cleaned_text) <= _DIRECT_SUMMARY_CHAR_LIMIT:
        return _summarize_chunk(cleaned_text)

    chunks = chunk_text(cleaned_text, chunk_size=1000, overlap=200)
    partial_summaries = []
    for chunk in chunks:
        partial = _summarize_chunk(chunk)
        if partial:
            partial_summaries.append(partial)

    if not partial_summaries:
        return "The document could not be summarized because no valid chunks were found."

    combined = "\n\n".join(partial_summaries)
    return chat_completion(
        system_prompt=_SUMMARY_SYSTEM_PROMPT,
        user_prompt=(
            "The following are summaries of different sections of the same document. "
            "Combine them into a single concise, non-repetitive summary that highlights the document's purpose, key decisions, important dates, people, and any next steps. "
            "Do not invent new facts.\n\n"
            f"{combined}"
        ),
        max_tokens=800,
        fallback=_fallback_summary(combined),
    )
