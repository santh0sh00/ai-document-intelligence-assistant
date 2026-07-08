
import re


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x0c", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sentences = [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", text) if segment.strip()]
    if not sentences:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size - overlap) if i < len(text)]

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            overlap_text = current[-overlap:] if overlap > 0 else ""
            current = f"{overlap_text} {sentence}".strip() if overlap_text else sentence
        else:
            chunks.append(sentence[:chunk_size])
            current = sentence[chunk_size - overlap : chunk_size] if overlap > 0 else ""

    if current:
        chunks.append(current)

    return [chunk for chunk in chunks if chunk]

