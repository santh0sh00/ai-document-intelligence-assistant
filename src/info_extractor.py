
import json
import re

from src.llm_client import chat_completion

# Common date patterns: DD/MM/YYYY, DD-MM-YYYY, Month DD YYYY, DD Month YYYY, YYYY-MM-DD
_DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\b\d{4}-\d{1,2}-\d{1,2}\b",
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2},?\s+\d{4}\b",
    r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4}\b",
]

_EXTRACTION_SYSTEM_PROMPT = (
    "You extract structured information from documents. "
    "Respond with ONLY a valid JSON object, no markdown fences, no extra text. "
    'The JSON schema is exactly: {"names": [...], "locations": [...], "keywords": [...]}. '
    "names = people or organizations explicitly mentioned. "
    "locations = places, cities, countries or addresses explicitly mentioned. "
    "keywords = 5-10 important terms or phrases that capture the document's subject matter. "
    "Only include information actually present in the text. If a category has "
    "nothing, return an empty list for it."
)


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def _extract_named_entities(text: str) -> dict:
    names = []
    locations = []
    keywords = []

    name_pattern = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
    for match in name_pattern.finditer(text):
        candidate = match.group(1)
        if candidate.lower() not in {"the", "and", "for"}:
            names.append(candidate)

    org_pattern = re.compile(r"\b(?:Inc|LLC|Corp|Company|Department|Team|University|City of|Town of|County|State of)\b", re.IGNORECASE)
    for match in org_pattern.finditer(text):
        span = text[match.start():match.end()]
        if span and span.lower() not in {"the", "and", "for"}:
            keywords.append(span)

    location_pattern = re.compile(
        r"\b(?:City of|Town of|County|State of|United States|USA|North|South|East|West)?\s*"
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b"
    )
    for match in location_pattern.finditer(text):
        candidate = match.group(1)
        if candidate not in names and candidate.lower() not in {"the", "and", "for"}:
            locations.append(candidate)

    keyword_candidates = re.findall(r"\b[a-zA-Z]{3,}\b", text)
    for token in keyword_candidates:
        if token.lower() in {"the", "and", "for", "with", "that", "this", "from", "were", "have", "their", "team", "project", "review", "budget", "portal", "document"}:
            continue
        keywords.append(token)

    return {
        "names": _dedupe(names)[:8],
        "locations": _dedupe(locations)[:8],
        "keywords": _dedupe(keywords)[:10],
    }


def _extract_dates(text: str) -> list[str]:
    found = []
    for pattern in _DATE_PATTERNS:
        found.extend(re.findall(pattern, text, flags=re.IGNORECASE))

    date_strings = []
    for item in found:
        if item not in date_strings:
            date_strings.append(item)

    year_matches = re.findall(r"\b(?:19|20)\d{2}\b", text)
    for year in year_matches:
        if year not in date_strings:
            date_strings.append(year)

    return date_strings


def _extract_names_locations_keywords(text: str) -> dict:
    response = chat_completion(
        system_prompt=_EXTRACTION_SYSTEM_PROMPT,
        user_prompt=text,
        fallback="",
    )
    if response:
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response, flags=re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                except json.JSONDecodeError:
                    data = {}
            else:
                data = {}
    else:
        data = {}

    heuristics = _extract_named_entities(text)
    return {
        "names": _dedupe((data.get("names") or []) + heuristics["names"]),
        "locations": _dedupe((data.get("locations") or []) + heuristics["locations"]),
        "keywords": _dedupe((data.get("keywords") or []) + heuristics["keywords"]),
    }


def extract_key_information(document_text: str) -> dict:
    """
    Returns a dict:
    {
        "dates": [...],
        "names": [...],
        "locations": [...],
        "keywords": [...]
    }
    """
    if not document_text or not str(document_text).strip():
        return {"dates": [], "names": [], "locations": [], "keywords": []}

    text = str(document_text)
    result = {"dates": _extract_dates(text)}
    result.update(_extract_names_locations_keywords(text))
    return result
