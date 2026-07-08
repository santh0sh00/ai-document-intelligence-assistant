# AI Document Intelligence Assistant

A Python application that takes a scanned document (image or PDF), extracts its text with OCR, summarizes it, pulls out key information (dates, names, locations, keywords), and lets you ask natural-language questions about it using a Retrieval-Augmented Generation (RAG) pipeline.

## Features

- **OCR text extraction** from PNG/JPG images and PDFs (native text layer when available, OCR fallback for scanned pages).
- **LLM-generated summary** of the document (with map-reduce handling for long documents).
- **Key information extraction**: dates, names, locations, and keywords.
- **Document Q&A powered by RAG**: ask questions like *"What is the last date mentioned?"* and get answers grounded in the actual document text, not guesses.
- Simple web UI (Streamlit) — no frontend code required.

## Architecture

```
Upload (image/PDF)
      │
      ▼
 ocr_engine.py  ──► raw text
      │
      ├──► summarizer.py      ──► concise summary
      ├──► info_extractor.py  ──► dates / names / locations / keywords
      └──► rag_pipeline.py    ──► chunk → embed → FAISS index
                                     │
                          user question ──► retrieve top-k chunks ──► LLM answer
```

| Layer | Technology | Why |
|---|---|---|
| OCR | `pytesseract` + `PyMuPDF` | Tesseract for image OCR; PyMuPDF reads native PDF text and renders scanned pages to images when OCR is needed |
| LLM | OpenAI Chat Completions (`gpt-4o-mini` by default) | Used for summarization, structured entity extraction, and answering questions |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Fast, free, local embedding model — no extra API cost for retrieval |
| Vector store | `faiss-cpu` | In-memory similarity search over document chunks |
| UI | `streamlit` | Fast way to expose upload / summary / Q&A without writing a custom frontend |

## Project Structure

```
ai-document-intelligence-assistant/
├── app.py                   # Streamlit UI - orchestrates the pipeline
├── src/
│   ├── ocr_engine.py         # Extracts text from images/PDFs
│   ├── llm_client.py         # Thin wrapper around the OpenAI API
│   ├── summarizer.py         # LLM-based document summarization
│   ├── info_extractor.py     # Dates (regex) + names/locations/keywords (LLM)
│   ├── rag_pipeline.py       # Chunking, embeddings, FAISS index, retrieval + Q&A
│   └── utils.py              # Shared helpers (text cleaning, chunking)
├── sample_docs/
│   └── sample_office_memo.png  # Synthetic test document with dates/names/locations
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup

### 1. Prerequisites

- Python 3.10+
- Tesseract OCR installed on your system:
  - **Ubuntu/Debian**: `sudo apt install tesseract-ocr`
  - **macOS**: `brew install tesseract`
  - **Windows**: install from [UB-Mannheim's Tesseract build](https://github.com/UB-Mannheim/tesseract/wiki) and ensure it's added to PATH.
- An OpenAI API key (https://platform.openai.com/api-keys)

### 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure your API key

```bash
cp .env.example .env
```

Then edit `.env` and paste your key:

```
GROK_API_KEY=sk-your-real-key
```

### 4. Run the app

```bash
streamlit run app.py
```

This opens the app in your browser (usually `http://localhost:8501`).

### 5. Try it out

Upload `sample_docs/sample_office_memo.png` (included in this repo), click **Process Document**, then:
- Click **Generate Summary**
- Click **Extract Key Information**
- Ask: *"What is the last date mentioned?"* or *"Who are the reporting managers?"*

## How each file works

**`app.py`** — The only file that touches Streamlit. It manages upload, button clicks, and `st.session_state` (so extracted text / summary / chat history survive Streamlit's rerun-on-every-interaction behavior). It calls into `src/` for all real logic, so the UI stays a thin orchestration layer.

**`src/ocr_engine.py`** — Converts an uploaded file into plain text. For PDFs it first tries PyMuPDF's native text extraction (fast, exact — the PDF already "knows" its text), and only falls back to rendering a page as an image and OCR-ing it if that page has no text layer (i.e., it's a scanned image saved inside the PDF). Images always go straight to Tesseract OCR.

**`src/llm_client.py`** — The only file that calls the OpenAI API directly. Centralizing this means the API key, model name, and request format live in one place; every other module just calls `chat_completion(system_prompt, user_prompt)`.

**`src/summarizer.py`** — Builds the prompt that asks the LLM to summarize the document. For documents longer than ~6000 characters it uses map-reduce: summarize each chunk, then summarize the summaries into one final result, so arbitrarily long documents don't break a single prompt.

**`src/info_extractor.py`** — Splits "key information" into two extraction strategies on purpose:
- **Dates** are found with regex, since date formats are limited and predictable, and regex is 100% deterministic (an LLM could occasionally reformat or hallucinate a date).
- **Names, locations, and keywords** don't follow a fixed pattern, so the LLM is prompted to return strict JSON (`{"names": [...], "locations": [...], "keywords": [...]}`), which is then parsed programmatically.

**`src/rag_pipeline.py`** — The RAG system behind document Q&A. On `build_index()`, it splits the document into overlapping text chunks and embeds each chunk with a local sentence-transformer model, storing the vectors in a FAISS index. On `answer_question()`, it embeds the user's question, retrieves the top-k most similar chunks from FAISS, and passes only those chunks (not the whole document) to the LLM as context — so answers stay grounded in retrieved text and the app scales to documents too long to fit in one prompt.

**`src/utils.py`** — Small shared helpers: `clean_text()` (normalizes OCR whitespace artifacts) and `chunk_text()` (splits text into overlapping windows, used by both the summarizer and the RAG pipeline).

## Notes

- The first run downloads the `all-MiniLM-L6-v2` embedding model (~80MB) from Hugging Face; this requires an internet connection once, after which it's cached locally.
- `.env` is git-ignored — never commit your real API key.
