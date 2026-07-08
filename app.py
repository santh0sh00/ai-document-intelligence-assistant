"""
app.py
------
Entry point for the AI Document Intelligence Assistant.

This file only handles UI/orchestration (Streamlit widgets, session state).
All actual logic lives in src/, so this file stays short and readable:

    1. User uploads an image or PDF.
    2. src.ocr_engine extracts raw text.
    3. src.summarizer generates a summary.
    4. src.info_extractor pulls out dates/names/locations/keywords.
    5. src.rag_pipeline indexes the text and answers follow-up questions.

Run with: streamlit run app.py
"""

import streamlit as st

from src.ocr_engine import extract_text
from src.summarizer import generate_summary
from src.info_extractor import extract_key_information
from src.rag_pipeline import DocumentRAG

st.set_page_config(page_title="AI Document Intelligence Assistant", layout="wide")
st.title("📄 AI Document Intelligence Assistant")
st.caption("Upload a scanned document or PDF to extract text, summarize it, pull out key details, and ask questions about it.")

if "document_text" not in st.session_state:
    st.session_state.document_text = None
if "rag" not in st.session_state:
    st.session_state.rag = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "summary" not in st.session_state:
    st.session_state.summary = None
if "key_info" not in st.session_state:
    st.session_state.key_info = None

uploaded_file = st.file_uploader(
    "Upload a document (PDF, PNG, or JPG)", type=["pdf", "png", "jpg", "jpeg"]
)

if uploaded_file is not None and st.button("Process Document"):
    file_bytes = uploaded_file.read()
    try:
        with st.spinner("Extracting text with OCR..."):
            st.session_state.document_text = extract_text(file_bytes, uploaded_file.name)
    except Exception as exc:
        st.session_state.document_text = ""
        st.error(f"OCR failed: {exc}")

    if st.session_state.document_text:
        try:
            with st.spinner("Building search index for Q&A..."):
                rag = DocumentRAG()
                rag.build_index(st.session_state.document_text)
                st.session_state.rag = rag
        except Exception as exc:
            st.session_state.rag = None
            st.warning(f"Indexing fallback was used: {exc}")

        st.session_state.chat_history = []
        st.session_state.summary = None
        st.session_state.key_info = None
        st.success("Document processed successfully.")
    else:
        st.warning("No text could be extracted from the uploaded document.")

if st.session_state.document_text:
    with st.expander("📃 Extracted Text", expanded=False):
        st.text_area("", st.session_state.document_text, height=250)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📝 Summary")
        if st.button("Generate Summary"):
            with st.spinner("Summarizing..."):
                try:
                    st.session_state.summary = generate_summary(st.session_state.document_text)
                except Exception as exc:
                    st.session_state.summary = f"Summary generation failed: {exc}"
        if st.session_state.summary:
            st.write(st.session_state.summary)

    with col2:
        st.subheader("🔑 Key Information")
        if st.button("Extract Key Information"):
            with st.spinner("Extracting dates, names, locations, keywords..."):
                try:
                    st.session_state.key_info = extract_key_information(st.session_state.document_text)
                except Exception as exc:
                    st.session_state.key_info = {"dates": [], "names": [], "locations": [], "keywords": []}
                    st.warning(f"Key extraction fallback used: {exc}")
        if st.session_state.key_info:
            info = st.session_state.key_info
            st.markdown(f"**Dates:** {', '.join(info.get('dates', [])) or '—'}")
            st.markdown(f"**Names:** {', '.join(info.get('names', [])) or '—'}")
            st.markdown(f"**Locations:** {', '.join(info.get('locations', [])) or '—'}")
            st.markdown(f"**Keywords:** {', '.join(info.get('keywords', [])) or '—'}")

    st.subheader("💬 Ask a Question About This Document")
    question = st.text_input("e.g. What is the last date mentioned?")

    if st.button("Ask") and question:
        with st.spinner("Thinking..."):
            try:
                if st.session_state.rag is None:
                    answer = "The document index is not available. Please reprocess the document."
                else:
                    answer = st.session_state.rag.answer_question(question)
            except Exception as exc:
                answer = f"I couldn't answer that right now: {exc}"
        st.session_state.chat_history.append((question, answer))

    for asked_question, answer in reversed(st.session_state.chat_history):
        st.markdown(f"**Q: {asked_question}**")
        st.markdown(f"A: {answer}")
        st.divider()
else:
    st.info("Upload a document and click 'Process Document' to get started.")
