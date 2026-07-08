# 📄 AI Document Intelligence Assistant

An AI-powered document analysis application that extracts text from PDFs and scanned images, generates summaries, extracts key information, and answers user questions using **Retrieval-Augmented Generation (RAG)** with Large Language Models (LLMs).

---

## 🚀 Project Overview

The AI Document Intelligence Assistant enables users to upload scanned documents or PDFs and interact with them through natural language.

The application performs:

- 📑 OCR-based text extraction
- 📝 AI-powered document summarization
- 🔑 Automatic key information extraction
- 💬 Context-aware question answering using RAG
- 📚 Semantic document search using vector embeddings

Instead of answering from the LLM's general knowledge, the assistant retrieves relevant information directly from the uploaded document, making responses more accurate and reducing hallucinations.

---

# ✨ Features

- Upload PDF, PNG, or JPG documents
- OCR for scanned documents
- Native PDF text extraction
- Automatic text cleaning and preprocessing
- AI-generated document summaries
- Extraction of important entities
- Intelligent document chunking
- Embedding generation
- Chroma Vector Database integration
- Retrieval-Augmented Generation (RAG)
- Semantic search
- Interactive chat interface
- Streamlit-based user interface

---

# 🏗️ System Architecture

```text
                 User Uploads Document
                          │
                          ▼
                PDF / Image Processing
                          │
        ┌─────────────────┴─────────────────┐
        │                                   │
        ▼                                   ▼
 Native PDF Text                    OCR (PyTesseract)
 Extraction                     (Scanned Documents)
        │                                   │
        └─────────────────┬─────────────────┘
                          ▼
                 Text Cleaning & Processing
                          │
                          ▼
                  Document Chunking
                          │
                          ▼
             HuggingFace Embeddings
                          │
                          ▼
                Chroma Vector Database
                          │
              ┌───────────┴────────────┐
              ▼                        ▼
       AI Summary Generation     User Question
                                       │
                                       ▼
                           Similar Chunks Retrieved
                                       │
                                       ▼
                          LLM Generates Final Answer
```

---

# ⚙️ Tech Stack

## Programming Language

- Python

## Frontend

- Streamlit

## OCR

- PyTesseract
- Pillow

## PDF Processing

- PyPDF2
- pdf2image

## LLM

- OpenAI API / Grok API *(depending on configuration)*

## Embedding Model

- HuggingFace Sentence Transformers

## Vector Database

- ChromaDB

## AI Framework

- LangChain

## Environment

- python-dotenv

---

# 📂 Project Structure

```
ai-document-intelligence-assistant/
      sample_docs
      |-- sample_office_memo.jpg

      src
      │-- __init__.py
      ├── app.py
      ├── utils.py
      ├── rag_pipeline.py
      ├── ocr_engine.py
      ├── summarizer.py
      ├── requirements.txt
      ├── .env
      |-- llm_client.py
      ├── assets/
      ├── uploaded_files/
      └── README.md


# 🔄 Application Workflow

## Step 1 — Upload Document

The user uploads:

- PDF
- PNG
- JPG

---

## Step 2 — OCR / Text Extraction

The application checks whether:

- the PDF already contains text
- or is a scanned document.

For scanned files:

- OCR extracts the text using PyTesseract.

---

## Step 3 — Text Cleaning

The extracted text is cleaned by:

- removing unnecessary spaces
- removing OCR artifacts
- normalizing formatting

---

## Step 4 — Document Chunking

The cleaned document is split into smaller chunks.

Example:

```
Chunk 1
Chunk 2
Chunk 3
```

Chunk overlap is used to preserve context between adjacent chunks.

---

## Step 5 — Embedding Generation

Each chunk is converted into dense vector embeddings using HuggingFace embedding models.

---

## Step 6 — Store in ChromaDB

The embeddings are stored inside Chroma Vector Database for semantic similarity search.

---

## Step 7 — AI Summary

The complete document is sent to the LLM for concise summarization.

---

## Step 8 — Question Answering (RAG)

When the user asks a question:

1. Convert question into embedding
2. Search similar document chunks
3. Retrieve relevant context
4. Send context + question to the LLM
5. Generate an accurate answer

---

# 🧠 Retrieval-Augmented Generation (RAG)

Traditional LLMs answer using their trained knowledge.

This project instead uses **RAG**, where the model retrieves relevant document sections before generating the response.

### Without RAG

```
Question

↓

LLM

↓

Possible Hallucination
```

### With RAG

```
Question

↓

Embedding

↓

Vector Search

↓

Relevant Chunks

↓

LLM

↓

Grounded Answer
```

Benefits:

- Better factual accuracy
- Reduced hallucinations
- Document-specific answers
- Lower token usage

---

# 🧩 LLM Usage

The Large Language Model is responsible for:

- Document summarization
- Information extraction
- Context-aware question answering
- Natural language understanding

Prompt engineering is used to reduce hallucinations and ensure responses remain grounded in retrieved context.

---

# 🌐 API Usage

The project communicates with an LLM provider using REST APIs.

Typical workflow:

```
User Prompt

↓

HTTP POST Request

↓

LLM API

↓

Generated Response
```

API keys are securely managed using environment variables.

---

# 📊 Why Embeddings?

Embeddings convert text into numerical vectors.

Example:

```
Salary

↓

[0.18, 0.72, 0.44, ...]
```

Similar concepts have similar vectors, enabling semantic search rather than simple keyword matching.

---

# 📚 Why ChromaDB?

ChromaDB stores document embeddings and performs efficient nearest-neighbor similarity search.

Advantages:

- Lightweight
- Fast retrieval
- Easy integration
- Perfect for RAG applications

---

# 📦 Installation

Clone the repository

```bash
git clone https://github.com/santh0sh00/ai-document-intelligence-assistant.git
```

Navigate into the project

```bash
cd ai-document-intelligence-assistant
```

Create virtual environment

```bash
python -m venv .venv
```

Activate

Windows

```bash
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create a `.env` file

```env
OPENAI_API_KEY=your_api_key
```

Run

```bash
streamlit run app.py
```

---

# 💡 Future Improvements

- Multi-document search
- Persistent vector database
- Conversation memory
- Table extraction
- Better OCR preprocessing
- Citation with page numbers
- Document comparison
- Multi-language support
- Cloud deployment
- Authentication and user accounts

---

# 🎯 Learning Outcomes

This project demonstrates practical understanding of:

- OCR
- NLP
- Prompt Engineering
- Large Language Models
- REST APIs
- Vector Databases
- Semantic Search
- Retrieval-Augmented Generation
- Streamlit Application Development
- Document Intelligence Systems

---

# 📸 Screenshots

<img width="1775" height="758" alt="image" src="https://github.com/user-attachments/assets/415f3e0f-4309-4afc-8a43-41e79a24ac59" />

<img width="1439" height="769" alt="image" src="https://github.com/user-attachments/assets/0935ddfd-103d-42db-9141-0d089c7929a1" />



---

# 👨‍💻 Author

**Santhosh Kumar Gudla**

GitHub: https://github.com/santh0sh00

---

# ⭐ If you found this project useful

Please consider giving it a ⭐ on GitHub.
