# RAG Chatbot — LLaMA 3.1 + FAISS + Streamlit

A **Retrieval-Augmented Generation (RAG)** chatbot that answers queries grounded in your own documents. Drop files into `/data`, and the bot semantically retrieves relevant chunks before generating accurate, source-backed answers using LLaMA 3.1.

---

## Overview

| Feature | Details |
|---|---|
| **LLM** | `meta-llama/Llama-3.1-8B-Instruct` via HuggingFace InferenceClient |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector Store** | FAISS (local, fast, no server needed) |
| **Frontend** | Streamlit |
| **Memory** | Last 5 chat turns |
| **File Support** | `.txt`, `.pdf`, `.docx` |

---

## Architecture
```
User Query
    │
    ▼
Chat Memory (last 5 turns)
    │
    ▼
FAISS Retriever ──► Top-K Relevant Chunks
    │
    ▼
Prompt Builder (context + history + query)
    │
    ▼
LLaMA 3.1 (HuggingFace Inference API)
    │
    ▼
Answer + Source Chunks
```

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/rag-chatbot.git
cd rag-chatbot
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:
```env
HUGGINGFACEHUB_API_TOKEN=your_token_here
```

> Get your free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

---

##  Project Structure
```
RAG-CHATBOT/
├── app.py                      # Streamlit frontend entry point
├── README.md
├── requirements.txt
├── .env                        # API keys (not committed to git)
│
├── data/
│   └── MACHINE LEARNING.pdf   # Place your documents here
│
├── src/
│   ├── config.py              # Configuration (model names, paths, params)
│   ├── ingestion.py           # Document loading, chunking & embedding
│   ├── memory.py              # Chat memory (last 5 turns)
│   ├── rag.py                 # RAG pipeline (retrieval + prompt + LLM)
│
└── vectorstore/
    └── db_faiss/
        ├── index.faiss        # FAISS vector index
        └── index.pkl          # Chunk metadata & mappings
```

---

## Document Ingestion

The ingestion pipeline:

1. **Reads** all `.txt`, `.pdf`, and `.docx` files from `/data`
2. **Cleans** and **chunks** text into ~300-token segments
3. **Embeds** chunks using `all-MiniLM-L6-v2`
4. **Stores** vectors in a local FAISS index

Run ingestion manually:
```bash
python -m src.ingestion
```

> **Note:** The app auto-ingests on first launch if no FAISS index is found.

---

##  Run the Chatbot
```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

![alt text](rag-chatbot/image.png)

---

![alt text](rag-chatbot/image-1.png)

---

![alt text](rag-chatbot/image-2.png)

---