# DocMind 🧠

AI-powered document Q&A engine with retrieval-augmented generation and cited answers.

100% local. Zero API keys required. One-click setup.

---

## 🚀 Quick Start

```bash
git clone https://github.com/kenilkb/docmind.git
cd docmind
chmod +x install.sh
./install.sh
```

The installer is **fully idempotent** — safe to run from any state, any number of times.

Open **http://localhost:8502** → upload documents → ask questions.

---

## 🏗️ Architecture & Sitemap

```
docmind/
│
├── engine/                        ← Core RAG Pipeline
│   ├── __init__.py                   Package exports
│   ├── parser.py                     Multi-format document parser
│   │                                 Supports: PDF, DOCX, Excel, CSV,
│   │                                 Markdown, Code (30+ extensions)
│   │                                 Tables → Markdown format
│   │                                 Figures → extracted with metadata
│   │                                 Deep XML extraction for content controls
│   ├── chunker.py                    Recursive semantic text splitter
│   │                                 Hierarchy: paragraphs → sentences → words
│   │                                 512-token chunks, 64-token overlap
│   ├── embedder.py                   sentence-transformers encoding
│   │                                 Default: all-MiniLM-L6-v2 (80MB, fast)
│   │                                 Optional: all-mpnet-base-v2 (higher accuracy)
│   ├── store.py                      ChromaDB persistent vector database
│   │                                 Cosine similarity, metadata filtering
│   │                                 Source file and page tracking
│   ├── reranker.py                   Cross-encoder precision booster
│   │                                 ms-marco-MiniLM-L6-v2 (+35% precision)
│   │                                 Graceful degradation if unavailable
│   ├── generator.py                  LLM answer generation
│   │                                 Ollama (local, free) or OpenAI (cloud)
│   │                                 Anti-hallucination system prompt
│   │                                 Structured citation formatting
│   │                                 Raw token cleanup (endoftext, im_start)
│   └── pipeline.py                   Full RAG orchestrator
│                                     Ingest: parse → chunk → embed → store
│                                     Query: embed → retrieve → rerank → generate
│                                     Timing metrics for every stage
│
├── ui/
│   └── app.py                     ← Premium Streamlit Chat Dashboard
│                                     Glassmorphism dark theme
│                                     File upload + ingestion
│                                     Chat interface with citations
│                                     Auto-detect local Ollama models
│                                     Per-query timing breakdown
│
├── install.sh                     ← Idempotent one-click deployment
│                                     md5 hash caching for deps
│                                     Ollama auto-detection (uses what's installed)
│                                     Graceful fallback messaging
├── requirements.txt               ← Pinned minimum versions
├── .gitignore                     ← Clean repo hygiene
└── README.md                      ← This file
```

---

## 📄 Supported File Types

| Format | Parser | Structures Handled |
|--------|--------|--------------------|
| **PDF** | PyMuPDF | Text, tables, figures/images |
| **DOCX** | python-docx + lxml | Paragraphs, tables, content controls, SDT elements |
| **Excel** | openpyxl | All sheets, row-by-row |
| **CSV** | Python csv | Full table conversion |
| **Markdown** | Native | Full text |
| **Code** | Raw text | .py, .js, .ts, .java, .go, .rs, .rb, .c, .cpp, .sh, .sql, .json, .yaml, .html, .css |
| **TXT** | Native | Full text |

**Table handling:** All tables (PDF, DOCX, Excel, CSV) are converted to Markdown table format before chunking. This preserves row/column relationships so the LLM can reason about tabular data accurately.

**Figure handling:** Images in PDFs are detected and flagged in the text flow as `[Figure on page X]` with image count metadata.

---

## 🔧 RAG Pipeline

```
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│  Parse   │ ──▶ │  Chunk   │ ──▶ │  Embed   │ ──▶ │  Store   │
│ (parser) │     │(chunker) │     │(embedder)│     │ (store)  │
└──────────┘     └──────────┘     └──────────┘     └──────────┘
                                                         │
                                                         ▼
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│ Generate │ ◀── │ Rerank   │ ◀── │ Retrieve │ ◀── │  Query   │
│(generator│     │(reranker)│     │ (store)  │     │ Embed    │
└──────────┘     └──────────┘     └──────────┘     └──────────┘
```

**Ingestion flow:** Upload → auto-detect format → parse (extract text + tables + figures) → chunk (recursive semantic splitting) → embed (sentence-transformers) → store (ChromaDB)

**Query flow:** Question → embed query → retrieve top-20 candidates → rerank to top-5 (cross-encoder) → generate answer with citations (Ollama/OpenAI)

---

## ⚙️ Configuration

| Setting | Default | Options |
|---------|---------|---------|
| LLM Engine | Local (Ollama) | Cloud (OpenAI) |
| LLM Model | Auto-detected | Any locally installed Ollama model |
| Embedding | all-MiniLM-L6-v2 | all-mpnet-base-v2 |
| Chunk Size | 512 tokens | Configurable |
| Chunk Overlap | 64 tokens | Configurable |

All settings are switchable from the sidebar UI at runtime.

---

## 📄 License

MIT

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/kenilkb"><strong>KenilKB</strong></a>
</p>
