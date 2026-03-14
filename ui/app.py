"""
ui/app.py — DocMind Premium Dashboard

A pixel-perfect, award-winning Streamlit chat interface for document
Q&A.  Elegant glassmorphism dark theme with smooth micro-interactions.
"""
from __future__ import annotations

import subprocess
import sys
import time
import logging
from pathlib import Path
from typing import List

import streamlit as st

# ── Resolve project root ──
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def detect_ollama_models() -> List[str]:
    """Auto-detect locally available Ollama models."""
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split("\n")[1:]  # skip header
            models = [line.split()[0] for line in lines if line.strip()]
            if models:
                return models
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        pass
    return ["llama3", "mistral", "qwen2"]  # fallback defaults

# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Premium CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        -webkit-font-smoothing: antialiased;
    }
    .stApp {
        background: linear-gradient(165deg, #0a0a0f 0%, #0d1117 40%, #0a0f1a 100%);
        color: #e6edf3;
    }

    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(13, 17, 23, 0.95);
        border-right: 1px solid rgba(100, 200, 255, 0.06);
        backdrop-filter: blur(24px);
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #58a6ff;
        letter-spacing: 0.02em;
    }

    /* Header */
    .ndi-header {
        padding: 8px 0 16px;
        border-bottom: 1px solid rgba(100, 200, 255, 0.06);
        margin-bottom: 20px;
    }
    .ndi-title {
        font-size: 26px;
        font-weight: 700;
        background: linear-gradient(135deg, #58a6ff 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
    }
    .ndi-subtitle {
        font-size: 13px;
        color: #8b949e;
        margin-top: 4px;
        letter-spacing: 0.02em;
    }

    /* Cards */
    .stat-card {
        background: rgba(22, 27, 34, 0.7);
        border: 1px solid rgba(100, 200, 255, 0.06);
        border-radius: 12px;
        padding: 16px 20px;
        backdrop-filter: blur(16px);
        transition: border-color 0.3s ease;
    }
    .stat-card:hover {
        border-color: rgba(100, 200, 255, 0.15);
    }
    .stat-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #8b949e;
        margin-bottom: 4px;
    }
    .stat-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 22px;
        font-weight: 600;
        color: #58a6ff;
    }
    .stat-value.green { color: #3fb950; }

    /* Chat messages */
    .stChatMessage {
        border-radius: 12px !important;
    }

    /* Source card */
    .source-card {
        background: rgba(22, 27, 34, 0.5);
        border: 1px solid rgba(100, 200, 255, 0.06);
        border-radius: 8px;
        padding: 10px 14px;
        margin: 4px 0;
        font-size: 13px;
    }
    .source-file {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 500;
        color: #58a6ff;
    }
    .source-page {
        color: #8b949e;
        font-size: 12px;
    }
    .source-score {
        color: #3fb950;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
    }

    /* Timing */
    .timing-bar {
        display: flex;
        gap: 16px;
        margin-top: 8px;
        font-size: 12px;
        color: #8b949e;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Footer */
    .ndi-footer {
        text-align: center;
        padding: 20px 0 8px;
        color: #484f58;
        font-size: 12px;
        border-top: 1px solid rgba(255,255,255,0.03);
        margin-top: 24px;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Init (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI models...")
def get_pipeline(emb_model: str, llm_engine: str, llm_model: str) -> RAGPipeline:
    pipe = RAGPipeline(
        embedding_model=emb_model,
        llm_engine=llm_engine,
        llm_model=llm_model,
    )
    pipe.load()
    return pipe


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 DocMind")
    st.markdown("---")

    # Engine selection
    ai_engine = st.radio(
        "LLM Engine",
        ["🚀 Local (Ollama)", "☁️ Cloud (OpenAI)"],
        index=0,
    )
    engine_mode = "local" if "Local" in ai_engine else "cloud"

    if engine_mode == "local":
        local_models = detect_ollama_models()
        llm_model = st.selectbox("Ollama Model", local_models, index=0)
    else:
        llm_model = st.selectbox("OpenAI Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], index=0)

    emb_model = st.selectbox(
        "Embedding Model",
        ["all-MiniLM-L6-v2", "all-mpnet-base-v2"],
        index=0,
    )

    st.markdown("---")

    # File upload
    st.markdown("##### 📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Drop files here",
        type=["pdf", "docx", "xlsx", "csv", "md", "txt", "py", "js", "json"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    # Ingest button
    if uploaded_files:
        if st.button("📥 Ingest Documents", use_container_width=True, type="primary"):
            pipe = get_pipeline(emb_model, engine_mode, llm_model)
            tmp_paths = []
            for uf in uploaded_files:
                tmp_path = Path("/tmp") / uf.name
                tmp_path.write_bytes(uf.getvalue())
                tmp_paths.append(str(tmp_path))

            with st.spinner("Parsing, chunking, embedding..."):
                stats = pipe.ingest(tmp_paths)

            st.success(
                f"✅ Ingested {stats['files_ingested']} file(s) → "
                f"{stats['chunks_created']} chunks → "
                f"{stats['total_in_store']} total in store"
            )

    st.markdown("---")

    # Store info
    pipe = get_pipeline(emb_model, engine_mode, llm_model)
    pipeline_stats = pipe.get_stats()

    st.markdown("##### 📊 Store")
    st.markdown(f"**Chunks:** {pipeline_stats['documents_in_store']}")

    sources = pipeline_stats.get("sources", [])
    if sources:
        st.markdown("**Sources:**")
        for s in sources:
            st.markdown(f"- `{s}`")

    if st.button("🗑️ Clear Store", use_container_width=True):
        pipe.clear_store()
        st.rerun()

    st.markdown("---")
    st.markdown(
        '<div class="ndi-footer">DocMind v1.0<br/>'
        'Made with ❤️ by <b>KenilKB</b></div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="ndi-header">
    <div class="ndi-title">DocMind</div>
    <div class="ndi-subtitle">Upload documents · Ask questions · Get precise, cited answers</div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Stats Row
# ─────────────────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Documents in Store</div>
        <div class="stat-value">{pipeline_stats['documents_in_store']}</div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Source Files</div>
        <div class="stat-value">{len(sources)}</div>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Embedding</div>
        <div class="stat-value" style="font-size:13px;">{emb_model}</div>
    </div>
    """, unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">LLM</div>
        <div class="stat-value green" style="font-size:13px;">{llm_model}</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Chat Interface
# ─────────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📑 Sources", expanded=False):
                for src in msg["sources"]:
                    page_str = f" · Page {src['page']}" if src.get('page') else ""
                    st.markdown(
                        f'<div class="source-card">'
                        f'<span class="source-file">{src["file"]}</span>'
                        f'<span class="source-page">{page_str}</span> '
                        f'<span class="source-score">relevance: {src.get("relevance", "")}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
        if msg.get("timing"):
            t = msg["timing"]
            st.markdown(
                f'<div class="timing-bar">'
                f'embed: {t.get("embed_ms", 0)}ms · '
                f'retrieve: {t.get("retrieve_ms", 0)}ms · '
                f'rerank: {t.get("rerank_ms", 0)}ms · '
                f'generate: {t.get("generate_ms", 0)}ms · '
                f'<b>total: {t.get("total_ms", 0)}ms</b>'
                f'</div>',
                unsafe_allow_html=True,
            )

# Chat input
if prompt := st.chat_input("Ask anything about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        if pipeline_stats['documents_in_store'] == 0:
            answer = "📄 No documents loaded yet. Upload files in the sidebar and click **Ingest Documents** first."
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        else:
            with st.spinner("Searching and generating..."):
                result = pipe.query(prompt)

            st.markdown(result["answer"])

            if result.get("sources"):
                with st.expander("📑 Sources", expanded=True):
                    for src in result["sources"]:
                        page_str = f" · Page {src['page']}" if src.get('page') else ""
                        st.markdown(
                            f'<div class="source-card">'
                            f'<span class="source-file">{src["file"]}</span>'
                            f'<span class="source-page">{page_str}</span> '
                            f'<span class="source-score">relevance: {src.get("relevance", "")}</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            if result.get("timing"):
                t = result["timing"]
                st.markdown(
                    f'<div class="timing-bar">'
                    f'embed: {t.get("embed_ms", 0)}ms · '
                    f'retrieve: {t.get("retrieve_ms", 0)}ms · '
                    f'rerank: {t.get("rerank_ms", 0)}ms · '
                    f'generate: {t.get("generate_ms", 0)}ms · '
                    f'<b>total: {t.get("total_ms", 0)}ms</b>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "timing": result.get("timing", {}),
            })


# ─────────────────────────────────────────────────────────────────────────────
# Architecture
# ─────────────────────────────────────────────────────────────────────────────
with st.expander("🏗️ Pipeline Architecture", expanded=False):
    st.markdown("""
    | Stage | Module | Detail |
    |-------|--------|--------|
    | 1. **Parse** | `engine/parser.py` | PDF (+ tables + figures), DOCX, Excel, CSV, Code, Markdown |
    | 2. **Chunk** | `engine/chunker.py` | Recursive semantic splitting (512 tokens, 64 overlap) |
    | 3. **Embed** | `engine/embedder.py` | sentence-transformers (MiniLM / MPNet) |
    | 4. **Store** | `engine/store.py` | ChromaDB persistent vector database |
    | 5. **Retrieve** | `engine/store.py` | Cosine similarity, top-20 candidates |
    | 6. **Rerank** | `engine/reranker.py` | Cross-encoder ms-marco-MiniLM (+35% precision) |
    | 7. **Generate** | `engine/generator.py` | Ollama / OpenAI with anti-hallucination prompt |
    """)

st.markdown(
    '<div class="ndi-footer">Powered by ChromaDB · sentence-transformers · Ollama</div>',
    unsafe_allow_html=True,
)
