import os
import io
import pickle
from pathlib import Path

import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document as DocxDocument

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")

# ---------- UI polish helpers (intro, chips, demo) ----------
st.markdown("""
<style>
.hero h1 { font-size: 2.0rem; margin-bottom: .25rem; }
.hero p  { color: #8a8a8a; margin-top: 0; }
.step { background: #111418; border: 1px solid #23262c; border-radius: 10px; padding: .8rem 1rem; margin:.45rem 0;}
.badge { display:inline-block; background:#23262c; padding:.25rem .55rem; border-radius:8px; margin-right:.35rem; font-size:.85rem;}
.example-chip {
  display:inline-block; border:1px solid #2b2f36; padding:.35rem .6rem; border-radius:999px;
  margin:.25rem .3rem 0 0; cursor:pointer; background:#151a20; font-size:.9rem;
}
.example-chip:hover { background:#1b222a; }
.footer { color:#8a8a8a; font-size:.85rem; margin-top:.75rem; }
</style>
""", unsafe_allow_html=True)

def render_header():
    st.markdown(
        '<div class="hero">'
        '<h1>🤖 RAG Chatbot — Document Q&A</h1>'
        '<p>Upload PDFs or DOCX. I index them, retrieve the most relevant passages, and answer with citations.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

def example_chip(text: str, key: str):
    if st.button(text, key=key, use_container_width=False):
        st.session_state["queued_prompt"] = text
        st.rerun()

def render_onboarding():
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("How it works")
        st.markdown(
            """
<div class="step">1️⃣ <b>Upload</b> one or more documents (PDF/DOCX) from the sidebar.</div>
<div class="step">2️⃣ Click <b>Process & index</b> to build the vector index.</div>
<div class="step">3️⃣ Ask questions below. I’ll answer using your documents and show <b>Sources</b>.</div>
""",
            unsafe_allow_html=True,
        )
        st.caption("Tip: Ask specific questions. You can mention page numbers, headers, or terms.")

        st.write("**Try an example question:**")
        ex = [
            "Summarize the document in 3 bullet points.",
            "What are the coverage limits and policy period?",
            "Who is the issuer and who is the certificate holder?",
            "List important dates and any conditions.",
        ]
        for i, q in enumerate(ex):
            example_chip(f"💡 {q}", key=f"ex_{i}")

    with right:
        st.subheader("Why this is useful")
        st.markdown(
            """
- 🔎 Fast search over long documents  
- 🧩 Retrieval-Augmented answers (less hallucination)  
- 📎 Inline **Sources** so you can verify  
- 🔒 Runs locally in Docker (private by default)
"""
        )
        st.divider()
        st.markdown("No file handy?")
        if st.button("📄 Add a demo PDF"):
            demo_src = Path("data/demo/OSFL-coi-sample.pdf")
            uploads_dir = Path("data/uploads"); uploads_dir.mkdir(parents=True, exist_ok=True)
            if demo_src.exists():
                (uploads_dir / demo_src.name).write_bytes(demo_src.read_bytes())
                st.success(f"Added {demo_src.name}. Click **Process & index** in the sidebar.")
            else:
                st.warning("Demo file not found. Put one at `data/demo/OSFL-coi-sample.pdf` in your project.")
    st.markdown('<div class="footer">Need help? See README or the About section in the sidebar.</div>', unsafe_allow_html=True)



# Optional OpenAI (for generation step)
OPENAI_AVAILABLE = False
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    pass

DATA_DIR = Path("data")
INDEX_DIR = DATA_DIR / "faiss_index"
STORE_PATH = DATA_DIR / "store.pkl"
CORPUS_VERSION_FILE = DATA_DIR / "corpus.version"
INDEX_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Env ----------------
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
APP_USER = os.getenv("APP_USER")
APP_PASS = os.getenv("APP_PASS")

# ---------------- Auth (optional) ----------------
def require_auth():
    if not (APP_USER and APP_PASS):
        return  # auth disabled
    if "_authed" not in st.session_state:
        st.session_state._authed = False
    if st.session_state._authed:
        return
    with st.container(border=True):
        st.write("### Login")
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            ok = st.form_submit_button("Sign in")
        if ok and u == APP_USER and p == APP_PASS:
            st.session_state._authed = True
            st.rerun()
        else:
            if ok:
                st.error("Invalid credentials")
            st.stop()

# ---------------- Versioning & Cache ----------------
def get_corpus_version():
    return CORPUS_VERSION_FILE.read_text().strip() if CORPUS_VERSION_FILE.exists() else "0"

def bump_corpus_version():
    v = str(int(get_corpus_version()) + 1)
    CORPUS_VERSION_FILE.write_text(v)

QA_CACHE: dict[str, tuple[str, list[dict]]] = {}

def cache_key(query: str):
    norm = " ".join(query.lower().split())
    return f"{get_corpus_version()}::{norm}"

# ---------------- Models & Index ----------------
@st.cache_resource
def get_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def init_faiss_index(dim: int):
    index_path = INDEX_DIR / "index.faiss"
    id_map_path = INDEX_DIR / "ids.npy"

    if index_path.exists() and id_map_path.exists():
        index = faiss.read_index(str(index_path))
        id_map = np.load(id_map_path)
    else:
        index = faiss.IndexFlatIP(dim)  # cosine-like with normalized vectors
        id_map = np.empty((0,), dtype=np.int64)
    return index, id_map

def save_faiss(index, id_map):
    faiss.write_index(index, str(INDEX_DIR / "index.faiss"))
    np.save(INDEX_DIR / "ids.npy", id_map)

def load_store():
    if STORE_PATH.exists():
        with open(STORE_PATH, "rb") as f:
            return pickle.load(f)
    return {"chunks": [], "metas": []}

def save_store(store):
    with open(STORE_PATH, "wb") as f:
        pickle.dump(store, f)

# ---------------- IO helpers ----------------
def read_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(texts)

def read_docx(file_bytes: bytes) -> str:
    with io.BytesIO(file_bytes) as buffer:
        doc = DocxDocument(buffer)
    paras = [p.text for p in doc.paragraphs]
    return "\n".join(paras)

def chunk_text(text: str, chunk_size=750, overlap=150):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        i += max(1, chunk_size - overlap)
    return [c for c in chunks if c.strip()]

# ---------------- Embedding / Search ----------------
@st.cache_data(show_spinner=False)
def embed_texts(texts):
    model = get_embedding_model()
    embs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return embs

@st.cache_data(show_spinner=False)
def add_to_index(chunks, metas):
    store = load_store()
    store["chunks"].extend(chunks)
    store["metas"].extend(metas)

    embs = embed_texts(chunks)
    index, id_map = init_faiss_index(embs.shape[1])

    start_id = 0 if id_map.size == 0 else int(id_map.max()) + 1
    new_ids = np.arange(start_id, start_id + embs.shape[0], dtype=np.int64)

    index.add(embs)
    id_map = np.concatenate([id_map, new_ids]) if id_map.size else new_ids

    save_faiss(index, id_map)
    save_store(store)

    # Invalidate QA cache by bumping corpus version
    bump_corpus_version()

    return len(chunks)

def search(query, k=5):
    store = load_store()
    if not store["chunks"]:
        return []
    index, _ = init_faiss_index(get_embedding_model().get_sentence_embedding_dimension())

    q_emb = embed_texts([query])
    D, I = index.search(q_emb, k)
    results = []
    for idx in I[0]:
        if idx == -1:
            continue
        chunk = store["chunks"][idx]
        meta = store["metas"][idx]
        results.append({"chunk": chunk, "meta": meta})
    return results

# ---------------- Generation ----------------
def generate_answer(query: str, contexts: list[str]) -> str:
    prompt = (
        "You are a helpful assistant. Use ONLY the provided context to answer the question.\n"
        "If the answer isn't in the context, say you don't know.\n\n"
        f"Question: {query}\n\n"
        "Context:\n" + "\n---\n".join(contexts[:8]) + "\n\nAnswer:"
    )

    api_key = os.getenv("OPENAI_API_KEY")
    if OPENAI_AVAILABLE and api_key:
        try:
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=600,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            # Friendly fallback: show context instead of failing hard
            msg = f"(OpenAI error: {e!s})\n\nShowing best-matching context instead:\n\n"
            return msg + (contexts[0] if contexts else "No context found. Please upload documents first.")
    else:
        return (
            "(No OpenAI key set; showing best-matching context.)\n\n" +
            (contexts[0] if contexts else "No context found. Please upload documents first.")
        )

# ---------------- UI ----------------
require_auth()

# st.title("🤖 RAG Chatbot — Document Q&A")
render_header()

with st.sidebar:
    st.header("Upload documents")
    uploads = st.file_uploader(
        "Upload PDFs or DOCX files",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )
    if st.button("Process & index", type="primary"):
        if not uploads:
            st.warning("Please upload at least one file.")
        else:
            total_chunks = 0
            for f in uploads:
                try:
                    if f.type == "application/pdf" or f.name.lower().endswith(".pdf"):
                        text = read_pdf(f.read())
                    else:
                        text = read_docx(f.read())
                except Exception as e:
                    st.error(f"Failed to read {f.name}: {e}")
                    continue

                chunks = chunk_text(text)
                metas = [{"filename": f.name} for _ in chunks]
                total_chunks += add_to_index(chunks, metas)
            st.success(f"Indexed {total_chunks} chunks. You can ask questions now.")

with st.expander("ℹ️ About this app"):
    st.write("This RAG chatbot lets you upload PDFs/DOCX, builds a FAISS index, retrieves relevant chunks, and uses an LLM to answer with citations. Stack: Streamlit · Sentence-Transformers · FAISS · OpenAI · Docker · Nginx.")


st.divider()
# If nothing is indexed yet, show onboarding (empty state)
_store = load_store()
_index_exists = (INDEX_DIR / "index.faiss").exists()
if not _store["chunks"] and not _index_exists:
    render_onboarding()


# --- Chat UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{role, content, sources}]

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(m["sources"], 1):
                    st.markdown(f"**{i}.** `{s['meta'].get('filename','')}`\n\n> {s['chunk'][:350]}…")

# prompt = st.chat_input("Ask about your documents…")
# Allow example chips to prefill a prompt
queued = st.session_state.pop("queued_prompt", None)
prompt = queued or st.chat_input("Ask about your documents…")

if prompt:
    key = cache_key(prompt)
    if key in QA_CACHE:
        answer, results = QA_CACHE[key]
    else:
        results = search(prompt, k=5)
        contexts = [r["chunk"] for r in results]
        answer = generate_answer(prompt, contexts)
        QA_CACHE[key] = (answer, results)

    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        st.write(answer)
        if results:
            with st.expander("Sources"):
                for i, r in enumerate(results, 1):
                    st.markdown(f"**{i}.** `{r['meta'].get('filename','')}`\n\n> {r['chunk'][:350]}…")

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": results})
