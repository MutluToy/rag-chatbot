import os
import io
import time
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Any, Iterable

import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document as DocxDocument

# Must be first Streamlit call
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

# -------- Optional OpenAI (for generation step)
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

QA_CACHE: Dict[str, Tuple[str, List[Dict[str, Any]]]] = {}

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

def rebuild_index_from_store():
    """Re-embed all chunks and recreate FAISS from the current store."""
    store = load_store()
    # empty index
    dim = get_embedding_model().get_sentence_embedding_dimension()
    index = faiss.IndexFlatIP(dim)
    id_map = np.empty((0,), dtype=np.int64)

    if store["chunks"]:
        embs = embed_texts(store["chunks"])
        index.add(embs)
        id_map = np.arange(embs.shape[0], dtype=np.int64)

    save_faiss(index, id_map)
    bump_corpus_version()
    # also clear in-memory QA cache 
    QA_CACHE.clear()


# ---------------- IO helpers ----------------
def read_pdf_pages(file_bytes: bytes) -> List[Tuple[int, str]]:
    """Return a list of (page_number, text) starting at 1."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: List[Tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        pages.append((i, txt))
    return pages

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
def embed_texts(texts: List[str]):
    model = get_embedding_model()
    embs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return embs

def mmr_select(query_emb: np.ndarray, doc_embs: np.ndarray, k: int = 5, lambda_mult: float = 0.5):
    """
    Maximal Marginal Relevance selection.
    query_emb: (d,)
    doc_embs:  (n, d) normalized
    Returns: list of indices (length k) into doc_embs
    """
    n = doc_embs.shape[0]
    if n == 0:
        return []
    k = min(k, n)

    sim_to_query = (doc_embs @ query_emb)  # (n,)
    selected = []
    candidates = list(range(n))

    first = int(np.argmax(sim_to_query))
    selected.append(first)
    candidates.remove(first)

    while len(selected) < k and candidates:
        selected_embs = doc_embs[selected]       # (m, d)
        sim_to_selected = doc_embs[candidates] @ selected_embs.T  # (cand, m)
        max_sim_to_selected = sim_to_selected.max(axis=1) if selected_embs.ndim == 2 else np.zeros(len(candidates))
        mmr_scores = lambda_mult * sim_to_query[candidates] - (1 - lambda_mult) * max_sim_to_selected
        next_idx_local = int(np.argmax(mmr_scores))
        next_global = candidates[next_idx_local]
        selected.append(next_global)
        candidates.remove(next_global)

    return selected

def list_documents():
    """Return (doc_names_sorted_newest_first, name->latest_ts)."""
    store = load_store()
    latest: Dict[str, float] = {}
    for m in store["metas"]:
        fn = m.get("filename")
        ts = m.get("ts", 0.0)
        if not fn:
            continue
        if fn not in latest or ts > latest[fn]:
            latest[fn] = ts
    names_sorted = sorted(latest.keys(), key=lambda n: latest[n], reverse=True)
    return names_sorted, latest

@st.cache_data(show_spinner=False)
def add_to_index(chunks: List[str], metas: List[Dict[str, Any]]):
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

    bump_corpus_version()
    return len(chunks)

def search(query: str, k=5, fetch_k=50, lambda_mult=0.5,
           allow_files: Iterable[str] | None = None, recency_boost: float = 0.2):
    """
    Composite retrieval:
      1) FAISS over-fetch (fetch_k)
      2) Map FAISS rows -> store rows via id_map
      3) Filter by allow_files (if provided)
      4) Re-score with recency boost (normalized timestamp)
      5) Take top-N and run MMR for diversity
    """
    store = load_store()
    if not store["chunks"]:
        return []

    dim = get_embedding_model().get_sentence_embedding_dimension()
    index, id_map = init_faiss_index(dim)

    # Guard: if the id_map is missing or shorter than the index, rebuild
    if id_map is None or id_map.shape[0] != index.ntotal:
        rebuild_index_from_store()
        index, id_map = init_faiss_index(dim)

    q_emb = embed_texts([query])[0]  # (d,)
    fetch_k = min(fetch_k, index.ntotal)
    if fetch_k == 0:
        return []

    D, I = index.search(np.expand_dims(q_emb, 0), fetch_k)

    # Translate FAISS rows -> store rows, drop out-of-range defensively
    faiss_rows = [r for r in I[0] if r != -1]
    store_rows = []
    for r in faiss_rows:
        if 0 <= r < id_map.shape[0]:
            s_idx = int(id_map[r])
            if 0 <= s_idx < len(store["chunks"]):
                store_rows.append((r, s_idx))  # keep FAISS row with mapped store row

    if not store_rows:
        return []

    # Normalize timestamps for recency
    all_ts = [m.get("ts", 0.0) for m in store["metas"]] or [0.0]
    tmin, tmax = min(all_ts), max(all_ts)
    def rnorm(ts: float) -> float:
        if tmax == tmin:
            return 0.0
        return (ts - tmin) / (tmax - tmin)

    # Build candidate list with composite score
    candidates = []
    for rank, (faiss_row, s_idx) in enumerate(store_rows):
        meta = store["metas"][s_idx]
        fn = meta.get("filename", "")
        if allow_files and fn not in allow_files:
            continue
        base = float(D[0][rank])  # FAISS similarity for this rank
        score = base + recency_boost * rnorm(meta.get("ts", 0.0))
        candidates.append((score, s_idx))

    if not candidates:
        return []

    # Take the best N by composite score, then MMR within that set
    candidates.sort(key=lambda t: t[0], reverse=True)
    top_store_idxs = [s_idx for _, s_idx in candidates[:max(k*5, k)]]

    cand_texts = [store["chunks"][i] for i in top_store_idxs]
    cand_metas = [store["metas"][i] for i in top_store_idxs]
    cand_embs = embed_texts(cand_texts)

    selected_local = mmr_select(q_emb, cand_embs, k=k, lambda_mult=lambda_mult)

    results = []
    for li in selected_local:
        gi = top_store_idxs[li]
        results.append({"chunk": store["chunks"][gi], "meta": store["metas"][gi]})
    return results

# ---------------- Generation ----------------
def generate_answer(query: str, contexts: List[str]) -> str:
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
            msg = f"(OpenAI error: {e!s})\n\nShowing best-matching context instead:\n\n"
            return msg + (contexts[0] if contexts else "No context found. Please upload documents first.")
    else:
        return (
            "(No OpenAI key set; showing best-matching context.)\n\n" +
            (contexts[0] if contexts else "No context found. Please upload documents first.")
        )

# ---------------- UI ----------------
require_auth()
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
                    ts = time.time()  # timestamp for this file batch
                    if f.type == "application/pdf" or f.name.lower().endswith(".pdf"):
                        # per-page parsing, attach page numbers
                        pages = read_pdf_pages(f.read())
                        all_chunks, all_metas = [], []
                        for page_num, page_text in pages:
                            chunks = chunk_text(page_text)
                            metas = [{"filename": f.name, "page": page_num, "ts": ts} for _ in chunks]
                            all_chunks.extend(chunks)
                            all_metas.extend(metas)
                    else:
                        text = read_docx(f.read())
                        chunks = chunk_text(text)
                        all_chunks = chunks
                        all_metas = [{"filename": f.name, "ts": ts} for _ in chunks]
                except Exception as e:
                    st.error(f"Failed to read {f.name}: {e}")
                    continue

                total_chunks += add_to_index(all_chunks, all_metas)
            st.success(f"Indexed {total_chunks} chunks. You can ask questions now.")

    # ---- Retrieval controls ----
    st.divider()
    st.subheader("Search scope")
    doc_names, _latest = list_documents()
    if doc_names:
        selected_files = st.multiselect(
            "Limit retrieval to files",
            options=doc_names,
            default=doc_names[:1],   # default to newest
            help="Pick files to restrict search. Leave empty to search all."
        )
    else:
        selected_files = []

    recency_boost = st.slider(
        "Recency boost",
        min_value=0.0, max_value=1.0, value=0.25, step=0.05,
        help="Favor newer uploads when scores are similar."
    )

    # ---- Delete controls ----
    st.divider()
    st.subheader("Manage documents")
    if doc_names:
        del_choice = st.multiselect("Select files to delete", options=doc_names)
        cols = st.columns(2)
        with cols[0]:
            if st.button("🗑️ Delete selected"):
                if not del_choice:
                    st.warning("Choose at least one file to delete.")
                else:
                    store = load_store()
                    keep_chunks, keep_metas = [], []
                    for ch, m in zip(store["chunks"], store["metas"]):
                        if m.get("filename") not in del_choice:
                            keep_chunks.append(ch)
                            keep_metas.append(m)
                    store["chunks"] = keep_chunks
                    store["metas"] = keep_metas
                    save_store(store)
                    rebuild_index_from_store()
                    st.success(f"Deleted {len(del_choice)} file(s) and rebuilt index.")
                    st.rerun()
        with cols[1]:
            if st.button("🧹 Delete ALL", help="Remove every document and reset the index."):
                save_store({"chunks": [], "metas": []})
                rebuild_index_from_store()
                st.success("All documents removed.")
                st.rerun()

with st.expander("ℹ️ About this app"):
    st.write("This RAG chatbot lets you upload PDFs/DOCX, builds a FAISS index, retrieves relevant chunks, and uses an LLM to answer with citations. Stack: Streamlit · Sentence-Transformers · FAISS · OpenAI · Docker · Nginx.")

st.divider()

# If nothing is indexed yet, show onboarding (empty state)
_store = load_store()
_index_exists = (INDEX_DIR / "index.faiss").exists()
if not _store["chunks"] and not _index_exists:
    render_onboarding()

# Ensure FAISS and store are consistent on boot
try:
    dim = get_embedding_model().get_sentence_embedding_dimension()
    idx, id_map = init_faiss_index(dim)
    if id_map is None or id_map.shape[0] != idx.ntotal or len(load_store()["chunks"]) < idx.ntotal:
        rebuild_index_from_store()
except Exception:
    rebuild_index_from_store()


# --- Chat UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{role, content, sources}]

def render_sources(items: List[Dict[str, Any]]):
    for i, s in enumerate(items, 1):
        fname = s['meta'].get('filename', '')
        page = s['meta'].get('page')
        label = f"`{fname}`" + (f" — p.{page}" if page else "")
        st.markdown(f"**{i}.** {label}\n\n> {s['chunk'][:350]}…")

# Show current scope (optional)
if doc_names:
    scope_txt = ", ".join(selected_files) if selected_files else "All files"
    st.info(f"Searching in: **{scope_txt}** · Recency boost: **{recency_boost:.2f}**")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                render_sources(m["sources"])

# Allow example chips to prefill a prompt
queued = st.session_state.pop("queued_prompt", None)
prompt = queued or st.chat_input("Ask about your documents…")

if prompt:
    key = cache_key(prompt)
    if key in QA_CACHE:
        answer, results = QA_CACHE[key]
    else:
        results = search(
            prompt, k=5, fetch_k=50, lambda_mult=0.5,
            allow_files=selected_files or None, recency_boost=recency_boost
        )
        contexts = [r["chunk"] for r in results]
        answer = generate_answer(prompt, contexts)
        QA_CACHE[key] = (answer, results)

    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        st.write(answer)
        if results:
            with st.expander("Sources"):
                render_sources(results)

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": results})
