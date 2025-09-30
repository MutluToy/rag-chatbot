# RAG Chatbot — Document Q&A (Streamlit + FAISS)

Upload PDFs/DOCX, index them locally with FAISS, ask questions, and get grounded answers with citations (filename + page).  
Includes per-page PDF parsing, MMR diversity, recency boost, file-scoped queries, and one-click purge/reset.

---

## ✨ Features

- Local vector store (**FAISS**) with normalized embeddings (cosine similarity).
- **Per-page PDF parsing** → each chunk carries `{filename, page}` for precise citations.
- **MMR re-ranking** after over-fetch for diverse top-k results.
- **Recency boost** (newer uploads up-weighted).
- **Scoped search** to a single file (optional).
- **Delete controls**: remove a single file or **Delete ALL** (wipes index + store).
- Optional **OpenAI** generation; no key → graceful context-only fallback.
- Runs via **Docker + Nginx**; works with **ngrok** for a temporary public URL.

---

## 🏗️ Stack

- **UI:** Streamlit  
- **Retrieval:** sentence-transformers (`all-MiniLM-L6-v2`) + FAISS (Inner Product on normalized vectors ≈ cosine)  
- **Parsing:** `pypdf`, `python-docx`  
- **Serving:** Docker, docker-compose, Nginx

---

## 📁 Project Layout

├─ app.py
├─ requirements.txt
├─ docker-compose.yml
├─ Dockerfile
├─ nginx.conf
├─ .env 
└─ data/
├─ faiss_index/ # index.faiss + ids.npy
├─ store.pkl # chunks + metas
├─ corpus.version # bumps to invalidate caches
└─ uploads/ # optional: sample files