# rag.py
import os
import sqlite3
from typing import List, Tuple, Dict
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DATA_INDEX = os.getenv("DATA_INDEX", "./data/index")
INDEX_PATH = os.path.join(DATA_INDEX, "faiss.index")
DB_PATH = os.path.join(DATA_INDEX, "metadata.sqlite")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-70b-8192")

# ---------- Embeddings ----------
_emb_model = None
def get_embedder():
    global _emb_model
    if _emb_model is None:
        _emb_model = SentenceTransformer(EMBEDDING_MODEL)
    return _emb_model

def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_embedder()
    vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return vecs.astype("float32")

def embed_query(q: str) -> np.ndarray:
    return embed_texts([q])

# ---------- FAISS + SQLite loaders ----------
def load_faiss_and_db() -> Tuple[faiss.Index, sqlite3.Connection]:
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(f"FAISS index tidak ditemukan di {INDEX_PATH}. Jalankan ingest terlebih dahulu.")
    index = faiss.read_index(INDEX_PATH)
    conn = sqlite3.connect(DB_PATH)
    return index, conn

# ---------- Retrieval ----------
def retrieve_documents(query: str, top_k: int = 5) -> List[Dict]:
    index, conn = load_faiss_and_db()
    qv = embed_query(query)
    D, I = index.search(qv, top_k)  # cosine sim (karena sudah dinormalisasi + IndexFlatIP)
    ids = I[0].tolist()
    scores = D[0].tolist()
    # Ambil teks & metadata dari SQLite
    if len(ids) == 0 or ids[0] == -1:
        return []
    placeholders = ",".join("?" for _ in ids)
    cur = conn.cursor()
    cur.execute(f"""
        SELECT chunks.id, chunks.text, chunks.doc_path, chunks.chunk_id, chunks.meta_json
        FROM chunks
        WHERE chunks.id IN ({placeholders})
    """, ids)
    rows = cur.fetchall()
    # Map agar urutan sesuai skor
    rowmap = {r[0]: r for r in rows}
    results = []
    for _id, score in zip(ids, scores):
        if _id in rowmap:
            r = rowmap[_id]
            results.append({
                "id": r[0],
                "text": r[1],
                "doc_path": r[2],
                "chunk_id": r[3],
                "meta_json": r[4],
                "score": float(score)
            })
    conn.close()
    return results

# ---------- Generation (Groq) ----------
def _groq_client() -> Groq:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY tidak ter-set di .env")
    return Groq(api_key=GROQ_API_KEY)

def build_prompt(query: str, contexts: List[Dict], max_tokens_ctx: int = 2800) -> str:
    # Gabungkan konteks hingga batas kasar token/karakter
    selected = []
    total = 0
    for c in contexts:
        t = c["text"].strip()
        if total + len(t) > max_tokens_ctx:
            break
        selected.append(t)
        total += len(t)
    context_block = "\n\n---\n\n".join(selected) if selected else "Tidak ada konteks yang ditemukan."
    system = (
        "Anda adalah asisten yang mengacu ketat pada konteks. "
        "Jika jawabannya tidak ada di konteks, katakan dengan jujur anda tidak menemukan jawabannya."
    )
    user = f"""
[INSTRUKSI]
Jawab ringkas, faktual, dan sitir potongan konteks yang relevan (dengan menyebut 'dokumen' & 'chunk_id').

[PERTANYAAN]
{query}

[KONTEX]
{context_block}
"""
    return system, user

def generate_answer(query: str, retrieved: List[Dict]) -> Dict:
    system, user = build_prompt(query, retrieved)
    client = _groq_client()
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        temperature=0.0,
        max_tokens=200,
    )
    answer = completion.choices[0].message.content
    return {
        "answer": answer,
        "sources": [
            {"doc_path": r["doc_path"], "chunk_id": r["chunk_id"], "score": r["score"]}
            for r in retrieved
        ]
    }
