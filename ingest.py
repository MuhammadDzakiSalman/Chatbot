# ingest.py
import os
import io
import json
import sqlite3
from typing import List, Tuple
from dotenv import load_dotenv
import numpy as np
import faiss
from rag import embed_texts

from pypdf import PdfReader
import docx
load_dotenv()

DATA_CLEAN = os.getenv("DATA_CLEAN", "./data/clean")
DATA_INDEX = os.getenv("DATA_INDEX", "./data/index")
INDEX_PATH = os.path.join(DATA_INDEX, "faiss.index")
DB_PATH = os.path.join(DATA_INDEX, "metadata.sqlite")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

os.makedirs(DATA_INDEX, exist_ok=True)

def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    texts = []
    for p in reader.pages:
        txt = p.extract_text() or ""
        texts.append(txt)
    return "\n".join(texts)

def read_docx(path: str) -> str:
    d = docx.Document(path)
    return "\n".join([p.text for p in d.paragraphs])

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = text.replace("\r", "")
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + chunk_size, n)
        chunk = text[i:end]
        chunks.append(chunk)
        if end == n: break
        i = end - overlap
        if i < 0: i = 0
    return [c.strip() for c in chunks if c.strip()]

def collect_files(root: str) -> List[str]:
    exts = {".txt", ".pdf", ".docx"}
    files = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in exts:
                files.append(os.path.join(dirpath, fn))
    return files

def init_db(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            doc_path TEXT NOT NULL,
            chunk_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            meta_json TEXT
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_doc_chunk ON chunks(doc_path, chunk_id)")
    conn.commit()

def build_or_load_index(dim: int) -> faiss.Index:
    # cosine similarity via normalized vectors => IndexFlatIP
    base = faiss.IndexFlatIP(dim)
    index = faiss.IndexIDMap(base)
    return index

def ingest():
    files = collect_files(DATA_CLEAN)
    if not files:
        raise RuntimeError(f"Tidak ada file di {DATA_CLEAN} (support: PDF, DOCX, TXT)")

    # Read + chunk
    all_texts = []
    all_ids = []
    id_counter = 0

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    cur = conn.cursor()

    for path in files:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".txt":
            text = read_txt(path)
        elif ext == ".pdf":
            text = read_pdf(path)
        elif ext == ".docx":
            text = read_docx(path)
        else:
            continue

        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        for ci, ch in enumerate(chunks):
            meta = {"source": os.path.basename(path)}
            cur.execute(
                "INSERT INTO chunks(doc_path, chunk_id, text, meta_json) VALUES (?, ?, ?, ?)",
                (path, ci, ch, json.dumps(meta, ensure_ascii=False))
            )
            rowid = cur.lastrowid
            all_texts.append(ch)
            all_ids.append(rowid)
            id_counter += 1

    conn.commit()

    # Embedding + index
    vecs = embed_texts(all_texts)  # float32 normalized
    dim = vecs.shape[1]
    index = build_or_load_index(dim)
    ids_np = np.array(all_ids, dtype="int64")
    index.add_with_ids(vecs, ids_np)

    faiss.write_index(index, INDEX_PATH)
    conn.close()
    print(f"Ingest selesai. {len(all_texts)} chunk ditambahkan.")
    print(f"- FAISS: {INDEX_PATH}")
    print(f"- SQLite: {DB_PATH}")

if __name__ == "__main__":
    ingest()
