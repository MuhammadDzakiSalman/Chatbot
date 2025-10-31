# tools/auto_label_eval.py
import os, json, sqlite3, re
from pathlib import Path

DATA_INDEX = os.getenv("DATA_INDEX", "./data/index")
DB_PATH = os.path.join(DATA_INDEX, "metadata.sqlite")

EVAL_IN  = "./data/eval.jsonl"
EVAL_OUT = "./data/eval_labeled.jsonl"

# Frasa kunci ekstra per domain dokumen agar labeling makin stabil
DOC_HINTS = {
    "teknologi_ai.txt": [
        "kecerdasan buatan", "artificial intelligence", "pembelajaran mesin",
        "machine learning", "deep learning", "jaringan saraf", "LLM", "model bahasa besar"
    ],
    "energi_terbarukan.txt": [
        "energi terbarukan", "energi surya", "panel surya", "fotovoltaik",
        "turbin angin", "angin", "gas rumah kaca", "berkelanjutan"
    ],
    "perubahan_iklim.txt": [
        "perubahan iklim", "pemanasan global", "gas rumah kaca",
        "karbon dioksida", "CO2", "metana", "kenaikan permukaan laut", "cuaca ekstrem"
    ],
    "ekonomi_digital.txt": [
        "ekonomi digital", "fintech", "e-commerce", "big data", "komputasi awan",
        "kecerdasan buatan", "transformasi digital", "keamanan siber"
    ],
    "groq_llm.txt": [
        "Groq", "Groq API", "LLM", "model bahasa besar", "latensi rendah",
        "prosesor", "arsitektur paralel", "RAG", "FastAPI", "Streamlit"
    ]
}

def load_chunks(conn):
    cur = conn.cursor()
    cur.execute("SELECT id, doc_path, chunk_id, text FROM chunks")
    rows = cur.fetchall()
    chunks = []
    for rid, path, cid, text in rows:
        chunks.append({
            "id": rid,
            "doc_path": path,
            "chunk_id": cid,
            "text": text.lower()
        })
    return chunks

def select_relevant_ids(query, reference, chunks):
    q = (query or "").lower()
    ref = (reference or "").lower()

    # Buat set kata kunci dari reference (utama) + query (cadangan)
    # Ambil noun-ish words sederhana: huruf panjang >= 4
    tokens = set(re.findall(r"[a-zA-Z\u00C0-\u024F\u0100-\u017F\u0180-\u024F\u1E00-\u1EFF]{4,}", ref))
    if len(tokens) < 3:
        tokens |= set(re.findall(r"[a-zA-Z\u00C0-\u024F\u0100-\u017F\u0180-\u024F\u1E00-\u1EFF]{4,}", q))

    # Tambahkan hints jika query terlihat mengarah ke suatu dokumen
    for fname, hints in DOC_HINTS.items():
        signal = any(h.lower() in q or h.lower() in ref for h in hints)
        if signal:
            tokens |= set([h.lower() for h in hints])

    # Skoring chunk berdasar frekuensi kemunculan kata kunci
    scores = []
    for ch in chunks:
        score = 0
        for t in tokens:
            if t in ch["text"]:
                score += 1
        scores.append((score, ch["id"]))

    scores.sort(reverse=True)
    # Ambil semua id dengan skor >= 1 (mengandung minimal satu keyword)
    candidate_ids = [cid for s, cid in scores if s >= 1]

    # Jika belum ada yang match, fallback ke dokumen judul via heuristik ringan
    if not candidate_ids:
        if "kecerdasan buatan" in q or "ai" in q:
            candidate_ids = [c["id"] for c in chunks if c["doc_path"].endswith("teknologi_ai.txt")]
        elif "energi" in q:
            candidate_ids = [c["id"] for c in chunks if c["doc_path"].endswith("energi_terbarukan.txt")]
        elif "iklim" in q or "pemanasan" in q:
            candidate_ids = [c["id"] for c in chunks if c["doc_path"].endswith("perubahan_iklim.txt")]
        elif "ekonomi digital" in q or "fintech" in q or "e-commerce" in q:
            candidate_ids = [c["id"] for c in chunks if c["doc_path"].endswith("ekonomi_digital.txt")]
        elif "groq" in q or "llm" in q:
            candidate_ids = [c["id"] for c in chunks if c["doc_path"].endswith("groq_llm.txt")]

    # Batasi agar tidak terlalu banyak; ambil top-N
    N = 10
    return candidate_ids[:N]

def main():
    assert os.path.exists(DB_PATH), f"DB tidak ditemukan: {DB_PATH}. Jalankan ingest dulu."
    conn = sqlite3.connect(DB_PATH)
    chunks = load_chunks(conn)

    labeled = []
    with open(EVAL_IN, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            if ex.get("relevant_ids"):
                labeled.append(ex)
                continue
            rel = select_relevant_ids(ex.get("query",""), ex.get("reference",""), chunks)
            ex["relevant_ids"] = rel
            labeled.append(ex)

    Path(EVAL_OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        for ex in labeled:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Selesai. Tersimpan ke: {EVAL_OUT}")

if __name__ == "__main__":
    main()
