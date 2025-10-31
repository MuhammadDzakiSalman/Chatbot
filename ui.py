# ui.py
import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="RAG + Groq", page_icon="💬", layout="wide")
st.title("💬 RAG + Groq API (FAISS + SQLite)")

with st.sidebar:
    st.header("Ingest Dokumen")
    files = st.file_uploader("Upload PDF/DOCX/TXT", type=["pdf","docx","txt"], accept_multiple_files=True)
    if st.button("Ingest"):
        files_to_send = [("files", (f.name, f.getvalue())) for f in files] if files else None
        if files_to_send:
            resp = requests.post(f"{API_BASE}/ingest", files=files_to_send, timeout=1200)
        else:
            resp = requests.post(f"{API_BASE}/ingest", timeout=1200)
        st.success(resp.json())

st.subheader("Chat")
q = st.text_input("Pertanyaan")
top_k = st.number_input("Top K", min_value=1, max_value=20, value=int(os.getenv("TOP_K", "5")))
if st.button("Kirim") and q:
    resp = requests.post(f"{API_BASE}/chat", json={"query": q, "top_k": top_k})
    data = resp.json()
    st.markdown("### Jawaban")
    st.write(data.get("answer", ""))
    st.markdown("### Sumber")
    for s in data.get("sources", []):
        st.write(f"- `{s['doc_path']}` (chunk_id={s['chunk_id']}, score={s['score']:.4f})")
