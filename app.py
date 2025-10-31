# app.py
import os
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Body
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import shutil

from rag import retrieve_documents, generate_answer
import subprocess

load_dotenv()

DATA_CLEAN = os.getenv("DATA_CLEAN", "./data/clean")
TOP_K = int(os.getenv("TOP_K", "5"))

app = FastAPI(title="RAG + Groq API", version="0.1.0")

class ChatRequest(BaseModel):
    query: str
    top_k: Optional[int] = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ingest")
async def ingest_endpoint(files: List[UploadFile] = File(default=None)):
    """
    - Jika file diunggah, simpan ke DATA_CLEAN lalu jalankan ingest.
    - Jika tidak ada file, jalankan ingest atas semua file di DATA_CLEAN.
    """
    os.makedirs(DATA_CLEAN, exist_ok=True)
    if files:
        for f in files:
            dest = os.path.join(DATA_CLEAN, f.filename)
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out)

    # Jalankan ingest.py sebagai subprocess agar bersih state-nya
    try:
        subprocess.check_call(["python", "ingest.py"])
        return {"status": "ok", "detail": "Ingest selesai"}
    except subprocess.CalledProcessError as e:
        return JSONResponse(status_code=500, content={"status": "error", "detail": str(e)})

@app.post("/chat")
async def chat(req: ChatRequest):
    top_k = req.top_k or TOP_K
    retrieved = retrieve_documents(req.query, top_k=top_k)
    result = generate_answer(req.query, retrieved)
    return result
