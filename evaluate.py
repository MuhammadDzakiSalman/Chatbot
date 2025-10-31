# evaluate.py
"""
Format dataset evaluasi (JSONL) contoh (./data/eval.jsonl):
{"query":"Apa definisi X?","relevant_ids":[12,15],"reference":"X adalah ..."}
{"query":"Kapan Y?","relevant_ids":[101],"reference":"Y terjadi pada ..."}
- relevant_ids: daftar 'chunks.id' yang seharusnya muncul di hasil retrieval
- reference: jawaban acuan untuk evaluasi generatif (BLEU/F1)
"""

import json
from typing import List, Dict
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import sacrebleu
from nltk import word_tokenize
import nltk

from rag import retrieve_documents, generate_answer

# Pastikan resource NLTK tersedia
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

def precision_recall_at_k(retrieved_ids: List[int], relevant_ids: List[int], k: int) -> (float, float):
    pred = [1 if rid in relevant_ids else 0 for rid in retrieved_ids[:k]]
    y_true = [1 if rid in retrieved_ids[:k] else 0 for rid in relevant_ids]  # untuk recall, total relevan = len(relevant_ids)
    # Precision@k
    if len(pred) == 0:
        p = 0.0
    else:
        p = sum(pred) / len(pred)
    # Recall@k
    if len(relevant_ids) == 0:
        r = 0.0
    else:
        r = sum(1 for rid in relevant_ids if rid in retrieved_ids[:k]) / len(relevant_ids)
    return p, r

def mrr_at_k(retrieved_ids: List[int], relevant_ids: List[int], k: int) -> float:
    for rank, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0

def f1_overlap(pred_text: str, ref_text: str) -> float:
    p_tokens = set(word_tokenize(pred_text.lower()))
    r_tokens = set(word_tokenize(ref_text.lower()))
    if not p_tokens or not r_tokens:
        return 0.0
    tp = len(p_tokens & r_tokens)
    prec = tp / len(p_tokens)
    rec = tp / len(r_tokens)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)

def evaluate(dataset_path: str, top_k: int = 5):
    P, R, MRRs, F1s, BLEUs = [], [], [], [], []

    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            query = ex["query"]
            relevant_ids = ex.get("relevant_ids", [])
            reference = ex.get("reference", "")

            # Retrieval
            retrieved = retrieve_documents(query, top_k=top_k)
            retrieved_ids = [r["id"] for r in retrieved]
            p, r = precision_recall_at_k(retrieved_ids, relevant_ids, top_k)
            mrr = mrr_at_k(retrieved_ids, relevant_ids, top_k)
            P.append(p); R.append(r); MRRs.append(mrr)

            # Generation
            gen = generate_answer(query, retrieved)["answer"]
            F1s.append(f1_overlap(gen, reference))
            BLEUs.append(sacrebleu.corpus_bleu([gen], [[reference]]).score)

    results = {
        "Precision@k": float(np.mean(P)) if P else 0.0,
        "Recall@k": float(np.mean(R)) if R else 0.0,
        "MRR@k": float(np.mean(MRRs)) if MRRs else 0.0,
        "F1-overlap": float(np.mean(F1s)) if F1s else 0.0,
        "BLEU": float(np.mean(BLEUs)) if BLEUs else 0.0,
        "k": top_k
    }
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="./data/eval.jsonl")
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()
    evaluate(args.dataset, top_k=args.top_k)
