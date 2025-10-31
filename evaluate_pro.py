# evaluate_pro.py
"""
Evaluasi profesional untuk sistem RAG berbasis Groq + FAISS.
Hasil disajikan dalam tabel & grafik siap pakai untuk paper jurnal.
"""

import os, json, sqlite3, re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from nltk import word_tokenize
import sacrebleu
from tqdm import tqdm

from rag import retrieve_documents, generate_answer
from evaluate import mrr_at_k, precision_recall_at_k, f1_overlap

# Tambahan metrik akademik: nDCG, ROUGE-L, BERTScore (opsional)
from rouge_score import rouge_scorer

# === Helper ===
def ndcg_at_k(retrieved_ids, relevant, k=5):
    """
    nDCG@k untuk:
      - Binary relevance: `relevant` adalah set/list id relevan.
      - Graded relevance: `relevant` adalah dict {id: gain}, mis. {42: 3, 17: 2, ...}
    """
    # Normalisasi bentuk ground truth
    if isinstance(relevant, dict):          # graded
        rel_dict = relevant
        rel_set = set(relevant.keys())
        graded = True
    else:                                   # binary
        rel_set = set(relevant)
        rel_dict = {rid: 1 for rid in rel_set}
        graded = False

    # DCG
    dcg = 0.0
    for rank, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in rel_dict:
            gain = rel_dict[rid]
            dcg += (gain) / np.log2(rank + 1)

    # IDCG (ideal ordering)
    if graded:
        # urutkan gain tertinggi lebih dulu, ambil k teratas
        ideal_gains = sorted(rel_dict.values(), reverse=True)[:k]
    else:
        # binary: semua gain = 1, panjang ideal = min(k, jumlah relevan)
        ideal_gains = [1] * min(k, len(rel_set))

    idcg = 0.0
    for rank, gain in enumerate(ideal_gains, start=1):
        idcg += (gain) / np.log2(rank + 1)

    return (dcg / idcg) if idcg > 0 else 0.0

# === Evaluasi Profesional ===
def evaluate_pro(dataset_path: str, top_k: int = 5, save_fig=True):
    """
    Evaluasi retrieval dan generasi dengan metrik akademik.
    """
    print(f"\nEvaluasi dataset: {dataset_path} (top_k={top_k})\n")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = [json.loads(l) for l in f]

    results = []
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    for ex in tqdm(data):
        q = ex["query"]
        rel = ex.get("relevant_ids", [])
        ref = ex.get("reference", "")

        retrieved = retrieve_documents(q, top_k=top_k)
        retrieved_ids = [r["id"] for r in retrieved]

        # --- Retrieval metrics ---
        p, r = precision_recall_at_k(retrieved_ids, rel, top_k)
        mrr = mrr_at_k(retrieved_ids, rel, top_k)
        ndcg = ndcg_at_k(retrieved_ids, rel, top_k)

        # --- Generation metrics ---
        answer = generate_answer(q, retrieved)["answer"]
        f1 = f1_overlap(answer, ref)
        bleu = sacrebleu.corpus_bleu([answer], [[ref]]).score
        rougeL = rouge.score(answer, ref)["rougeL"].fmeasure

        results.append({
            "query": q,
            "Precision": p,
            "Recall": r,
            "MRR": mrr,
            "nDCG": ndcg,
            "F1": f1,
            "BLEU": bleu,
            "ROUGE-L": rougeL
        })

    df = pd.DataFrame(results)
    avg = df.mean(numeric_only=True)
    print("\n=== RATA-RATA (mean over queries) ===")
    print(avg)

    # --- Save CSV for paper table ---
    os.makedirs("results", exist_ok=True)
    csv_path = f"results/eval_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nTabel hasil tersimpan di: {csv_path}")

    # --- Grafik per-metrik ---
    if save_fig:
        plt.figure(figsize=(8,5))
        metrics = ["Precision", "Recall", "MRR", "nDCG", "F1", "BLEU", "ROUGE-L"]
        values = [avg[m] for m in metrics]
        plt.bar(metrics, values)
        plt.title("Performance Metrics of RAG System")
        plt.ylabel("Score")
        plt.ylim(0,1)
        plt.grid(axis="y", linestyle="--", alpha=0.6)
        plt.xticks(rotation=30)
        fig_path = "results/metrics_bar.png"
        plt.tight_layout()
        plt.savefig(fig_path, dpi=300)
        print(f"Gambar grafik disimpan di: {fig_path}")

    return df, avg

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="./data/eval_labeled.jsonl")
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()
    evaluate_pro(args.dataset, args.top_k)
