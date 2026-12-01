import json
import os
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_DIR = os.path.join(BASE_DIR, "store")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EVAL_QUERIES = [
    ("Can police arrest someone immediately without prior notice in a dowry complaint?", "SC_2014_ARNESHKUMAR"),
    ("Are police legally required to file an FIR as soon as a serious crime is reported?", "SC_2013_LALITAKUMARI"),
    ("Why was the law punishing offensive online social media posts struck down?", "SC_2015_SHREYASINGHAL"),
    ("What certification is needed to present CCTV video or phone records as evidence?", "SC_2020_ARJUNPANDITRAO"),
    ("Guidelines for early settlement and compounding in dishonoured cheque cases", "SC_2010_DAMODARPRABHU"),
    ("Is personal digital privacy protected as a fundamental constitutional right in India?", "SC_2017_PUTTASWAMY"),
    ("Rules on default bail when investigators fail to submit a charge sheet on time", "SC_2022_SATENDERANTIL"),
    ("Anticipatory bail rejected in fake bank call center OTP scam using forged SIMs", "DEL_2021_CYBERFRAUD"),
    ("What must the prosecution prove to convict someone for driving a person to suicide?", "SC_2019_PAWANKUMAR"),
    ("When does government land acquisition lapse if compensation is deposited in treasury?", "SC_2020_INDOREDEV"),
]


def evaluate():
    index = faiss.read_index(os.path.join(STORE_DIR, "faiss.index"))
    with open(os.path.join(STORE_DIR, "metadata.json"), "r", encoding="utf-8") as f:
        passages = json.load(f)["passages"]

    model = SentenceTransformer(MODEL_NAME)
    hits_at_1 = hits_at_3 = hits_at_5 = 0
    reciprocal_ranks = []

    print(f"{'#':<3} {'Expected Doc':<24} {'Rank':<6} {'Top-1 Match':<24} {'Score'}")
    print("-" * 72)

    for i, (query, expected_doc) in enumerate(EVAL_QUERIES, 1):
        q_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores, indices = index.search(q_vec, min(len(passages), 20))

        ranked_docs = []
        top_score = 0.0
        for score, idx in zip(scores[0], indices[0]):
            doc_id = passages[idx]["doc_id"]
            if doc_id not in ranked_docs:
                if not ranked_docs:
                    top_score = float(score)
                ranked_docs.append(doc_id)

        rank = ranked_docs.index(expected_doc) + 1 if expected_doc in ranked_docs else None
        if rank == 1:
            hits_at_1 += 1
        if rank and rank <= 3:
            hits_at_3 += 1
        if rank and rank <= 5:
            hits_at_5 += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        print(f"{i:<3} {expected_doc:<24} {str(rank or 'Miss'):<6} {ranked_docs[0]:<24} {top_score:.4f}")

    n = len(EVAL_QUERIES)
    print("\n=== Retrieval Evaluation Summary ===")
    print(f"Top-1 Accuracy (Recall@1): {hits_at_1}/{n} ({hits_at_1 / n * 100:.1f}%)")
    print(f"Top-3 Accuracy (Recall@3): {hits_at_3}/{n} ({hits_at_3 / n * 100:.1f}%)")
    print(f"Top-5 Accuracy (Recall@5): {hits_at_5}/{n} ({hits_at_5 / n * 100:.1f}%)")
    print(f"Mean Reciprocal Rank (MRR): {sum(reciprocal_ranks) / n:.4f}")


if __name__ == "__main__":
    evaluate()
