import json
import os
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_JSON = os.path.join(BASE_DIR, "data", "ildc_sample.json")
STORE_DIR = os.path.join(BASE_DIR, "store")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_WORDS = 180
OVERLAP_WORDS = 40


def chunk_text(text: str, chunk_size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS):
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()]
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


def build_index():
    os.makedirs(STORE_DIR, exist_ok=True)
    with open(DATA_JSON, "r", encoding="utf-8") as f:
        docs = json.load(f)

    passages = []
    full_docs = {}

    for doc in docs:
        full_docs[doc["doc_id"]] = doc
        for idx, chunk in enumerate(chunk_text(doc["text"])):
            passages.append({
                "chunk_id": f"{doc['doc_id']}__c{idx}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "court": doc["court"],
                "year": doc["year"],
                "category": doc["category"],
                "passage": chunk,
            })

    print(f"Loaded {len(docs)} documents -> {len(passages)} searchable passages.")
    model = SentenceTransformer(MODEL_NAME)
    texts = [f"{p['title']}. {p['category']}. {p['passage']}" for p in passages]
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, os.path.join(STORE_DIR, "faiss.index"))
    with open(os.path.join(STORE_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"passages": passages, "documents": full_docs}, f, indent=2)

    print(f"Saved FAISS index ({index.ntotal} vectors, dim={embeddings.shape[1]}) to {STORE_DIR}/")


if __name__ == "__main__":
    build_index()
