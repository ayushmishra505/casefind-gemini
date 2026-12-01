import io
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional

import faiss
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_DIR = os.path.join(BASE_DIR, "store")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash"

state = {}


def chunk_text(text: str, chunk_size: int = 180, overlap: int = 40):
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


def extract_text_from_upload(filename: str, content: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join([page.extract_text() or "" for page in reader.pages]).strip()
    elif lower.endswith(".txt"):
        text = content.decode("utf-8", errors="ignore").strip()
    else:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")
    if len(text) < 10:
        raise HTTPException(status_code=400, detail="Could not extract enough readable text from the file.")
    return text


def generate_gemini_analysis(query: str, hits: List[dict]) -> dict:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"status": "disabled", "output": "GEMINI_API_KEY is not configured in backend/.env."}

    if not hits:
        return {"status": "ok", "output": "No matching legal cases were retrieved for this query."}

    context = "\n\n".join(
        [f"[{h['doc_id']}] {h['title']} ({h['court']}, {h['year']}):\n{h['passage']}" for h in hits]
    )
    prompt = (
        "You are CaseFind, an Indian legal research assistant. "
        "Using ONLY the retrieved legal judgments below, answer the user's query concisely in 4-5 sentences. "
        "Cite the relevant case titles and statutory sections clearly.\n\n"
        f"User Query: {query}\n\n"
        f"Retrieved Judgments:\n{context}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return {"status": "ok", "output": response.text}
    except Exception as e:
        return {"status": "error", "output": f"Gemini API error: {str(e)}"}


def run_semantic_search(query_text: str, top_k: int, category: Optional[str], use_gemini: bool = True):
    t0 = time.perf_counter()

    query_vec = state["model"].encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = state["index"].search(query_vec, len(state["passages"]))
    query_terms = [w.lower() for w in query_text.split() if len(w) > 2]

    best_by_doc = {}
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = state["passages"][idx]
        if category and category != "All" and item["category"] != category:
            continue

        haystack = f"{item['title']} {item['category']} {item['passage']}".lower()
        keyword_hits = sum(1 for term in query_terms if term in haystack)
        boost = min(0.15, keyword_hits * 0.05)
        final_score = round(min(1.0, float(score) + boost), 4)

        doc_id = item["doc_id"]
        if doc_id not in best_by_doc or final_score > best_by_doc[doc_id]["score"]:
            best_by_doc[doc_id] = {
                "doc_id": doc_id,
                "title": item["title"],
                "court": item["court"],
                "year": item["year"],
                "category": item["category"],
                "passage": item["passage"],
                "score": final_score,
            }

    hits = sorted(best_by_doc.values(), key=lambda x: x["score"], reverse=True)[:top_k]
    gemini_result = generate_gemini_analysis(query_text, hits) if use_gemini else None
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "query": query_text[:300] + ("..." if len(query_text) > 300 else ""),
        "latency_ms": latency_ms,
        "vector_dim": int(query_vec.shape[1]),
        "query_embedding_preview": [round(float(v), 4) for v in query_vec[0][:6]],
        "gemini": gemini_result,
        "results": hits,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    index_path = os.path.join(STORE_DIR, "faiss.index")
    meta_path = os.path.join(STORE_DIR, "metadata.json")
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise RuntimeError("FAISS index not found. Run `python3 ingest.py` first.")

    state["index"] = faiss.read_index(index_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    state["passages"] = data["passages"]
    state["documents"] = data["documents"]
    state["model"] = SentenceTransformer(MODEL_NAME)
    yield
    state.clear()


app = FastAPI(title="CaseFind Gemini Semantic Search API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    category: Optional[str] = "All"
    use_gemini: bool = True


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embedding_model": MODEL_NAME,
        "llm_model": GEMINI_MODEL,
        "vector_dim": state["index"].d,
        "indexed_documents": len(state["documents"]),
        "indexed_passages": len(state["passages"]),
        "categories": sorted(list({d["category"] for d in state["documents"].values()})),
    }


@app.post("/search")
def search(req: SearchRequest):
    return run_semantic_search(req.query, req.top_k, req.category, req.use_gemini)


@app.post("/search-by-doc")
async def search_by_doc(
    file: UploadFile = File(...),
    top_k: int = Form(5),
    category: Optional[str] = Form("All"),
    use_gemini: bool = Form(True),
):
    content = await file.read()
    extracted = extract_text_from_upload(file.filename, content)
    return run_semantic_search(extracted, top_k, category, use_gemini)


@app.post("/ingest-doc")
async def ingest_document(
    title: str = Form(...),
    court: str = Form("High Court / District Court"),
    year: int = Form(2026),
    category: str = Form("Uploaded Case"),
    text: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    if file is not None:
        content = await file.read()
        doc_text = extract_text_from_upload(file.filename, content)
    elif text and len(text.strip()) >= 20:
        doc_text = text.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide a .pdf/.txt file or at least 20 characters of text.")

    doc_id = f"USR_{year}_{uuid.uuid4().hex[:6].upper()}"
    doc_record = {
        "doc_id": doc_id,
        "title": title.strip(),
        "court": court.strip(),
        "year": year,
        "category": category.strip(),
        "text": doc_text,
    }

    chunks = chunk_text(doc_text)
    new_passages = [
        {
            "chunk_id": f"{doc_id}__c{i}",
            "doc_id": doc_id,
            "title": doc_record["title"],
            "court": doc_record["court"],
            "year": doc_record["year"],
            "category": doc_record["category"],
            "passage": chunk,
        }
        for i, chunk in enumerate(chunks)
    ]

    embeddings = state["model"].encode(
        [f"{doc_record['title']}. {doc_record['category']}. {c}" for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    state["index"].add(embeddings)
    state["documents"][doc_id] = doc_record
    state["passages"].extend(new_passages)

    faiss.write_index(state["index"], os.path.join(STORE_DIR, "faiss.index"))
    with open(os.path.join(STORE_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"passages": state["passages"], "documents": state["documents"]}, f, indent=2)

    return {
        "status": "indexed",
        "doc_id": doc_id,
        "chunks_added": len(chunks),
        "vector_dim": int(embeddings.shape[1]),
        "embedding_preview": [round(float(v), 4) for v in embeddings[0][:6]],
    }


@app.get("/document/{doc_id}")
def get_document(doc_id: str):
    doc = state["documents"].get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc
