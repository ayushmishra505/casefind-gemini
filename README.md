# CaseFind — Gemini Semantic Search over Legal & Investigation Documents

Full-stack NLP semantic search engine powered by **sentence-transformers (`all-MiniLM-L6-v2`)**, **FAISS Vector DB**, **Google Gemini (`gemini-2.5-flash`)**, **FastAPI**, and **React + Tailwind CSS**.

## Features
- **Single-Word & Natural-Language Search:** Combines FAISS cosine similarity with a lightweight keyword boost.
- **Gemini Legal AI Synthesis:** Generates cited legal summaries grounded in the retrieved judgments.
- **Query by Document:** Upload a `.pdf` or `.txt` FIR/judgment to find similar precedents.
- **Live Vector DB Ingestion:** Upload or paste new cases directly into FAISS from the UI.
- **10-Query Evaluation Benchmark:** Run `python3 evaluate.py` to measure Top-1/Top-3/Top-5 Accuracy and MRR.

## Quick Start (Local)

### 1. Backend (FastAPI + FAISS + Gemini)
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 ingest.py
uvicorn api:app --reload --port 8000
```

### 2. Frontend (React + Vite + Tailwind)
Open a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

### 3. Run 10-Query Accuracy Evaluation
```bash
cd backend
source venv/bin/activate
python3 evaluate.py
```

## Push to GitHub
`.gitignore` is already configured to exclude `backend/.env`, `venv/`, and `node_modules/`.
```bash
git init
git add .
git commit -m "Initial commit: CaseFind Gemini semantic search"
gh repo create casefind-gemini --public --source=. --remote=origin --push
```

## Deploy Live
- **Backend:** Deploy `backend/` to **Hugging Face Spaces (Docker)** and add `GEMINI_API_KEY` under Space Secrets.
- **Frontend:** Deploy `frontend/` to **Vercel** and set environment variable `VITE_API_URL` to your Hugging Face Space URL.
