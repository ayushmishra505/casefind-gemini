import { useEffect, useState } from "react";
import {
  Search,
  Scale,
  FileText,
  Clock,
  X,
  Sparkles,
  Database,
  Upload,
  Cpu,
  ArrowRight,
  PlusCircle,
  CheckCircle2,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const SAMPLE_QUERIES = [
  "bail",
  "phishing",
  "Can police arrest without notice in a dowry harassment case?",
  "Is a certificate mandatory to submit CCTV footage in court?",
  "Rules for settling bounced cheque disputes early",
];

export default function App() {
  const [activeTab, setActiveTab] = useState("search");
  const [searchMode, setSearchMode] = useState("text");

  const [query, setQuery] = useState("");
  const [queryFile, setQueryFile] = useState(null);
  const [topK, setTopK] = useState(5);
  const [category, setCategory] = useState("All");
  const [useGemini, setUseGemini] = useState(true);
  const [categories, setCategories] = useState(["All"]);
  const [stats, setStats] = useState({ docs: 0, passages: 0, dim: 384 });
  const [results, setResults] = useState([]);
  const [geminiOutput, setGeminiOutput] = useState(null);
  const [latency, setLatency] = useState(null);
  const [vectorPreview, setVectorPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeDoc, setActiveDoc] = useState(null);

  const [docTitle, setDocTitle] = useState("");
  const [docCourt, setDocCourt] = useState("Supreme Court of India");
  const [docYear, setDocYear] = useState(2026);
  const [docCategory, setDocCategory] = useState("Criminal / Investigation");
  const [docText, setDocText] = useState("");
  const [docFile, setDocFile] = useState(null);
  const [ingestStatus, setIngestStatus] = useState(null);
  const [ingesting, setIngesting] = useState(false);

  const fetchHealth = () => {
    fetch(`${API_BASE}/health`)
      .then((res) => res.json())
      .then((data) => {
        setStats({
          docs: data.indexed_documents,
          passages: data.indexed_passages,
          dim: data.vector_dim || 384,
        });
        setCategories(["All", ...(data.categories || [])]);
        setError("");
      })
      .catch(() => setError("Backend not reachable. Start FastAPI on port 8000."));
  };

  useEffect(() => {
    fetchHealth();
  }, []);

  const runTextSearch = async (searchText = query) => {
    const q = searchText.trim();
    if (!q) return;
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, top_k: topK, category, use_gemini: useGemini }),
      });
      if (!res.ok) throw new Error("Search request failed");
      const data = await res.json();
      setResults(data.results || []);
      setGeminiOutput(data.gemini || null);
      setLatency(data.latency_ms);
      setVectorPreview(data.query_embedding_preview);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const runDocSearch = async (e) => {
    e.preventDefault();
    if (!queryFile) {
      setError("Please select a .pdf or .txt document first.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", queryFile);
      formData.append("top_k", topK);
      formData.append("category", category);
      formData.append("use_gemini", useGemini);

      const res = await fetch(`${API_BASE}/search-by-doc`, { method: "POST", body: formData });
      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.detail || "Document search failed");
      }
      const data = await res.json();
      setResults(data.results || []);
      setGeminiOutput(data.gemini || null);
      setLatency(data.latency_ms);
      setVectorPreview(data.query_embedding_preview);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleIngest = async (e) => {
    e.preventDefault();
    if (!docTitle.trim()) return;
    setIngesting(true);
    setError("");
    setIngestStatus(null);
    try {
      const formData = new FormData();
      formData.append("title", docTitle);
      formData.append("court", docCourt);
      formData.append("year", docYear);
      formData.append("category", docCategory);
      if (docFile) formData.append("file", docFile);
      else formData.append("text", docText);

      const res = await fetch(`${API_BASE}/ingest-doc`, { method: "POST", body: formData });
      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.detail || "Failed to index document");
      }
      setIngestStatus(await res.json());
      setDocTitle("");
      setDocText("");
      setDocFile(null);
      fetchHealth();
    } catch (err) {
      setError(err.message);
    } finally {
      setIngesting(false);
    }
  };

  const openDocument = async (docId) => {
    const res = await fetch(`${API_BASE}/document/${docId}`);
    if (res.ok) setActiveDoc(await res.json());
  };

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      <header className="border-b border-slate-800/80 bg-[#0d1321]/90 backdrop-blur sticky top-0 z-10">
        <div className="max-w-5xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-indigo-500/15 border border-indigo-500/30 text-indigo-400">
              <Scale className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">CaseFind</h1>
              <p className="text-xs text-slate-400">Semantic Search + Gemini Legal AI</p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="flex bg-slate-900 border border-slate-800 rounded-xl p-1 text-xs">
              <button
                onClick={() => { setActiveTab("search"); setError(""); }}
                className={`px-3 py-1.5 rounded-lg font-medium transition cursor-pointer ${
                  activeTab === "search" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
                }`}
              >
                Semantic Search
              </button>
              <button
                onClick={() => { setActiveTab("ingest"); setError(""); }}
                className={`px-3 py-1.5 rounded-lg font-medium transition cursor-pointer flex items-center gap-1.5 ${
                  activeTab === "ingest" ? "bg-emerald-600 text-white" : "text-slate-400 hover:text-white"
                }`}
              >
                <PlusCircle className="w-3.5 h-3.5" /> Add Docs
              </button>
            </div>

            <div className="hidden sm:flex items-center gap-2 text-xs text-slate-400 bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-full">
              <Database className="w-3.5 h-3.5 text-emerald-400" />
              <span>{stats.docs} Docs · {stats.passages} Vectors</span>
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-6 py-7">
        {/* Pipeline Visualizer */}
        <div className="mb-6 p-4 rounded-2xl bg-[#0e1525] border border-slate-800/90">
          <div className="grid grid-cols-1 md:grid-cols-7 items-center gap-2 text-xs">
            <div className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-center">
              <FileText className="w-4 h-4 text-sky-400 mx-auto mb-1" />
              <div className="font-medium text-slate-200">Word / Doc</div>
              <div className="text-[10px] text-slate-500">Query Input</div>
            </div>
            <ArrowRight className="w-4 h-4 text-slate-600 mx-auto hidden md:block" />
            <div className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-center">
              <Cpu className="w-4 h-4 text-indigo-400 mx-auto mb-1" />
              <div className="font-medium text-slate-200">Embeddings</div>
              <div className="text-[10px] font-mono text-amber-300/90 truncate">
                {vectorPreview ? `(${vectorPreview.slice(0, 2).join(", ")}...)` : "all-MiniLM-L6-v2"}
              </div>
            </div>
            <ArrowRight className="w-4 h-4 text-slate-600 mx-auto hidden md:block" />
            <div className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-center">
              <Database className="w-4 h-4 text-emerald-400 mx-auto mb-1" />
              <div className="font-medium text-slate-200">FAISS DB</div>
              <div className="text-[10px] text-emerald-400">Cosine + Boost</div>
            </div>
            <ArrowRight className="w-4 h-4 text-slate-600 mx-auto hidden md:block" />
            <div className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 text-center">
              <Sparkles className="w-4 h-4 text-sky-400 mx-auto mb-1" />
              <div className="font-medium text-slate-200">Gemini AI</div>
              <div className="text-[10px] text-sky-400">Legal Synthesis</div>
            </div>
          </div>
        </div>

        {error && (
          <div className="mb-6 p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm">
            {error}
          </div>
        )}

        {activeTab === "search" && (
          <>
            <div className="bg-[#111827] border border-slate-800 rounded-2xl p-5 shadow-xl">
              <div className="flex items-center gap-2 mb-4 text-xs">
                <button
                  onClick={() => setSearchMode("text")}
                  className={`px-3 py-1.5 rounded-lg border transition cursor-pointer ${
                    searchMode === "text"
                      ? "bg-indigo-500/15 border-indigo-500/50 text-indigo-300"
                      : "bg-slate-900 border-slate-800 text-slate-400"
                  }`}
                >
                  Query by Word / Sentence
                </button>
                <button
                  onClick={() => setSearchMode("doc")}
                  className={`px-3 py-1.5 rounded-lg border transition cursor-pointer flex items-center gap-1.5 ${
                    searchMode === "doc"
                      ? "bg-indigo-500/15 border-indigo-500/50 text-indigo-300"
                      : "bg-slate-900 border-slate-800 text-slate-400"
                  }`}
                >
                  <Upload className="w-3.5 h-3.5" /> Query by Document (.pdf / .txt)
                </button>
              </div>

              {searchMode === "text" ? (
                <form
                  onSubmit={(e) => { e.preventDefault(); runTextSearch(); }}
                  className="flex flex-col sm:flex-row gap-3"
                >
                  <div className="relative flex-1">
                    <Search className="w-5 h-5 text-slate-400 absolute left-3.5 top-3.5" />
                    <input
                      type="text"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder='Type a single word (e.g. "bail", "phishing") or a full legal question...'
                      className="w-full pl-11 pr-4 py-3 rounded-xl bg-[#090d16] border border-slate-700/80 text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={loading}
                    className="px-6 py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 font-medium text-white transition cursor-pointer"
                  >
                    {loading ? "Analyzing..." : "Search"}
                  </button>
                </form>
              ) : (
                <form onSubmit={runDocSearch} className="flex flex-col sm:flex-row gap-3 items-center">
                  <label className="flex-1 w-full flex items-center justify-between px-4 py-3 rounded-xl bg-[#090d16] border border-dashed border-slate-700 hover:border-indigo-500 cursor-pointer text-sm text-slate-300">
                    <span className="truncate">
                      {queryFile ? queryFile.name : "Upload a Query FIR, Charge Sheet, or Judgment (.pdf / .txt)"}
                    </span>
                    <Upload className="w-4 h-4 text-indigo-400 shrink-0 ml-2" />
                    <input
                      type="file"
                      accept=".pdf,.txt"
                      className="hidden"
                      onChange={(e) => setQueryFile(e.target.files[0] || null)}
                    />
                  </label>
                  <button
                    type="submit"
                    disabled={loading}
                    className="w-full sm:w-auto px-6 py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 font-medium text-white transition cursor-pointer"
                  >
                    {loading ? "Analyzing..." : "Find Similar Docs"}
                  </button>
                </form>
              )}

              <div className="mt-4 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
                <div className="flex flex-wrap items-center gap-3">
                  <label className="flex items-center gap-2">
                    <span>Category:</span>
                    <select
                      value={category}
                      onChange={(e) => setCategory(e.target.value)}
                      className="bg-[#090d16] border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200"
                    >
                      {categories.map((cat) => <option key={cat} value={cat}>{cat}</option>)}
                    </select>
                  </label>

                  <label className="flex items-center gap-2">
                    <span>Top-K:</span>
                    <select
                      value={topK}
                      onChange={(e) => setTopK(Number(e.target.value))}
                      className="bg-[#090d16] border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200"
                    >
                      {[3, 5, 10].map((k) => <option key={k} value={k}>Top {k}</option>)}
                    </select>
                  </label>

                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={useGemini}
                      onChange={(e) => setUseGemini(e.target.checked)}
                      className="accent-sky-500"
                    />
                    <span className="text-sky-300">Gemini AI Summary</span>
                  </label>
                </div>

                {latency !== null && (
                  <div className="flex items-center gap-1.5 text-emerald-400">
                    <Clock className="w-3.5 h-3.5" />
                    <span>{latency} ms</span>
                  </div>
                )}
              </div>

              {vectorPreview && (
                <div className="mt-4 px-3.5 py-2 rounded-xl bg-[#090d16] border border-slate-800 text-xs font-mono text-slate-400">
                  <span className="text-indigo-400 font-semibold">Query Vector ({stats.dim}d): </span>
                  <span className="text-amber-300">[{vectorPreview.join(", ")}, ...]</span>
                </div>
              )}
            </div>

            {searchMode === "text" && (
              <div className="mt-4 flex flex-wrap items-center gap-2">
                <span className="text-xs text-slate-500 flex items-center gap-1">
                  <Sparkles className="w-3.5 h-3.5 text-indigo-400" /> Try:
                </span>
                {SAMPLE_QUERIES.map((sq) => (
                  <button
                    key={sq}
                    onClick={() => { setQuery(sq); runTextSearch(sq); }}
                    className="text-xs px-3 py-1.5 rounded-full bg-slate-900 border border-slate-800 hover:border-indigo-500/60 text-slate-300 transition cursor-pointer"
                  >
                    {sq}
                  </button>
                ))}
              </div>
            )}

            {/* Gemini AI Synthesis Card */}
            {geminiOutput && (
              <div className="mt-6 p-5 rounded-2xl bg-sky-950/25 border border-sky-500/30 space-y-2">
                <div className="flex items-center gap-2 text-xs font-semibold text-sky-300">
                  <Sparkles className="w-4 h-4" /> Gemini AI Legal Analysis
                </div>
                <p className="text-sm text-slate-200 leading-relaxed whitespace-pre-wrap">
                  {geminiOutput.output}
                </p>
              </div>
            )}

            {/* Retrieved Cases */}
            <div className="mt-6 space-y-4">
              {results.map((hit, idx) => (
                <article
                  key={hit.doc_id}
                  className="p-5 rounded-2xl bg-[#111827] border border-slate-800 hover:border-slate-700 transition"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <span className="text-xs font-mono text-indigo-400">#{idx + 1} · {hit.doc_id}</span>
                      <h2 className="text-base font-semibold text-white mt-0.5">{hit.title}</h2>
                      <p className="text-xs text-slate-400 mt-0.5">
                        {hit.court} · {hit.year} · <span className="text-slate-300">{hit.category}</span>
                      </p>
                    </div>
                    <span className="px-2.5 py-1 rounded-lg text-xs font-mono bg-emerald-500/10 border border-emerald-500/30 text-emerald-300">
                      Similarity: {(hit.score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <p className="mt-3 text-sm leading-relaxed text-slate-300 bg-[#090d16]/70 p-3.5 rounded-xl border border-slate-800/80">
                    {hit.passage}
                  </p>
                  <div className="mt-3 flex justify-end">
                    <button
                      onClick={() => openDocument(hit.doc_id)}
                      className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-400 hover:text-indigo-300 cursor-pointer"
                    >
                      <FileText className="w-3.5 h-3.5" /> View Full Judgment
                    </button>
                  </div>
                </article>
              ))}
            </div>
          </>
        )}

        {activeTab === "ingest" && (
          <form onSubmit={handleIngest} className="bg-[#111827] border border-slate-800 rounded-2xl p-6 space-y-4">
            <div>
              <h2 className="text-base font-semibold text-white">Add Legal Document to FAISS Vector DB</h2>
              <p className="text-xs text-slate-400 mt-1">
                Upload a PDF/TXT or paste text to generate embeddings and index it live.
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
              <input
                type="text"
                required
                value={docTitle}
                onChange={(e) => setDocTitle(e.target.value)}
                placeholder="Case Title *"
                className="px-3.5 py-2.5 rounded-xl bg-[#090d16] border border-slate-700 text-slate-100"
              />
              <input
                type="text"
                value={docCourt}
                onChange={(e) => setDocCourt(e.target.value)}
                placeholder="Court / Agency"
                className="px-3.5 py-2.5 rounded-xl bg-[#090d16] border border-slate-700 text-slate-100"
              />
              <input
                type="text"
                value={docCategory}
                onChange={(e) => setDocCategory(e.target.value)}
                placeholder="Category"
                className="px-3.5 py-2.5 rounded-xl bg-[#090d16] border border-slate-700 text-slate-100"
              />
              <input
                type="number"
                value={docYear}
                onChange={(e) => setDocYear(Number(e.target.value))}
                className="px-3.5 py-2.5 rounded-xl bg-[#090d16] border border-slate-700 text-slate-100"
              />
            </div>

            <label className="flex items-center justify-between px-4 py-3 rounded-xl bg-[#090d16] border border-dashed border-slate-700 hover:border-emerald-500 cursor-pointer text-sm text-slate-300">
              <span>{docFile ? docFile.name : "Upload .pdf or .txt file (optional)"}</span>
              <Upload className="w-4 h-4 text-emerald-400" />
              <input type="file" accept=".pdf,.txt" className="hidden" onChange={(e) => setDocFile(e.target.files[0] || null)} />
            </label>

            {!docFile && (
              <textarea
                rows={5}
                value={docText}
                onChange={(e) => setDocText(e.target.value)}
                placeholder="Or paste legal / FIR text here..."
                className="w-full px-3.5 py-2.5 rounded-xl bg-[#090d16] border border-slate-700 text-slate-100 text-sm"
              />
            )}

            <button
              type="submit"
              disabled={ingesting}
              className="px-6 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 font-medium text-sm text-white transition cursor-pointer"
            >
              {ingesting ? "Indexing..." : "Embed & Add to Vector DB"}
            </button>

            {ingestStatus && (
              <div className="p-4 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-300 flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4" />
                Indexed {ingestStatus.doc_id} ({ingestStatus.chunks_added} chunks added to FAISS)
              </div>
            )}
          </form>
        )}
      </main>

      {activeDoc && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4 z-50">
          <div className="bg-[#111827] border border-slate-700 rounded-2xl max-w-2xl w-full max-h-[80vh] flex flex-col">
            <div className="p-5 border-b border-slate-800 flex items-start justify-between gap-4">
              <div>
                <h3 className="text-lg font-semibold text-white">{activeDoc.title}</h3>
                <p className="text-xs text-slate-400 mt-1">
                  {activeDoc.court} · {activeDoc.year} · {activeDoc.category}
                </p>
              </div>
              <button onClick={() => setActiveDoc(null)} className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 cursor-pointer">
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-5 overflow-y-auto text-sm leading-relaxed text-slate-300 whitespace-pre-wrap">
              {activeDoc.text}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
