import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
import sys
import tiktoken
import os
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq

# -------------------------------------------------------------
# Import local modules
# -------------------------------------------------------------
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.pdf_processing.extractor import extract_text_from_pdf
from src.pdf_processing.downloader import (
    download_with_fallback,
    try_crossref,
    try_semantic_scholar,
    try_openalex,
    try_core_download,
)

# -------------------------------------------------------------
# 🔧 Utility Functions
# -------------------------------------------------------------
def load_chunks(chunks_dir="data/chunks"):
    chunks_dir = Path(chunks_dir)
    chunks, chunk_names = [], []
    for txt_file in chunks_dir.glob("*.txt"):
        text = txt_file.read_text(encoding="utf-8")
        chunks.append(text)
        chunk_names.append(txt_file.stem)
    print(f"✅ Loaded {len(chunks)} chunks from {chunks_dir}")
    return chunks, chunk_names


def load_embeddings(embeddings_dir="data/embeddings"):
    embeddings_dir = Path(embeddings_dir)
    embeddings, embed_names = [], []
    for npy_file in embeddings_dir.glob("*.npy"):
        emb = np.load(npy_file)
        embeddings.append(emb)
        embed_names.append(npy_file.stem)
    embeddings = np.vstack(embeddings)
    print(f"✅ Loaded {len(embeddings)} embeddings from {embeddings_dir}")
    return embeddings, embed_names


def retrieve_relevant_chunks(query, model, chunks, embeddings, chunk_names, embed_names, top_k=5):
    print("\n🔹 Encoding query and retrieving top matches...")
    query_emb = model.encode([query])
    sims = cosine_similarity(query_emb, embeddings)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]
    top_chunks = [chunks[i] for i in top_indices]
    top_scores = [sims[i] for i in top_indices]
    avg_score = np.mean(top_scores)
    print(f"🔹 Retrieved {len(top_chunks)} chunks | avg cosine similarity = {avg_score:.3f}")
    return top_chunks, top_scores, avg_score


# -------------------------------------------------------------
# 🧠 RAG Pipeline (Hybrid with Fallback)
# -------------------------------------------------------------
class RAGPipeline:
    def __init__(self, groq_api_key=None, similarity_threshold=0.55):
        print("🚀 Initializing RAG pipeline...")

        # Load local data
        self.model = "llama-3.3-70b-versatile"
        self.chunks, self.chunk_names = load_chunks("data/chunks")
        self.embeddings, self.embed_names = load_embeddings("data/embeddings")

        # Embedding model
        print("🧠 Loading SentenceTransformer model...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ Model loaded: all-MiniLM-L6-v2")

        # Groq model
        if not groq_api_key:
            groq_api_key = os.getenv("GROQ_API_KEY")
        self.client = Groq(api_key=groq_api_key)
        self.model_name = "llama-3.3-70b-versatile"
        self.similarity_threshold = similarity_threshold
        print(f"🔑 Groq client ready (model={self.model_name})")

        # Cache dir
        self.cache_dir = Path("data/online_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    def online_search(self, query):
        """
        Try multiple online APIs (Semantic Scholar → OpenAlex → CORE → CrossRef).
        Returns text or metadata string.
        """
        print("\n🔹 Performing online search (fallback)...")

        # Cached file check
        cached_path = self.cache_dir / (query.replace("/", "_")[:100] + ".pdf")
        if cached_path.exists():
            print(f"✅ Using cached PDF: {cached_path.name}")
            return extract_text_from_pdf(cached_path)

        # --- Try Semantic Scholar ---
        paper = try_semantic_scholar(query)
        if isinstance(paper, bytes):
            try:
                paper = json.loads(paper.decode("utf-8"))
            except Exception:
                paper = {}
        if isinstance(paper, dict) and paper.get("title"):
            pdf_url = paper.get("pdfUrl")
            if pdf_url:
                print(f"✅ Found open PDF on Semantic Scholar: {pdf_url}")
            else:
                print("⚠️ Semantic Scholar metadata found but no PDF.")
            meta_json = json.dumps(paper, indent=2)
            (self.cache_dir / (query[:80] + "_meta.json")).write_text(meta_json)
            return f"Metadata from Semantic Scholar:\n{meta_json}"

        # --- Try OpenAlex ---
        result = try_openalex(query)
        if result and isinstance(result, bytes):
            text = extract_text_from_pdf(result)
            return text

        # --- Try CORE ---
        pdf = try_core_download(query)
        if pdf:
            path = self.cache_dir / (query[:80] + "_core.pdf")
            path.write_bytes(pdf)
            print(f"✅ Downloaded from CORE: {path.name}")
            return extract_text_from_pdf(path)

        # --- Try CrossRef for metadata ---
        meta = try_crossref(query)
        if meta:
            meta_path = self.cache_dir / (query[:80] + "_crossref.json")
            meta_path.write_text(json.dumps(meta, indent=2))
            print("⚠️ No PDF found, metadata retrieved from CrossRef.")
            return f"Metadata from CrossRef:\n{json.dumps(meta, indent=2)}"

        print("❌ No relevant results found online.")
        return ""

    # ---------------------------------------------------------
    def truncate_context(self, context_text, max_tokens=11000):
        """Ensure prompt fits within Groq model token limits."""
        tokens = context_text.split()
        if len(tokens) > max_tokens:
            context_text = " ".join(tokens[:max_tokens])
            print(f"⚠️ Context truncated to {max_tokens} tokens.")
        return context_text

    # ---------------------------------------------------------
    def generate_answer(self, query, chunks, chunk_names):
        context = "\n\n".join(chunks)

        # --- Dynamic token truncation before sending to Groq ---
        max_allowed_tokens = 11500  # Keep 500 tokens buffer for model response
        tokenizer = tiktoken.get_encoding("cl100k_base")
        tokens = tokenizer.encode(context)
        if len(tokens) > max_allowed_tokens:
            context = tokenizer.decode(tokens[:max_allowed_tokens])
            print(f"⚠️ Context truncated to {max_allowed_tokens} tokens before Groq API call.")

        print("🔹 Sending context to Groq for completion...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful academic research assistant."},
                {"role": "user", "content": (
                    f"Question: {query}\n\n"
                    f"Context:\n{context}\n\n"
                    "Write a formal, well-structured academic response in paragraphs under:\n\n"
                    "### Answer\n(Provide clear explanation with synthesis of findings)\n\n"
                    "### References\n(Include titles, authors, year, DOI or URLs if available)"
                )},
            ],
            temperature=0.2,
        )

        return response.choices[0].message.content

       
    # ---------------------------------------------------------
    def run(self, query):
        print(f"\n💬 Entered Query: “{query}”")

        # Step 1: Local retrieval
        top_chunks, scores, avg_similarity = retrieve_relevant_chunks(
            query, self.embedder, self.chunks, self.embeddings, self.chunk_names, self.embed_names
        )

        # Step 2: Fallback if weak similarity
        if avg_similarity < self.similarity_threshold:
            print(f"\n🔹 Low similarity ({avg_similarity:.3f}) — triggering online retrieval.")
            online_text = self.online_search(query)
            if online_text:
                top_chunks = [online_text]
                self.chunk_names = ["OnlineSource"]

        # Step 3: Generate response
        if top_chunks:
            answer = self.generate_answer(query, top_chunks, self.chunk_names[:len(top_chunks)])
        else:
            answer = "❌ No relevant content found locally or online."

        print("\n🧠 Final Answer:\n")
        print(answer)
        return answer


# -------------------------------------------------------------
# ▶️ Run the RAG pipeline
# -------------------------------------------------------------
if __name__ == "__main__":
    rag = RAGPipeline()
    query = input("\n💬 Enter your research query: ")
    rag.run(query)
