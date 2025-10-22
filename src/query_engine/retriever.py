from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from pathlib import Path


class Retriever:
    """
    Retriever searches the FAISS index for the most relevant text chunks
    given a user query.
    """

    def __init__(self, model_name="all-MiniLM-L6-v2", index_path="data/faiss_index.index", chunks_path="data/chunks/chunks.pkl"):
        print("🔍 Initializing retriever...")
        self.model = SentenceTransformer(model_name)

        # Load FAISS index
        self.index_path = Path(index_path)
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}")
        self.index = faiss.read_index(str(self.index_path))
        print(f"✅ Loaded FAISS index from {self.index_path}")

        # Load text chunks to map retrieved vectors back to text
        self.chunks_path = Path(chunks_path)
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found at {self.chunks_path}")
        with open(self.chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        print(f"✅ Loaded {len(self.chunks)} text chunks")

    def retrieve(self, query, top_k=3):
        """
        Given a query, returns the top_k most relevant text chunks.
        """
        print("🔎 Embedding query...")
        query_embedding = self.model.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")

        print(f"🔎 Searching top {top_k} results in FAISS...")
        distances, indices = self.index.search(query_embedding, top_k)

        results = [self.chunks[i] for i in indices[0]]
        return results


if __name__ == "__main__":
    retriever = Retriever()
    query = "applications of deep learning in medical imaging"
    results = retriever.retrieve(query)

    print("\n📚 Top retrieved contexts:")
    for i, text in enumerate(results):
        print(f"\n[{i+1}] {text[:300]}...")
