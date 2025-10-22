import faiss
import numpy as np
from pathlib import Path
import json


class VectorStore:
    """
    A FAISS-based vector store for similarity search.
    """

    def __init__(self, embedding_dir="data/embeddings", index_path="data/faiss_index.index"):
        self.embedding_dir = Path(embedding_dir)
        self.index_path = Path(index_path)
        self.index = None
        self.file_map = []  # list of chunk filenames

    def build_index(self, embedding_dim=384):
        """
        Build a FAISS index from existing embeddings.
        """
        print("📦 Building FAISS index...")
        vectors = []
        for npy_file in self.embedding_dir.glob("*.npy"):
            vectors.append(np.load(npy_file))
            self.file_map.append(npy_file.stem)

        if not vectors:
            print("⚠️ No embeddings found.")
            return

        vectors = np.array(vectors).astype("float32")

        # Create FAISS index
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.index.add(vectors)
        faiss.write_index(self.index, str(self.index_path))

        json.dump(self.file_map, open(self.embedding_dir / "file_map.json", "w"))

        print(f"✅ Index built and saved at: {self.index_path}")

    def load_index(self):
        """
        Load FAISS index and metadata.
        """
        print("📂 Loading FAISS index...")
        self.index = faiss.read_index(str(self.index_path))
        self.file_map = json.load(open(self.embedding_dir / "file_map.json"))
        print(f"✅ Loaded index with {len(self.file_map)} vectors.")

    def search(self, query_vector, top_k=3):
        """
        Perform similarity search and return top_k closest chunks.
        """
        query_vector = np.array([query_vector]).astype("float32")
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.file_map):
                results.append({
                    "chunk_file": self.file_map[idx],
                    "distance": float(distances[0][i])
                })
        return results


if __name__ == "__main__":
    store = VectorStore()
    store.build_index()
