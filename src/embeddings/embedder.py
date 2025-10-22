from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np
import json


class TextEmbedder:
    """
    A wrapper for generating sentence embeddings using Hugging Face models.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"🧠 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate a dense vector embedding for a given text.
        """
        return self.model.encode(text, show_progress_bar=False)

    def embed_chunks(self, chunks_dir="data/chunks", output_dir="data/embeddings"):
        """
        Read all text chunks and generate embeddings for each.
        Saves embeddings as .npy files and metadata as .json.
        """
        chunks_dir = Path(chunks_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for chunk_file in chunks_dir.glob("*.txt"):
            text = chunk_file.read_text(encoding="utf-8")
            embedding = self.embed_text(text)

            npy_path = output_dir / f"{chunk_file.stem}.npy"
            meta_path = output_dir / f"{chunk_file.stem}.json"

            np.save(npy_path, embedding)
            json.dump({"file": chunk_file.name}, open(meta_path, "w"))

            print(f"✅ Embedded and saved: {chunk_file.name}")


if __name__ == "__main__":
    embedder = TextEmbedder()
    embedder.embed_chunks()
