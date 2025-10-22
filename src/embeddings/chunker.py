from typing import List
import re
import pickle
from pathlib import Path

def split_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    text = re.sub(r'\s+', ' ', text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def chunk_all_texts(input_dir="data/texts", output_dir="data/chunks", chunk_size=500, overlap=100):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    input_dir = Path(input_dir)

    for file in input_dir.glob("*.txt"):
        print(f"🔹 Chunking file: {file.name}")
        text = file.read_text(encoding="utf-8")
        chunks = split_text(text, chunk_size, overlap)
        all_chunks.extend(chunks)
        print(f"✅ {len(chunks)} chunks created for {file.name}")

    # Save all chunks together in a single file
    pkl_path = output_dir / "chunks.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(all_chunks, f)

    print(f"💾 Saved all chunks to {pkl_path}")
    print(f"📦 Total chunks: {len(all_chunks)}")


if __name__ == "__main__":
    chunk_all_texts()
