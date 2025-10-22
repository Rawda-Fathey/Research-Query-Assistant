# 🧠 Research Query Assistant (Hybrid RAG System)

## 📘 Overview
The **Research Query Assistant** is an intelligent **Retrieval-Augmented Generation (RAG)** system designed to answer academic or research-based questions by retrieving relevant research papers and generating insightful responses using **Groq's Llama 3.3 model**.

The system integrates multiple academic APIs (CrossRef, Semantic Scholar, Core API, etc.) and supports both **local document retrieval (via FAISS)** and **live research queries**.

---

## 🚀 Features
- 🔍 **RAG Pipeline** combining vector search and LLM reasoning.
- 📄 **Automatic PDF text extraction** from research papers.
- 💾 **Chunk-based document storage** for efficient retrieval.
- 🧠 **SentenceTransformer embeddings** for semantic similarity.
- ⚡ **FAISS-based vector search** for fast retrieval.
- 🌐 **Groq Llama 3.3 Integration** for intelligent answering.
- 🧩 **Streamlit Interface** for user-friendly interaction.

---

## 🏗️ Project Structure
```
📦 Research-Query-Assistant
├── data/
│   ├── chunks/              # Contains text chunks (.pkl or .txt)
│   ├── embeddings/          # Stores .npy embeddings and metadata
│   └── online_cache/   
│   └── raw_papers/       
│   └── texts/  
│
├── src/
│   ├── pdf_processing/
│   │   ├── downloader.py    # Handles paper downloads (CrossRef, etc.)
│   │   ├── extractor.py     # Extracts text from PDFs
│   ├── data collection/
│   │   ├── core_api.py    # Handles paper downloads (CrossRef, etc.)
│   │   ├── crossref_api.py     # Extracts text from PDFs
│   ├── embeddings/
│   │   ├── embedder.py      # SentenceTransformer embeddings
│   │   ├── chunker.py 
│   │   └── vector_store.py  # FAISS vector database management
│   ├── query_engine/
│   │   ├── rag_pipeline.py  # Full retrieval + generation pipeline
│   │   └── retriever.py
│  
├──app/
│  ├──  interface.py         # Streamlit web interface
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/Rawda-Fathey/Research-Query-Assistant.git
cd Research-Query-Assistant
```

### 2️⃣ Create and activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Set up environment variables
Create a `.env` file in the project root and add your **Groq API key**:
```
GROQ_API_KEY=your_api_key_here
```

---

## 🧠 Running the RAG Pipeline (CLI)
```bash
python src/query_engine/rag_pipeline.py
```

This will:
1. Load all stored document chunks.
2. Compute or load embeddings.
3. Retrieve the most relevant papers.
4. Generate a summarized answer using Llama 3.3.

---

## 💻 Running the Streamlit Interface
```bash
streamlit run src/interface.py
```

Then open [http://localhost:8501](http://localhost:8501) to interact with the assistant.

---

## 📚 Example Usage
**Query:**  
> "What are the latest challenges in Artificial Intelligence?"

**Response:**  
A synthesized, LLM-generated summary of recent AI challenges based on retrieved research papers.

---

## 🧩 Embedding Generation
If you added new PDFs or chunks:
```bash
python src/embeddings/embedder.py
```

This generates embeddings and stores them in `data/embeddings` for retrieval.

---

## 🧱 Technologies Used
- **Python 3.10+**
- **SentenceTransformers**
- **FAISS**
- **Groq (Llama 3.3)**
- **Streamlit**
- **Requests, NumPy, JSON**
- **CrossRef / Semantic Scholar APIs**

---