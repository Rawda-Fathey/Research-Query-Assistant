import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from src.query_engine.rag_pipeline import RAGPipeline

# Initialize pipeline once
@st.cache_resource
def load_pipeline():
    return RAGPipeline()

rag = load_pipeline()

# App Title
st.title("🧠 Research Query Assistant (Hybrid RAG)")
st.caption("Ask any research question — local + online AI retrieval")

# Query Input
query = st.text_input("Enter your research query:")

if query:
    with st.spinner("Retrieving and generating answer..."):
        answer = rag.run(query)

    # Display output neatly
    st.markdown("### 💬 Final Answer")
    st.markdown(answer)
