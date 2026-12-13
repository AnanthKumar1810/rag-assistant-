from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from langchain_chroma import Chroma
import streamlit as st
from rag.loader import load_and_chunk
from rag.vectorstore import get_embeddings
from rag.chain import build_chain
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="RAG Research Assistant", page_icon="🔍")
st.title("🔍 RAG Research Assistant")
st.caption("Upload a research paper and ask questions about it")

# ── Step 1: Upload PDF ──────────────────────────────
uploaded_file = st.file_uploader("Upload a research paper (PDF)", type="pdf")

def clear_paper():
    previous = st.session_state.pop("paper_index", None)
    if previous:
        previous[1].delete_collection()


if uploaded_file is None:
    clear_paper()
else:
    content = uploaded_file.getvalue()
    digest = sha256(content).hexdigest()
    cached = st.session_state.get("paper_index")
    if not cached or cached[0] != digest:
        clear_paper()
        with st.spinner("Reading and indexing PDF..."):
            with TemporaryDirectory() as directory:
                path = Path(directory) / "document.pdf"
                path.write_bytes(content)
                chunks = load_and_chunk(str(path))
            if not chunks:
                st.warning("No text found. Please upload a searchable PDF.")
                st.stop()
            for chunk in chunks:
                chunk.metadata["source"] = "document.pdf"
            index = Chroma.from_documents(
                documents=chunks, embedding=get_embeddings(),
                collection_name="paper_" + uuid4().hex,
            )
            st.session_state["paper_index"] = (digest, index, len(chunks))
    _, vectorstore, size = st.session_state["paper_index"]
    st.success(f"Indexed {size} chunks from {uploaded_file.name}")

    # ── Step 2: Ask Questions ───────────────────────
    st.markdown("---")
    question = st.text_input("Ask a question about the paper:")

    if question:
        with st.spinner("Searching..."):
            chain = build_chain(vectorstore)
            result = chain.invoke({"query": question})

        # Show answer
        st.markdown("### 📝 Answer")
        st.write(result["result"])

        # Show source chunks
        st.markdown("### 📄 Source Chunks Used")
        for i, doc in enumerate(result["source_documents"]):
            with st.expander(f"Chunk {i+1} — Page {doc.metadata.get('page', '?')}"):
                st.write(doc.page_content)