# Rag Assistant

## Review the project

**Review a RAG answer against the PDF.** The app uses Streamlit, Chroma, Hugging Face embeddings and Anthropic. The checked-in `requirements.txt` is empty, so follow the imports in the linked modules to inspect the dependency stack. A local run needs an Anthropic key in `ANTHROPIC_API_KEY`, plus the local embedding model. Use a public, non-sensitive PDF, ask a specific question and open the source chunks to check the answer.

[Streamlit app](app.py) · [PDF loader](rag/loader.py) · [Retrieval and answering](rag/chain.py)
