"""Per-meeting vector store for the RAG chat.

Each analysed meeting gets its own in-memory store, so two people using the deployed app
at the same time never see each other's transcripts, and nothing is left on disk.
Embeddings come from Mistral (`mistral-embed`), the same API key as the rest of the app,
so no local embedding model or PyTorch is needed.
"""
import os

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "mistral-embed"


def get_embeddings():
    return MistralAIEmbeddings(model=EMBEDDING_MODEL, api_key=os.getenv("MISTRAL_API_KEY"))


def build_vector_store(transcript: str) -> InMemoryVectorStore:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(splitter.split_text(transcript))
    ]
    return InMemoryVectorStore.from_documents(docs, embedding=get_embeddings())


def get_retriever(vector_store: InMemoryVectorStore, k: int = 4):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
