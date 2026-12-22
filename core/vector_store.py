"""Per-video vector store for the RAG chat.

Each analysed video gets its own in-memory store, so two people using the deployed app at the
same time never see each other's transcripts, and nothing is left on disk. Embeddings come from
a small open model (BAAI/bge-small-en-v1.5, ~130 MB) run on the server with FastEmbed (ONNX),
so there's no paid embeddings API and no PyTorch.
"""
import os
import threading

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
_model = None
_lock = threading.Lock()


class LocalEmbeddings(Embeddings):
    def _m(self):
        global _model
        with _lock:
            if _model is None:
                from fastembed import TextEmbedding
                _model = TextEmbedding(EMBEDDING_MODEL, threads=int(os.getenv("ONNX_THREADS", "1")))
        return _model

    def embed_documents(self, texts):
        return [v.tolist() for v in self._m().embed(list(texts), batch_size=16)]

    def embed_query(self, text):
        return next(iter(self._m().query_embed([text]))).tolist()


def get_embeddings():
    return LocalEmbeddings()


def build_vector_store(transcript: str) -> InMemoryVectorStore:
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(splitter.split_text(transcript))
    ]
    return InMemoryVectorStore.from_documents(docs, embedding=get_embeddings())


def get_retriever(vector_store: InMemoryVectorStore, k: int = 4):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
