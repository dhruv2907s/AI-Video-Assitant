from core.llm import chat
from core.vector_store import build_vector_store, get_retriever

SYSTEM_PROMPT = """You are an expert video assistant. Answer the user's question
based ONLY on the video transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the video."

Always be concise and precise. If quoting someone, mention it clearly.

Context from the video transcript:
{context}"""


class RagChain:
    """Retriever over one video's transcript + a Groq model that answers from it."""

    def __init__(self, transcript: str, k: int = 4):
        self.retriever = get_retriever(build_vector_store(transcript), k=k)

    def invoke(self, question: str) -> str:
        docs = self.retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        return chat(SYSTEM_PROMPT.format(context=context), question, max_tokens=700, temperature=0.2)


def build_rag_chain(transcript: str) -> RagChain:
    return RagChain(transcript)


def ask_question(rag_chain: RagChain, question: str) -> str:
    return rag_chain.invoke(question)
