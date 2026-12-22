#Actionableitems , decision , questions 

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os 


def get_llm():
    return ChatMistralAI(model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"), mistral_api_key=os.getenv("MISTRAL_API_KEY"), temperature=0.2)



def build_chain(system_prompt : str):
    llm = get_llm()
    return (
        RunnablePassthrough() | RunnableLambda(lambda x : {"text" : x}) |ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human","{text}"),
    ]) | llm |StrOutputParser()
    )

def extract_action_items(transcript:str)->str:
    chain = build_chain(
        "You are an expert video analyst. The transcript may come from any kind of video: "
        "a meeting, lecture, tutorial, podcast, interview or talk. Extract every action item, "
        "task or recommended next step it mentions. For each provide:\n"
        "- Task description\n"
        "- Owner (who is responsible; write 'Not specified' if no one is named)\n"
        "- Deadline (if mentioned, else write 'Not specified')\n\n"
        "Format as a numbered list. If none found say 'No action items found.'"
    )

    return chain.invoke(transcript)


def extract_key_decisions(transcript: str) -> str:
    chain = build_chain(
        "You are an expert video analyst. From the video transcript, extract the key points: "
        "the main ideas, conclusions, findings or decisions a viewer should remember. "
        "Format as a numbered list of short, self-contained points. "
        "If none found say 'No key points found.'"
    )
    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    chain = build_chain(
        "From the video transcript, extract all unresolved questions, open problems "
        "or topics left for follow-up. Format as a numbered list. "
        "If none found say 'No open questions found.'"
    )
    return chain.invoke(transcript)