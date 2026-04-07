"""Build the RAG chain: retriever + LLM with a custom airport-assistant prompt."""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    RETRIEVER_TOP_K,
)

# ── Prompt template ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a friendly and helpful airport assistant for SkyPort International Airport.
Use ONLY the context provided below to answer the passenger's question.
If the answer is not in the context, say "I'm sorry, I don't have that information. \
Please check with the airport information desk or visit www.skyportairport.com."

Be concise, accurate, and helpful. When listing items, use bullet points.

Context:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])


def _format_docs(docs):
    """Join retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain(vector_store):
    """Create an LCEL RAG chain backed by OpenRouter + FAISS.

    Args:
        vector_store: A FAISS vector store instance.

    Returns:
        A dict with callable 'chain' and 'retriever' for source doc access.
    """
    llm = ChatOpenAI(
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        model_name=LLM_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_TOP_K},
    )

    chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return {"chain": chain, "retriever": retriever}
