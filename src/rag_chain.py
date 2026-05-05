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


from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import ContextualCompressionRetriever

from src.vector_store import get_ensemble_retriever

# ── Global Caching ───────────────────────────────────────────────────────────
set_llm_cache(SQLiteCache(database_path=".langchain.db"))


def build_chain(vector_store):
    """Create an LCEL RAG chain backed by OpenRouter + FAISS + BM25 + Re-ranking.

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

    # 1. Ensemble Retriever (Hybrid Search)
    # Fetch top 10 chunks initially from both sparse and dense
    base_retriever = get_ensemble_retriever(vector_store, top_k=10)

    # 2. Re-ranker
    cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=RETRIEVER_TOP_K)
    
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=base_retriever
    )

    chain = (
        {
            "context": compression_retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return {"chain": chain, "retriever": compression_retriever}
