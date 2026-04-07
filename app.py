"""Streamlit Chat UI for the Airport Q&A Bot."""

import streamlit as st

from src.config import FAISS_INDEX_DIR
from src.data_loader import load_documents
from src.vector_store import create_vector_store, load_vector_store
from src.rag_chain import build_chain


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SkyPort Airport Q&A Bot",
    page_icon="✈️",
    layout="centered",
)

st.title("SkyPort Airport Q&A Bot")
st.caption("Ask me anything about SkyPort International Airport — flights, baggage, transport, services & more!")


# ── Initialize RAG pipeline (cached so it only runs once) ────────────────────
@st.cache_resource(show_spinner="🔧 Loading knowledge base & building AI pipeline…")
def init_pipeline():
    """Load (or create) the FAISS index and build the RAG chain."""
    # Reuse existing index if available, otherwise build from scratch
    if FAISS_INDEX_DIR.exists():
        vector_store = load_vector_store()
    else:
        chunks = load_documents()
        vector_store = create_vector_store(chunks)

    result = build_chain(vector_store)
    return result["chain"], result["retriever"]


chain, retriever = init_pipeline()

# ── Session state for chat history ───────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 Welcome to SkyPort International Airport! "
                "I'm your AI assistant. Ask me about check-in, baggage, "
                "transport, lounges, security, or anything else about the airport."
            ),
        }
    ]

# ── Render chat history ─────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Handle user input ───────────────────────────────────────────────────────
if user_input := st.chat_input("Type your question here…"):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            answer = chain.invoke(user_input)
            source_docs = retriever.invoke(user_input)

        st.markdown(answer)

        # Show source chunks in an expander for transparency
        with st.expander("📄 Sources used"):
            for i, doc in enumerate(source_docs, 1):
                st.markdown(f"**Chunk {i}:**")
                st.text(doc.page_content[:300] + ("…" if len(doc.page_content) > 300 else ""))
                st.divider()

    st.session_state.messages.append({"role": "assistant", "content": answer})
