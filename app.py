"""Streamlit Chat UI for the Airport Q&A Bot."""

import streamlit as st
import requests

from src.config import API_URL

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SkyPort Airport Q&A Bot",
    page_icon="✈️",
    layout="centered",
)

st.title("SkyPort Airport Q&A Bot")
st.caption("Ask me anything about SkyPort International Airport — flights, baggage, transport, services & more!")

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

    # Get AI response via FastAPI backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                response = requests.post(API_URL, json={"question": user_input})
                response.raise_for_status()
                data = response.json()
                
                answer = data.get("answer", "Error: No answer provided.")
                source_docs = data.get("sources", [])
                
                st.markdown(answer)

                # Show source chunks in an expander for transparency
                with st.expander("📄 Sources used"):
                    for i, doc in enumerate(source_docs, 1):
                        st.markdown(f"**Chunk {i}:**")
                        content = doc.get("page_content", "")
                        st.text(content[:300] + ("…" if len(content) > 300 else ""))
                        st.divider()

                st.session_state.messages.append({"role": "assistant", "content": answer})

            except requests.exceptions.ConnectionError:
                st.error("⚠️ Cannot connect to the backend API. Please ensure the FastAPI server is running.")
            except Exception as e:
                st.error(f"⚠️ An error occurred: {e}")
