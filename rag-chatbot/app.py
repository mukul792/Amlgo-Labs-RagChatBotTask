import streamlit as st
import os
from src.ingestion import run_ingestion, get_embedding_model, load_db
from src.rag import get_llm, run_rag
from src.memory import ChatMemory

st.set_page_config(page_title="RAG Chatbot")

st.title("RAG-Chatbot")

# init memory
if "memory" not in st.session_state:
    st.session_state.memory = ChatMemory()

if "messages" not in st.session_state:
    st.session_state.messages = []

#DB SETUP
DB_PATH = "vectorstore/db_faiss/index.faiss"

embeddings = get_embedding_model()

if not os.path.exists(DB_PATH):
    st.warning("Creating vector DB...")
    db = run_ingestion()
    st.success("Ready!")
else:
    db = load_db(embeddings)

#user input
query = st.chat_input("Ask something...")

if query:
    llm = get_llm()

    response, docs = run_rag(
        query,
        db,
        llm,
        st.session_state.memory
    )

    st.session_state.messages.append(("user", query))
    st.session_state.messages.append(("bot", response))


for role, msg in st.session_state.messages:
    if role == "user":
        st.chat_message("user").write(msg)
    else:
        st.chat_message("assistant").write(msg)


if "docs" in locals():
    st.write("Sources")
    for d in docs:
        st.write(d.page_content[:200])

# sidebar
st.sidebar.write("Model: LLaMA 3.1")
st.sidebar.write("Vector DB: FAISS")

if st.sidebar.button("Clear Chat"):
    st.session_state.memory.clear()
    st.session_state.messages = []
    st.rerun()