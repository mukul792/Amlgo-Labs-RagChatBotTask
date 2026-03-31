from huggingface_hub import InferenceClient
import os
from src.config import HUGGINGFACE_REPO_ID

def retrieve_docs(db, query, k=3):
    return db.similarity_search(query, k=k)

def build_prompt(context, query, chat_history):
    return f"""
You are a helpful AI assistant.

Use ONLY the given context.
If answer not found, say "I don't know".

Chat History:
{chat_history}

Context:
{context}

Question:
{query}

Answer:
"""

def get_llm():
    return InferenceClient(
        model=HUGGINGFACE_REPO_ID,
        token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
    )

def run_rag(query, db, llm, memory):
    docs = retrieve_docs(db, query)

    context = "\n\n".join([d.page_content for d in docs])
    chat_history = memory.get_context()

    prompt = build_prompt(context, query, chat_history)

    response = llm.chat_completion(
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=512,
        temperature=0.5
    )

    answer = response.choices[0].message.content

    memory.add(query, answer)

    return answer, docs