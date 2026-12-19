"""Session-local chat client. Only the FastAPI service handles documents."""

import os
from base64 import b64encode
from html import escape
from pathlib import Path

import httpx
import streamlit as st

TITLE = "Apparel AI Knowledge Assistant"
API = os.getenv("CHAT_API_URL", "http://127.0.0.1:8000/api/chat")
HERE = Path(__file__).parent
SUGGESTIONS = [
    ("What is the fabric inspection procedure?", "fact_check"),
    ("How should I check seam quality?", "straighten"),
    ("What are the packing requirements for finished garments?", "inventory_2"),
]


def get_answer(question: str) -> dict:
    try:
        response = httpx.post(API, json={"question": question}, timeout=150)
        if response.status_code == 503:
            return {"error": response.json()["detail"]}
        response.raise_for_status()
        return response.json()
    except httpx.TimeoutException:
        return {"error": "The request timed out. Check the model server and try again."}
    except httpx.RequestError:
        return {"error": "Cannot reach the chat API. Check that FastAPI is running."}
    except (httpx.HTTPStatusError, ValueError, KeyError):
        return {"error": "The chat API could not complete this request. Please try again."}


def show_answer(result: dict) -> None:
    if "error" in result:
        st.error(result["error"], icon=":material/error:")
        return
    if result["sources"]:
        st.html(f'<div class="message">{escape(result["answer"])}</div>')
        st.caption("CITED PAGES")
        for source in result["sources"]:
            name = escape(source["source_filename"])
            st.html(f'<div class="source">{name} <b>Page {source["page_number"]}</b></div>')
    else:
        st.info(result["answer"], icon=":material/info:")
        if not result["retrieved_chunks"]:
            st.caption("No passages found. Index a PDF with extractable text before asking.")

    chunks = result["retrieved_chunks"]
    if chunks:
        with st.expander(f"Retrieval details ({len(chunks)})", icon=":material/search:"):
            st.caption("Cosine similarity measures how closely each passage matches the question.")
            for chunk in chunks:
                st.html(
                    f'<div class="match"><strong>{escape(chunk["source_filename"])}</strong>'
                    f' · Page {chunk["page_number"]} · Similarity {chunk["similarity"]:.3f}'
                    f'<div class="passage">{escape(chunk["text"])}</div></div>'
                )


def start_question(text: str) -> None:
    st.session_state.pending = text


st.set_page_config(page_title=TITLE, page_icon=":material/auto_stories:", layout="centered")
st.html(HERE / "style.css")
history = st.session_state.setdefault("history", [])
question = st.chat_input("Ask about a procedure, quality check or production guideline…")
question = (question or st.session_state.pop("pending", "")).strip()

with st.container(horizontal=True, vertical_alignment="center"):
    st.html(f'<div class="brand"><span class="weave"></span><h1>{TITLE}</h1></div>')
    if history or question:
        st.button("New chat", icon=":material/add:", on_click=history.clear)

if not history and not question:
    shirt = b64encode((HERE / "shirt.svg").read_bytes()).decode("ascii")
    st.html(f"""
        <section class="welcome">
            <div>
                <div class="eyebrow">FACTORY DOCUMENTS</div>
                <h2>What would you like to know?</h2>
                <p>Ask about quality checks, SOPs and production guidelines.
                Review the original PDF pages behind each answer.</p>
            </div>
            <img alt="" src="data:image/svg+xml;base64,{shirt}">
        </section>
    """)
    with st.container(key="ideas", gap="xsmall"):
        st.html('<div class="suggestions">Suggested questions</div>')
        for text, icon in SUGGESTIONS:
            st.button(
                text, icon=f":material/{icon}:", width="stretch",
                on_click=start_question, args=(text,),
            )

for previous, result in history:
    with st.chat_message("user", avatar=":material/person:"):
        st.html(f'<div class="message">{escape(previous)}</div>')
    with st.chat_message("assistant", avatar=":material/auto_stories:"):
        show_answer(result)

if question:
    with st.chat_message("user", avatar=":material/person:"):
        st.html(f'<div class="message">{escape(question)}</div>')
    with st.chat_message("assistant", avatar=":material/auto_stories:"):
        with st.spinner("Checking indexed documents…"):
            result = get_answer(question)
        history.append((question, result))
        show_answer(result)
