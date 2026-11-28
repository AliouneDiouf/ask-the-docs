import asyncio
import streamlit as st
from config import DEFAULT_URL, normalize_url, namespace_for
from ingestion import main as ingest
from backend.core import run_llm

st.set_page_config(page_title="DocMind AI", page_icon="📚")
st.title("DocMind AI")
st.caption("Turn online documentation into a conversational knowledge base.")
with st.sidebar:
    raw_url = st.text_input("Documentation index (llms.txt)", DEFAULT_URL)
    max_pages = st.number_input("Maximum pages per ingestion", 1, 500, 100)
    try:
        source = normalize_url(raw_url)
        namespace = namespace_for(source)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.caption(namespace)
    if st.button("Index documentation"):
        try:
            with st.spinner("Extracting and indexing documentation…"):
                result = asyncio.run(ingest(source, int(max_pages)))
            st.success(f"Indexed {result['documents']} documents / {result['chunks']} chunks. Search may take a moment to reflect new records.")
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")
    chats = st.session_state.setdefault("chats", {})
    if st.button("Clear chat"):
        chats.pop(namespace, None)
        st.rerun()
messages = chats.setdefault(namespace, [])

def render(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for url in msg["sources"]:
                    st.markdown(f"- {url}")

for message in messages:
    render(message)
if prompt := st.chat_input("Ask your documentation…"):
    history = [{"role": m["role"], "content": m["content"]} for m in messages[-12:]]
    user = {"role": "user", "content": prompt}
    messages.append(user)
    render(user)
    try:
        with st.spinner("Retrieving sources…"):
            result = run_llm(prompt, source, history)
        answer = result["answer"]
        if isinstance(answer, list):
            answer = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in answer)
        sources = list(dict.fromkeys(d.metadata.get("source", "Unknown") for d in result["context"]))
        msg = {"role": "assistant", "content": answer or "No answer returned.", "sources": sources}
        messages.append(msg)
        render(msg)
    except Exception as exc:
        st.error(f"Response failed: {exc}")
