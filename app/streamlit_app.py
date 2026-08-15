"""
Streamlit chat dashboard — the "Interface" layer from the tech stack.
Shows each answer with its inline [S#] citations and the exact source
passages they point to, per the explainability requirement.

Run with:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.rag.pipeline import RAGPipeline

st.set_page_config(page_title="RAG Compliance Assistant", page_icon="📋", layout="wide")


@st.cache_resource(show_spinner="Loading knowledge base and models...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


def render_sidebar():
    st.sidebar.title("RAG Compliance Assistant")
    st.sidebar.caption("Grounded answers from RBI circulars, internal policies, and audit records.")
    role = st.sidebar.selectbox(
        "Role", ["compliance_officer", "compliance_manager", "auditor"], index=0
    )
    user_id = st.sidebar.text_input("User ID", value="demo_user")
    category = st.sidebar.selectbox(
        "Filter by category",
        [None, "circular", "policy", "audit", "data_protection"],
        format_func=lambda x: "All categories" if x is None else x.replace("_", " ").title(),
    )
    top_k = st.sidebar.slider("Passages to retrieve", min_value=3, max_value=10, value=5)
    return role, user_id, category, top_k


def render_answer(result):
    if result.low_confidence:
        st.warning(
            "⚠️ Low confidence — this answer may not be fully supported by the "
            "retrieved sources. Verify manually before relying on it."
        )

    st.markdown(result.answer)

    col1, col2 = st.columns(2)
    col1.metric("Groundedness", f"{result.groundedness:.0%}")
    col2.metric("Latency", f"{result.latency_ms:.0f} ms")

    if result.sources:
        st.markdown("**Sources**")
        for src in result.sources:
            with st.expander(f"[{src.tag}] {src.title} — {src.category.replace('_', ' ').title()}"):
                st.text(src.excerpt)
                st.caption(src.source_path)
    else:
        st.info("No verifiable sources were cited for this answer.")


def main():
    role, user_id, category, top_k = render_sidebar()
    pipeline = load_pipeline()

    st.title("📋 Banking Compliance — Grounded Q&A")
    st.caption(
        "Ask a regulatory or policy question. Every answer is grounded in retrieved "
        "source passages with inline citations — no hallucinated compliance advice."
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    for entry in st.session_state.history:
        with st.chat_message("user"):
            st.write(entry["query"])
        with st.chat_message("assistant"):
            render_answer(entry["result"])

    query = st.chat_input("e.g. What are the latest KYC re-verification timelines under RBI's master direction?")
    if query:
        with st.chat_message("user"):
            st.write(query)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving sources and generating a grounded answer..."):
                result = pipeline.answer(
                    query, user_id=user_id, role=role, top_k=top_k, category=category
                )
            render_answer(result)
        st.session_state.history.append({"query": query, "result": result})


if __name__ == "__main__":
    main()
