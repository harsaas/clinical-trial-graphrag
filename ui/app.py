import asyncio
import json
import os
from pathlib import Path
import requests
import streamlit as st
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from trial_navigator_agent.agent import root_agent
from trial_navigator_agent.tools.hybrid_retriever import (
    answer_trial_question,
    search_hybrid_trial_graph,
)
from ui.graph_viz import render_conflict_subgraph

load_dotenv()

st.set_page_config(page_title="Clinical Trial GraphRAG Navigator", layout="wide")
st.title("Clinical Trial Eligibility & Drug-Interaction Navigator")
st.caption("Docling Table Extraction + Neo4j Multi-Hop GraphRAG + Google ADK")

ADK_API_URL = os.getenv("ADK_API_URL", "")  # Set when deployed to Cloud Run


async def run_local_adk(prompt_text: str) -> str:
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name="trial_nav", user_id="demo_user")
    runner = Runner(agent=root_agent, app_name="trial_nav", session_service=session_service)
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])

    final_text = ""
    async for event in runner.run_async(
        user_id="demo_user", session_id=session.id, new_message=content
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = event.content.parts[0].text
    return final_text


def query_agent(prompt_text: str) -> str:
    if ADK_API_URL:
        resp = requests.post(
            f"{ADK_API_URL}/run",
            json={
                "app_name": "trial_navigator_agent",
                "user_id": "demo_user",
                "session_id": "streamlit_session",
                "new_message": {"role": "user", "parts": [{"text": prompt_text}]},
            },
            timeout=90,
        )
        resp.raise_for_status()
        events = resp.json()
        for ev in reversed(events):
            parts = ev.get("content", {}).get("parts", [])
            if parts and "text" in parts[0]:
                return parts[0]["text"]
        return json.dumps(events)
    return asyncio.run(run_local_adk(prompt_text))


col1, col2, col3 = st.columns([1.1, 1.3, 1.1])

# --- PANEL 1: DOCLING DOCUMENT INSPECTOR ---
with col1:
    st.subheader("1. Docling Parsed Tables")
    md_files = sorted(Path("data/processed_markdown").glob("*.json"))
    if md_files:
        selected_file = st.selectbox("Select Parsed PDF", md_files, format_func=lambda p: p.name)
        payload = json.loads(selected_file.read_text(encoding="utf-8"))
        st.info(f"Document chunks: **{len(payload)}**")
        chunk_idx = st.number_input(
            "Chunk Index",
            min_value=0,
            max_value=max(len(payload) - 1, 0),
            value=0,
        )
        if payload:
            chunk = payload[int(chunk_idx)]
            st.caption(chunk["chunk_id"])
            st.markdown(chunk["text"])
            if chunk.get("images"):
                st.json(chunk["images"])
    else:
        st.warning("No JSON files in `data/processed_markdown/`. Run `docling_parser.py` first.")

# --- PANEL 2: HYBRID GRAPHRAG VS VECTOR-ONLY ---
with col2:
    st.subheader("2. Patient Eligibility & RAG Comparison")
    condition = st.text_input("Patient Primary Condition", value="Non-Small Cell Lung Cancer")
    meds_input = st.text_input("Active Medications (comma-separated)", value="Clarithromycin, Simvastatin")
    meds_list = [m.strip() for m in meds_input.split(",") if m.strip()]

    if st.button("Evaluate Clinical Trial Eligibility", type="primary"):
        with st.spinner("Traversing Neo4j knowledge graph..."):
            prompt = (
                f"Evaluate clinical trial eligibility for a patient with {condition} "
                f"currently taking: {', '.join(meds_list)}. "
                f"Check direct and multi-hop drug-enzyme conflicts and provide exact citations."
            )
            verdict = answer_trial_question(prompt, top_k=4)
            st.markdown(verdict)

            with st.expander("Raw Hybrid GraphRAG Context"):
                st.json(json.loads(search_hybrid_trial_graph(condition, meds_list)))

# --- PANEL 3: INTERACTIVE NEO4J CONFLICT SUBGRAPH ---
with col3:
    st.subheader("3. Multi-Hop Conflict Subgraph")
    st.caption("Red edges highlight Drug → Enzyme ← Trial exclusion paths")
    graph_rendered = render_conflict_subgraph(meds_list)
    if graph_rendered is None:
        st.info("No multi-hop enzyme conflict paths found in Neo4j for the entered medications.")
