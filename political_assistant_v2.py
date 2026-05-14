"""
Political Compass v2 — Multimodal RAG assistant.

Three tabs:
  1. Text RAG    — party program analysis (existing functionality)
  2. Image Analysis — CLIP classification + LLaVA VQA
  3. Video Search   — semantic search over campaign video content

Usage:
    streamlit run political_assistant_v2.py
"""

import tempfile
from pathlib import Path

import streamlit as st

from clip_classifier import CATEGORIES, PROMPT_TEMPLATES, classify_image
from llava_vqa import QUESTIONS, ask_image, check_ollama
from rag_pipeline_v2 import MultimodalRAGPipeline

st.set_page_config(
    page_title="Political Compass v2",
    page_icon="🗳️",
    layout="wide",
)


# ── Pipeline loading ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models and indexes...")
def load_pipeline() -> MultimodalRAGPipeline | None:
    try:
        return MultimodalRAGPipeline()
    except (FileNotFoundError, EnvironmentError) as e:
        st.session_state["pipeline_error"] = str(e)
        return None


def render_setup_banner(error_msg: str) -> None:
    st.error("The assistant is not ready")
    st.code(error_msg)
    st.markdown("""
**Setup instructions:**

1. Copy the config and add your OpenRouter key:
   ```bash
   cp .env.example .env
   # edit .env: OPENROUTER_API_KEY=sk-or-v1-...
   ```
2. Index party programs:
   ```bash
   python ingest.py
   ```
3. *(Optional)* Index campaign videos:
   ```bash
   python ingest_multimodal.py --videos data/videos/
   ```
4. Install Ollama for LLaVA (image analysis):
   ```bash
   brew install ollama && ollama pull llava && ollama serve
   ```
5. Restart the app.
""")


# ── Tab 1: Text RAG ───────────────────────────────────────────────────────────

def render_sources(docs: list) -> None:
    if not docs:
        return
    with st.expander(f"Sources ({len(docs)} chunks)"):
        for doc in docs:
            meta = doc.metadata
            party = meta.get("party_display", meta.get("party", ""))
            year = meta.get("year", "")
            chunk_id = meta.get("chunk_id", "")
            st.caption(f"**{party}** | {year} | {chunk_id}")
            st.text(doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""))
            st.divider()


def render_text_rag_tab(pipeline: MultimodalRAGPipeline) -> None:
    # Sidebar controls
    with st.sidebar:
        st.subheader("Party filter")
        available = pipeline.get_available_parties()
        if not available:
            st.caption("No parties in index")
            selected_parties = None
        else:
            all_selected = st.checkbox("All parties", value=True, key="all_parties_v2")
            if all_selected:
                selected_parties = None
                for p in available:
                    st.checkbox(p, value=True, disabled=True, key=f"pty_{p}")
            else:
                selected_parties = [
                    p for p in available if st.checkbox(p, value=True, key=f"pty_{p}")
                ]
                if not selected_parties:
                    st.warning("Select at least one party")
                    selected_parties = None

        st.subheader("Mode")
        compare_mode = st.toggle("Compare parties", value=False)
        if compare_mode and (selected_parties is None or len(selected_parties) < 2):
            st.warning("Uncheck 'All parties' and select 2+ for comparison")
            compare_mode = False
        st.divider()
        if st.button("Clear chat"):
            st.session_state["text_messages"] = []
            st.rerun()
        st.caption(f"Parties indexed: {len(available)}")

    if "text_messages" not in st.session_state:
        st.session_state["text_messages"] = []

    for msg in st.session_state["text_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])

    placeholder = (
        "Example: How do KPRF and LDPR approach nationalization?"
        if compare_mode
        else "Example: What is KPRF's position on privatization?"
    )
    if prompt := st.chat_input(placeholder, key="text_rag_input"):
        st.session_state["text_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing documents..."):
                try:
                    answer, docs = pipeline.ask(prompt, selected_parties, compare_mode)
                except Exception as e:
                    answer, docs = f"Error: {e}", []
            st.markdown(answer)
            render_sources(docs)
        st.session_state["text_messages"].append(
            {"role": "assistant", "content": answer, "sources": docs}
        )


# ── Tab 2: Image Analysis ─────────────────────────────────────────────────────

def render_image_analysis_tab() -> None:
    st.subheader("Upload a campaign image")
    uploaded = st.file_uploader(
        "JPG / PNG / WEBP",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_uploader",
    )

    if uploaded is None:
        st.info(
            "Upload a campaign image to classify it with CLIP and ask questions with LLaVA.\n\n"
            "**Suggested content:** rally photos, candidate portraits, debate screenshots, campaign posters."
        )
        return

    # Save to a temp file so both CLIP and LLaVA can read it
    suffix = Path(uploaded.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    col_img, col_results = st.columns([1, 1])

    with col_img:
        st.image(tmp_path, caption=uploaded.name, use_container_width=True)

    with col_results:
        # ── CLIP classification ──
        st.markdown("#### Zero-shot CLIP classification")
        template_key = st.selectbox(
            "Prompt template",
            options=list(PROMPT_TEMPLATES.keys()),
            format_func=lambda k: f"{k}: \"{PROMPT_TEMPLATES[k].format('...')}\"",
            key="clip_template",
        )
        if st.button("Classify with CLIP", key="clip_btn"):
            with st.spinner("Loading CLIP and classifying..."):
                try:
                    scores = classify_image(tmp_path, CATEGORIES, PROMPT_TEMPLATES[template_key])
                    predicted = max(scores, key=scores.get)
                    st.success(f"Predicted: **{predicted}**")
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(5, 2.5))
                    cats = list(scores.keys())
                    vals = [scores[c] * 100 for c in cats]
                    colors = ["#1f77b4" if c != predicted else "#d62728" for c in cats]
                    ax.barh(cats, vals, color=colors)
                    ax.set_xlabel("Confidence (%)")
                    ax.set_xlim(0, 100)
                    ax.tick_params(axis="y", labelsize=9)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                except Exception as e:
                    st.error(f"CLIP error: {e}")

        st.divider()

        # ── LLaVA VQA ──
        st.markdown("#### Visual Q&A with LLaVA")
        ollama_ok = check_ollama()
        if not ollama_ok:
            st.warning(
                "Ollama not running. Start with: `ollama serve`  \n"
                "Model required: `ollama pull llava`"
            )

        question_mode = st.radio(
            "Question type",
            ["Predefined", "Custom"],
            horizontal=True,
            key="vqa_mode",
        )

        if question_mode == "Predefined":
            q_key = st.selectbox(
                "Select question",
                options=list(QUESTIONS.keys()),
                format_func=lambda k: QUESTIONS[k][:60] + "...",
                key="vqa_qkey",
            )
            question_text = QUESTIONS[q_key]
        else:
            question_text = st.text_input(
                "Your question about the image",
                placeholder="What party symbols are visible?",
                key="vqa_custom",
            )

        if st.button("Ask LLaVA", key="llava_btn", disabled=not ollama_ok):
            if not question_text:
                st.warning("Enter a question first")
            else:
                with st.spinner("LLaVA is thinking..."):
                    try:
                        answer = ask_image(tmp_path, question_text)
                        st.markdown(f"**Q:** {question_text}")
                        st.markdown(f"**A:** {answer}")
                    except Exception as e:
                        st.error(f"LLaVA error: {e}")


# ── Tab 3: Video Search ───────────────────────────────────────────────────────

def render_video_search_tab(pipeline: MultimodalRAGPipeline) -> None:
    if not pipeline.has_video_index:
        st.info(
            "No video index found. Index your campaign videos first:\n"
            "```bash\n"
            "python ingest_multimodal.py --videos data/videos/\n"
            "```\n\n"
            "**Recommended video content (Russian parties):**\n"
            "- Предвыборные ролики КПРФ, ЛДПР, Единой России (YouTube)\n"
            "- Дебаты ЦИК 2021 (YouTube: «Дебаты ЦИК 2021»)\n"
            "- Пресс-конференции лидеров партий\n\n"
            "Place videos in `data/videos/` named as `party_year_topic.mp4`."
        )
        return

    st.subheader("Search campaign video content")
    query = st.text_input(
        "Search query",
        placeholder="Find moments where the candidate mentions healthcare",
        key="video_search_input",
    )
    top_k = st.slider("Max results", min_value=3, max_value=10, value=5, key="video_topk")

    if st.button("Search", key="video_search_btn") and query:
        with st.spinner("Searching video content..."):
            try:
                result = pipeline.ask_with_media(query, top_k)
            except Exception as e:
                st.error(f"Search error: {e}")
                return

        st.markdown("#### Answer")
        st.markdown(result["answer"])

        if result["sources"]:
            st.markdown("#### Relevant moments")
            for src in result["sources"]:
                with st.container(border=True):
                    col_meta, col_frame = st.columns([2, 1])
                    with col_meta:
                        badge = "🎙" if src["type"] == "transcript" else "🖼"
                        st.markdown(
                            f"{badge} **{src['video_name']}** &nbsp; `{src['timestamp_str']}`"
                        )
                        st.text(src["excerpt"][:300] + ("..." if len(src["excerpt"]) > 300 else ""))
                    with col_frame:
                        if src.get("frame_path") and Path(src["frame_path"]).exists():
                            st.image(src["frame_path"], width=200)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.title("Political Compass v2")
    st.caption("Multimodal RAG assistant for Russian political content")

    pipeline = load_pipeline()

    if pipeline is None:
        error = st.session_state.get("pipeline_error", "Unknown error")
        render_setup_banner(error)
        return

    tab_text, tab_image, tab_video = st.tabs([
        "Text RAG — Party Programs",
        "Image Analysis",
        "Video Search",
    ])

    with tab_text:
        render_text_rag_tab(pipeline)

    with tab_image:
        render_image_analysis_tab()

    with tab_video:
        render_video_search_tab(pipeline)


if __name__ == "__main__":
    main()
