"""Streamlit UI for the local OCR evaluation playground.

Run with:  streamlit run app.py

Pick a bundled sample (or upload an image + paste the ground truth), choose the
engines, and hit *Run evaluation*. Outputs are shown side by side with a scored
leaderboard. Everything runs locally; the LLM judge is optional (see the README).
"""
from __future__ import annotations

import tempfile

import streamlit as st

from ocreval.config import Document
from ocreval.engines import engine_catalog, default_mock_engines, build_engine, available_engines
from ocreval.evaluator import evaluate
from ocreval.report import to_rows, winner
from ocreval.samples import list_sample_paths, load_document


st.set_page_config(layout="wide", page_title="Open-Source OCR Playground")
st.title("Open-Source OCR Playground")
st.caption(
    "Benchmark open-source OCR models locally - Datalab Chandra, DeepSeek-OCR, "
    "Qwen3-VL, dots.ocr and Granite Docling - with deterministic text metrics and "
    "an optional LLM-as-a-judge (G-Eval) score."
)

# ---- Sidebar: engine selection -------------------------------------------------
with st.sidebar:
    st.header("Engines")
    catalog = engine_catalog()
    installed = {row["id"] for row in catalog if row["available"]}
    if installed:
        st.success(f"Installed real engines: {', '.join(sorted(installed))}")
    else:
        st.info("No heavy OCR engine installed - using offline mock tiers. "
                "See the README to install real engines.")

    use_mocks = st.checkbox("Include offline mock engines", value=not installed)
    selected_real = [
        row["id"] for row in catalog
        if row["available"] and st.checkbox(f"{row['id']}", value=True, key=f"eng_{row['id']}")
    ]

    st.divider()
    st.header("Judge")
    force_mock_judge = st.checkbox("Force offline judge (skip LLM G-Eval)", value=True)
    st.caption("Uncheck to use DeepEval G-Eval (needs deepeval + OPENAI_API_KEY).")

# ---- Main: choose the document -------------------------------------------------
sample_paths = list_sample_paths()
tab_sample, tab_upload = st.tabs(["Bundled sample", "Upload"])

document: Document | None = None
with tab_sample:
    if sample_paths:
        labels = {p.split("/")[-1]: p for p in sample_paths}
        choice = st.selectbox("Sample document", list(labels))
        if choice:
            document = load_document(labels[choice])
            st.text_area("Ground truth", document.ground_truth or "", height=180, key="gt_sample")
    else:
        st.warning("No bundled samples found under data/samples/.")

with tab_upload:
    uploaded = st.file_uploader("Page image or PDF", type=["png", "jpg", "jpeg", "pdf"])
    gt_text = st.text_area("Ground-truth transcription", height=180, key="gt_upload")
    if uploaded is not None:
        suffix = "." + uploaded.name.split(".")[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            image_path = tmp.name
        st.image(uploaded) if suffix.lower() != ".pdf" else st.info("PDF uploaded.")
        if gt_text.strip():
            document = Document(
                name=uploaded.name,
                image_path=image_path,
                ground_truth=gt_text,
                source_text=gt_text,
            )

# ---- Run -----------------------------------------------------------------------
if st.button("Run evaluation", type="primary", disabled=document is None):
    engines = [build_engine(eid) for eid in selected_real]
    if use_mocks or not engines:
        engines = engines + default_mock_engines()

    with st.spinner(f"Running {len(engines)} engine(s)..."):
        results = evaluate(document, engines=engines, force_mock_judge=force_mock_judge or None)

    st.subheader("Leaderboard")
    rows = to_rows(results)
    try:
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.bar_chart(pd.DataFrame(rows).set_index("engine")["composite"])
    except Exception:
        st.table(rows)

    st.success(f"Winner: {winner(results)}")

    st.subheader("Outputs side by side")
    cols = st.columns(min(len(results), 3) or 1)
    for i, score in enumerate(results):
        with cols[i % len(cols)]:
            st.markdown(f"**{score.engine}**  -  score {score.composite:.3f}")
            st.caption(f"CER {score.cer:.3f} - latency {score.latency_s:.3f}s - {score.judge_backend}")
            st.text_area("output", score.text, height=220, key=f"out_{i}")
            if score.geval_reason:
                st.caption(score.geval_reason)
