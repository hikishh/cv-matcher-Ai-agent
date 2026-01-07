import os
import pathlib
import streamlit as st
import pandas as pd

from scorer import CVMatcher, default_weights
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="CV Matcher (Local)", layout="wide")
st.title("📄🔍 CV Matcher — Local Folder (Python)")
st.caption("Local-only scanning. Embeddings + skills + optional LLM judging (OpenAI or Ollama).")

with st.sidebar:
    st.header("Settings")
    folder = st.text_input("Folder path to scan", value=str(pathlib.Path("samples").absolute()))
    max_files = st.number_input("Max files", min_value=1, max_value=2000, value=100, step=1)
    recursive = st.checkbox("Scan recursively", value=True)
    exts = st.text_input("Allowed extensions (comma)", value="pdf,docx,txt,rtf")

    st.markdown("---")
    st.subheader("Scoring")
    w_sem = st.slider("Weight: Semantic (embeddings)", 0.0, 1.0, default_weights['semantic'], 0.05)
    w_req = st.slider("Weight: Required coverage", 0.0, 1.0, default_weights['required'], 0.05)
    w_nice = st.slider("Weight: Nice-to-have coverage", 0.0, 1.0, default_weights['nice'], 0.05)

    st.markdown("---")
    st.subheader("Chunking & Skills")
    use_chunks = st.toggle("Chunk long CVs (max similarity)", value=True)
    chunk_chars = st.number_input("Chunk size (characters)", 500, 5000, 1500, step=100)
    chunk_overlap = st.number_input("Chunk overlap (characters)", 0, 2000, 200, step=50)
    fuzzy_skills = st.toggle("Fuzzy skill matching", value=True)

    st.markdown("---")
    st.subheader("LLM Judging (optional)")
    use_llm = st.toggle("Enable LLM judging", value=False, help="OpenAI (OPENAI_API_KEY) or local Ollama")
    provider = st.selectbox("Provider", ["Auto", "OpenAI", "Ollama"])
    llm_model = st.text_input("Model name", value="gpt-4o-mini")
    w_llm = st.slider("Weight: LLM semantic", 0.0, 1.0, 0.2, 0.05)

st.markdown("### Job Description")
jd = st.text_area("Paste the JD here...", height=180)

req = st.text_input("Required skills (comma-separated)", "java, spring boot, aws, postgresql, microservices, docker, kubernetes")
nice = st.text_input("Nice-to-have skills (comma-separated)", "kafka, graphql, redis")

colA, colB = st.columns(2)
with colA:
    run = st.button("📥 Scan & Score folder", type="primary")
with colB:
    clear = st.button("🧹 Clear results")

if clear:
    st.experimental_rerun()

if run:
    if not folder or not jd.strip():
        st.error("Please provide both a folder path and a job description.")
    else:
        allowed_exts = {e.strip().lower() for e in exts.split(",") if e.strip()}
        skills_required = [s.strip().lower() for s in req.split(",") if s.strip()]
        nice_to_have = [s.strip().lower() for s in nice.split(",") if s.strip()]

        matcher = CVMatcher(
            embedding_model_path=os.getenv("EMBEDDING_MODEL_PATH"),
            use_llm=use_llm,
            llm_provider=provider.lower(),
            llm_model=llm_model,
            weights=dict(semantic=w_sem, required=w_req, nice=w_nice, llm=w_llm),
            allowed_exts=allowed_exts,
            use_chunks=use_chunks,
            chunk_chars=int(chunk_chars),
            chunk_overlap=int(chunk_overlap),
            fuzzy_skills=fuzzy_skills,
        )

        with st.status("Scanning and scoring...", expanded=False) as status:
            df, details = matcher.score_folder(
                folder_path=folder,
                jd_text=jd,
                required=skills_required,
                nice=nice_to_have,
                recursive=recursive,
                max_files=int(max_files)
            )
            status.update(label="Done", state="complete", expanded=False)

        if df.empty:
            st.warning("No matching files found or extracted text was empty.")
        else:
            st.subheader("Results")
            st.dataframe(df, use_container_width=True)
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download CSV", csv, file_name="cv_match_results.csv", mime="text/csv")

            st.subheader("Details / Explanations")
            for d in details:
                with st.expander(f"{d['candidate']} — overall {d['overall']:.3f}"):
                    st.write(f"**Source:** {d['source']}")
                    st.write(f"**Semantic (embed):** {d['semantic']:.3f}")
                    if 'llm_semantic' in d and d['llm_semantic'] is not None:
                        st.write(f"**Semantic (LLM):** {d['llm_semantic']:.3f}")
                    st.write(f"**Required coverage:** {d['required']*100:.1f}%")
                    st.write(f"**Nice coverage:** {d['nice']*100:.1f}%")
                    if d.get("missing_skills"):
                        st.write("**Missing skills:** " + ", ".join(d["missing_skills"]))
                    if d.get("evidence"):
                        st.write("**Evidence:**")
                        for e in d["evidence"]:
                            st.markdown(f"- {e}")
