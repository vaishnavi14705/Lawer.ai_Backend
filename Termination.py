# app.py
import streamlit as st
import io
from pathlib import Path
from difflib import SequenceMatcher
import pypdf
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema.output_parser import StrOutputParser
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI

LLM_MODEL_NAME = "gemini-2.5-flash"
MAX_DOC_CHARS = 90000
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def extract_text_from_pdf_bytes(b: bytes):
    reader = pypdf.PdfReader(io.BytesIO(b))
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    return pages

@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL_NAME,
        api_key=GOOGLE_API_KEY,
        temperature=0
    )

def find_clause_pages(clause_text, pages, min_ratio=0.6):
    clause_norm = " ".join(clause_text.split()).strip()
    results = []
    for i, page in enumerate(pages):
        page_norm = " ".join((page or "").split()).strip()
        if not page_norm:
            continue
        if clause_norm in page_norm:
            results.append(i + 1)
            continue
        seq = SequenceMatcher(None, clause_norm, page_norm)
        if seq.quick_ratio() >= min_ratio:
            results.append(i + 1)
            continue
        for sent in page_norm.split("."):
            if SequenceMatcher(None, clause_norm, sent.strip()).ratio() >= 0.7:
                results.append(i + 1)
                break
    return sorted(set(results))

st.set_page_config(page_title="LawyerLens — Termination Extractor", layout="wide")
st.title("LawyerLens — Termination Clause Extractor")
st.caption("Upload a searchable PDF (no OCR). The LLM will extract termination clause(s) and show page locations.")

uploaded = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded:
    file_bytes = uploaded.read()
    pages = extract_text_from_pdf_bytes(file_bytes)
    full_text = "\n\n".join(pages)
    if len(full_text) > MAX_DOC_CHARS:
        st.warning("Large document — using first 90k characters only.")
        full_text = full_text[:MAX_DOC_CHARS]

    st.text_area("Preview (first 2 pages)", value="\n\n--- Page 1 ---\n" + "\n".join(pages[:2]), height=200)

    # Load LLM
    llm = load_llm()

    # ✅ New Prompt Format
    prompt = ChatPromptTemplate.from_template("""
    You are a legal AI assistant.
    Extract and return ONLY the termination clause(s) from the following agreement text.
    Include exact wording and notice period if present.
    If not found, say: NO_TERMINATION_CLAUSE_FOUND.

    AGREEMENT TEXT:
    {text}
    """)

    # ✅ Runnable pipeline
    chain = prompt | llm | StrOutputParser()

    if st.button("🔍 Extract Termination Clause"):
        with st.spinner("Analyzing..."):
            response = chain.invoke({"text": full_text})

        clause_text = response.strip()

        if clause_text.upper().startswith("NO_TERMINATION_CLAUSE_FOUND"):
            st.warning("No termination clause found.")
        else:
            st.subheader("📜 Extracted Termination Clause(s)")
            st.code(clause_text, language="text")

            # Find pages
            pages_found = find_clause_pages(clause_text, pages)
            if pages_found:
                st.success(f"Clause found on page(s): {pages_found}")
            else:
                st.info("Clause found but could not locate exact page.")

            # Structured output
            result = {
                "document_name": uploaded.name,
                "termination_clause": clause_text,
                "pages_detected": pages_found,
            }
            st.json(result)

            st.download_button(
                "📥 Download Clause",
                clause_text,
                file_name=f"{Path(uploaded.name).stem}_termination_clause.txt",
                mime="text/plain"
            )

st.markdown("---")
st.caption("Note: Works on searchable PDFs only (no OCR). Run OCR first if your file is scanned.")
