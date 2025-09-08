import os
import io
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv

# ---------------- Setup ----------------
load_dotenv()

st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📚 StudyMate - Your Smart Study Assistant")

# Load embedding model once
@st.cache_resource
def load_embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
model = load_embedder()

# ---------------- Helpers ----------------
def pdf_to_text(file_bytes: bytes) -> str:
    text = []
    with fitz.open(stream=io.BytesIO(file_bytes), filetype="pdf") as doc:
        for page in doc:
            text.append(page.get_text())
    return "\n".join(text)

def chunk_text(words, size=200, overlap=50):
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks

def build_index(chunks):
    embeddings = model.encode(chunks, convert_to_numpy=True)
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def retrieve_top_k(query, chunks, index, k=3):
    q = model.encode([query], convert_to_numpy=True)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    scores, idxs = index.search(q, k)
    results = [(chunks[i], float(s)) for i, s in zip(idxs[0], scores[0]) if i != -1]
    return results


def try_ibm_answer(context_blocks, question):
    """Optional: generate an AI answer using IBM Watsonx (ModelInference)."""
    api_key = os.getenv("IBM_API_KEY")
    project_id = os.getenv("IBM_PROJECT_ID")
    url = os.getenv("IBM_URL")
    if not (api_key and project_id and url):
        return None

    try:
        from ibm_watsonx_ai.foundation_models import ModelInference

        model_inference = ModelInference(
            model_id="meta-llama/llama-2-13b-chat",   # <-- supported model
            credentials={
                "apikey": api_key,
                "url": url
            },
            project_id=project_id
        )

        context_text = "\n\n".join(f"- {c}" for c in context_blocks)
        prompt = (
    "You are a helpful tutor for a 12th standard Computer Science student. "
    "Use ONLY the following context to answer the question. "
    "Do not add any extra knowledge. "
    "If the answer is not clearly in the context, reply: 'I don’t know based on the notes.'\n\n"
    f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer in 4-5 lines, simple language:"
        )

        params = {
            "decoding_method": "greedy",
            "max_new_tokens": 300,
            "temperature": 0.5
        }

        response = model_inference.generate_text(prompt=prompt, params=params)

        # ✅ Fix: handle response safely
        if isinstance(response, dict):
            if "results" in response and response["results"]:
                return response["results"][0].get("generated_text", "").strip()
            else:
                return str(response)
        elif isinstance(response, str):
            return response.strip()
        else:
            return str(response)

    except Exception as e:
        return f"⚠️ Error during Watsonx API call: {e}"

# ---------------- UI ----------------
uploaded_files = st.file_uploader("Upload your study PDFs", type=["pdf"], accept_multiple_files=True)
question = st.text_input("Ask any question from your PDFs:")
run = st.button("Search")

if run:
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
        st.stop()
    if not question.strip():
        st.warning("Please type a question.")
        st.stop()

    # Extract and chunk text
    full_text = ""
    for f in uploaded_files:
        full_text += "\n" + pdf_to_text(f.read())
    words = full_text.split()
    chunks = chunk_text(words)

    if not chunks:
        st.error("No text could be extracted.")
        st.stop()

    # Build index and search
    index = build_index(chunks)
    top = retrieve_top_k(question, chunks, index, k=3)

    st.subheader("🔍 Top matching answers from your PDFs")
    for i, (para, score) in enumerate(top, 1):
        with st.expander(f"Snippet {i} (similarity: {score:.3f})", expanded=(i==1)):
            st.write(para)

    # Optional AI answer
    ai_answer = try_ibm_answer([p for p, _ in top], question)
    if ai_answer:
        st.subheader("🤖 AI Answer (Watsonx)")
        st.write(ai_answer)
    else:
        st.info("AI answer not available. Showing only snippets.")
