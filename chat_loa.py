import os

# Must be set before torch/faiss are imported (Intel Mac OpenMP fix)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import tempfile
import numpy as np
import faiss
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import cohere

faiss.omp_set_num_threads(1)

# ---------------- Config ----------------
DEFAULT_PDF = "Rhea_resume.pdf"
EMBED_MODEL = "all-MiniLM-L6-v2"
COHERE_MODEL = "command-a-03-2025"

st.set_page_config(page_title="Resume Q&A", page_icon="💼", layout="centered")

# ---------------- Styling ----------------
st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 860px; }

.hero {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
    border-radius: 18px; padding: 2rem 2.2rem; color: white;
    box-shadow: 0 10px 30px rgba(99, 102, 241, 0.25); margin-bottom: 1.5rem;
}
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 700; }
.hero p  { margin: 0.4rem 0 0 0; opacity: 0.92; }

.status-card {
    border: 1px solid rgba(128,128,128,0.2); border-radius: 14px;
    padding: 0.9rem 1.1rem; margin-bottom: 1rem;
}
.source-chip {
    display: inline-block; background: rgba(99,102,241,0.12); color: #6366f1;
    padding: 0.25rem 0.65rem; border-radius: 8px; font-size: 0.8rem;
    margin: 0.2rem 0.3rem 0 0; font-weight: 600;
}
div[data-testid="stChatMessage"] {
    border-radius: 14px; padding: 0.8rem 1rem; margin-bottom: 0.6rem;
    border: 1px solid rgba(128,128,128,0.15);
}
.stButton > button {
    border-radius: 999px; width: 100%; white-space: normal; min-height: 2.8rem;
    transition: all 0.2s ease;
}
.stButton > button:hover { transform: translateY(-1px); }

@media (max-width: 640px) {
    .hero { padding: 1.4rem 1.2rem; }
    .hero h1 { font-size: 1.6rem; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
""", unsafe_allow_html=True)


# ---------------- Cached resources ----------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource(max_entries=5, show_spinner="Reading the resume and building the index...")
def build_index(_embedder, pdf_bytes, doc_name):
    # PyPDFLoader needs a file path, so write the upload to a temp file
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    try:
        pages = PyPDFLoader(tmp_path).load()
    finally:
        os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No readable text found in this PDF. Scanned images need OCR first.")

    texts = [c.page_content for c in chunks]
    sources = [f"{doc_name}, page {c.metadata.get('page', 0) + 1}" for c in chunks]

    vectors = _embedder.encode(texts, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return {"index": index, "texts": texts, "sources": sources, "best_distance": None}


# ---------------- Helpers ----------------
def retrieve(query, embedder, bundle, k, threshold):
    q = embedder.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = bundle["index"].search(q, k)
    bundle["best_distance"] = float(distances[0][0])
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx != -1 and dist <= threshold:
            results.append({"text": bundle["texts"][idx], "source": bundle["sources"][idx]})
    return results


def ask_cohere(question, contexts, api_key, history):
    co = cohere.ClientV2(api_key=api_key)
    context_block = "\n\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(contexts))
    prompt = (
        "You are an assistant that answers questions about a resume or HR document. "
        "Use only the context below. If the answer is not in the context, say so.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}"
    )
    # Include the last few turns so follow-up questions make sense
    messages = [{"role": m["role"], "content": m["content"]} for m in history[-4:]]
    messages.append({"role": "user", "content": prompt})

    response = co.chat(model=COHERE_MODEL, messages=messages, temperature=0.3)
    return response.message.content[0].text


def chips_html(sources):
    return "".join(f'<span class="source-chip">📄 {s}</span>' for s in sources)


# ---------------- Session state ----------------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)
st.session_state.setdefault("doc_id", None)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### 🔑 Cohere API key")
    api_key_input = st.text_input(
        "Enter your key",
        type="password",
        placeholder="Paste your Cohere API key",
        key="cohere_key_input",
        help="Stored only for this browser session. Get a key at dashboard.cohere.com.",
    )
    api_key = api_key_input or os.getenv("COHERE_API_KEY", "")
    if api_key:
        st.success("Key set")
    else:
        st.warning("Enter a key to start asking questions.")

    st.divider()
    st.markdown("### 📄 Resume")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], key="uploader")

    st.divider()
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Chunks to retrieve", 1, 5, 3,
                      help="More chunks give more context but a longer prompt.")
    threshold = st.slider("Relevance threshold", 0.5, 4.0, 2.0, 0.05,
                          help="Lower is stricter. Raise it if relevant questions are rejected.")

    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Header ----------------
st.markdown("""
<div class="hero">
    <h1>💼 Resume Q&amp;A Assistant</h1>
    <p>Upload a resume, enter your Cohere key, and ask anything about it.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- Load the document ----------------
if uploaded is not None:
    pdf_bytes = uploaded.getvalue()
    doc_name = uploaded.name
elif os.path.exists(DEFAULT_PDF):
    with open(DEFAULT_PDF, "rb") as f:
        pdf_bytes = f.read()
    doc_name = DEFAULT_PDF
else:
    pdf_bytes, doc_name = None, None

if pdf_bytes is None:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

try:
    embedder = load_embedder()
    bundle = build_index(embedder, pdf_bytes, doc_name)
except Exception as e:
    st.error(f"Could not process this document: {e}")
    st.stop()

# Reset the chat when a different document is loaded
doc_id = f"{doc_name}-{len(pdf_bytes)}"
if st.session_state.doc_id != doc_id:
    st.session_state.doc_id = doc_id
    st.session_state.messages = []

st.markdown(
    f'<div class="status-card">📄 <b>{doc_name}</b> · {len(bundle["texts"])} chunks indexed</div>',
    unsafe_allow_html=True,
)

# ---------------- Sample questions ----------------
SAMPLE_QUESTIONS = [
    "What is the candidate's work experience?",
    "What are the key technical skills?",
    "What education is listed?",
]
if not st.session_state.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(len(SAMPLE_QUESTIONS))
    for col, q in zip(cols, SAMPLE_QUESTIONS):
        if col.button(q, key=f"sample_{q}"):
            st.session_state.pending = q
            st.rerun()

# ---------------- Chat history ----------------
for msg in st.session_state.messages:
    avatar = "🧑‍💼" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.markdown(chips_html(msg["sources"]), unsafe_allow_html=True)

# ---------------- Input ----------------
typed = st.chat_input(
    "Type your question here...",
    disabled=not api_key,
)
query = typed or st.session_state.pending
st.session_state.pending = None

if query and not api_key:
    st.warning("Enter your Cohere API key in the sidebar first.")
    query = None

if query:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="🤖"):
        results = retrieve(query, embedder, bundle, top_k, threshold)
        st.caption(f"Best match distance: {bundle['best_distance']:.2f} (threshold: {threshold:.2f})")

        if not results:
            answer = "I couldn't find anything relevant to that in the document. Try rephrasing, or raise the relevance threshold in the sidebar."
            used_sources = []
            st.markdown(answer)
        else:
            try:
                with st.spinner("Generating answer..."):
                    answer = ask_cohere(query, results, api_key, history)
                used_sources = sorted({r["source"] for r in results})
                st.markdown(answer)
                st.markdown(chips_html(used_sources), unsafe_allow_html=True)
            except cohere.errors.UnauthorizedError:
                answer = "The Cohere API key was rejected. Check the key in the sidebar."
                used_sources = []
                st.error(answer)
            except Exception as e:
                answer = f"Something went wrong while contacting Cohere: {e}"
                used_sources = []
                st.error(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": used_sources}
    )