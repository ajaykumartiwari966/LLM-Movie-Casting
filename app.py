# PURPOSE: Full Streamlit chatbot interface.
# Users upload documents, ask questions, get answers grounded in their docs.
# Maintains chat history so follow-up questions work naturally.

import streamlit as st
import os
import tempfile
from ingestor  import ingest_document
from embedder  import build_faiss_index, load_faiss_index, get_embedding_model
from retriever import retrieve_relevant_chunks, format_context
from generator import load_llm, generate_answer

st.set_page_config(
    page_title="📄 RAG Document Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG Document Chatbot")
st.markdown("Upload a PDF, DOCX, or TXT file and ask questions about it.")

# ─── Load models once (cached so they don't reload on every interaction) ───────
@st.cache_resource
def get_models():
    """PURPOSE: Load embedding model + LLM once and keep in memory."""
    embed_model = get_embedding_model()
    llm         = load_llm()
    return embed_model, llm

@st.cache_resource
def get_index():
    """PURPOSE: Load existing FAISS index if available."""
    return load_faiss_index()

# ─── Session state: chat history ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "index" not in st.session_state:
    st.session_state.index  = None
    st.session_state.chunks = None

# ─── Sidebar: Document Upload ─────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx", "txt"],
        help="Supported: PDF, Word (.docx), Plain text (.txt)"
    )

    if uploaded_file:
        if st.button("Process Document", type="primary"):
            with st.spinner("Extracting text and building index..."):
                try:
                    # Save uploaded file temporarily
                    suffix = os.path.splitext(uploaded_file.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    # Ingest → chunk → embed → index
                    chunks = ingest_document(tmp_path)
                    embed_model, _ = get_models()
                    index, chunks  = build_faiss_index(chunks)

                    # Store in session
                    st.session_state.index  = index
                    st.session_state.chunks = chunks

                    # Clean up temp file
                    os.unlink(tmp_path)

                    st.success(f"✅ Processed! {len(chunks)} chunks indexed.")
                    st.info("You can now ask questions below.")

                except Exception as e:
                    st.error(f"Error processing document: {str(e)}")

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Upload your document")
    st.markdown("2. Text is split into chunks")
    st.markdown("3. Chunks are embedded to vectors")
    st.markdown("4. Your question retrieves relevant chunks")
    st.markdown("5. Llama 2 generates answer from chunks")

    # Clear chat button
    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ─── Main: Chat Interface ─────────────────────────────────────────────────────

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your document..."):

    # Check document is loaded
    if st.session_state.index is None:
        st.warning("Please upload and process a document first!")
    else:
        # Show user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    embed_model, llm = get_models()

                    # Step 1: Retrieve relevant chunks
                    retrieved = retrieve_relevant_chunks(
                        prompt,
                        st.session_state.index,
                        st.session_state.chunks,
                        embed_model
                    )

                    # Step 2: Format context
                    context = format_context(retrieved)

                    # Step 3: Generate answer
                    answer = generate_answer(llm, prompt, context)

                    # Display answer
                    st.markdown(answer)

                    # Show source chunks in expander
                    with st.expander("📚 View source chunks used"):
                        for i, chunk in enumerate(retrieved, 1):
                            st.markdown(f"**Source {i}** (relevance score: {chunk['score']:.4f})")
                            st.text(chunk["chunk"][:300] + "...")
                            st.markdown("---")

                    # Save to history
                    st.session_state.messages.append({
                        "role"   : "assistant",
                        "content": answer
                    })

                except Exception as e:
                    error_msg = f"Error generating answer: {str(e)}"
                    st.error(error_msg)