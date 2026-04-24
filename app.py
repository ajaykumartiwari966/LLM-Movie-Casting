# PURPOSE: Complete Streamlit app supporting:
#   Documents (PDF, DOCX, TXT)
#   Images    (JPG, PNG, GIF, BMP, WEBP)
#   Videos    (MP4, AVI, MOV, MKV, GIF)
# 
# LAYOUT:
#   LEFT SIDEBAR  → Chat history only
#   MAIN AREA     → Upload + Analysis results + Chat input

import streamlit as st
import os
from PIL import Image as PILImage

from ingestor        import ingest_document
from embedder        import build_faiss_index, load_faiss_index, get_embedding_model
from retriever       import retrieve_relevant_chunks, format_context
from generator       import load_llm, generate_answer
from image_processor import analyze_image, draw_faces_on_image
from video_processor import analyze_video, extract_gif_frames
from utils           import SUPPORTED_IMAGES, SUPPORTED_VIDEOS, TEMP_DIR

st.set_page_config(
    page_title="🎬 MultiModal RAG",
    page_icon="🎬",
    layout="wide"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #1a1a2e;
    }
    section[data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }
    /* History item styling */
    .history-item {
        background: #16213e;
        border-left: 3px solid #0f3460;
        border-radius: 6px;
        padding: 8px 12px;
        margin-bottom: 8px;
        font-size: 0.85rem;
        color: #a0aec0;
    }
    .history-item .role {
        font-weight: bold;
        color: #63b3ed;
        margin-bottom: 2px;
    }
    /* Analysis card styling */
    .analysis-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 16px;
    }
    /* Metric card */
    .metric-row {
        display: flex;
        gap: 12px;
        margin-top: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load models once ─────────────────────────────────────────────────────────
@st.cache_resource
def get_models():
    """PURPOSE: Cache embedding model + LLM in memory — loads once only."""
    embed_model = get_embedding_model()
    llm         = load_llm()
    return embed_model, llm

# ─── Session state ────────────────────────────────────────────────────────────
defaults = {
    "messages"      : [],
    "index"         : None,
    "chunks"        : None,
    "uploaded_type" : None,
    "video_stats"   : None,
    "image_result"  : None,
    "file_name"     : None,
    "analysis_done" : False,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ══════════════════════════════════════════════════════════════════════════════
# LEFT SIDEBAR — Chat History Only
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 💬 Chat History")
    st.markdown("---")

    if not st.session_state.messages:
        st.markdown(
            "<div style='color:#666; font-size:0.85rem; text-align:center; "
            "margin-top:20px;'>No messages yet.<br>Upload a file and start chatting!</div>",
            unsafe_allow_html=True
        )
    else:
        # Show all messages in history
        for i, msg in enumerate(st.session_state.messages):
            role_label = "🧑 You"   if msg["role"] == "user" else "🤖 AI"
            role_color = "#63b3ed" if msg["role"] == "user" else "#68d391"
            preview    = msg["content"][:120] + "..." if len(msg["content"]) > 120 else msg["content"]

            st.markdown(
                f"""<div class="history-item">
                    <div class="role" style="color:{role_color}">{role_label}</div>
                    <div>{preview}</div>
                </div>""",
                unsafe_allow_html=True
            )

    st.markdown("---")

    # Clear history button
    if st.button("🗑 Clear History", use_container_width=True):
        st.session_state.messages      = []
        st.session_state.index         = None
        st.session_state.chunks        = None
        st.session_state.uploaded_type = None
        st.session_state.video_stats   = None
        st.session_state.image_result  = None
        st.session_state.file_name     = None
        st.session_state.analysis_done = False
        st.rerun()

    # Show currently loaded file
    if st.session_state.file_name:
        st.markdown("---")
        st.markdown("**📁 Loaded File:**")
        st.markdown(
            f"<div style='background:#0f3460; padding:8px 12px; border-radius:6px; "
            f"font-size:0.85rem; word-break:break-all;'>{st.session_state.file_name}</div>",
            unsafe_allow_html=True
        )

# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════
st.title("🎬 MultiModal RAG Chatbot")
st.markdown("Upload a **document, image, or video** — then ask anything about it.")
st.markdown("---")

# ─── SECTION 1: Upload ────────────────────────────────────────────────────────
st.subheader("📁 Upload File")

upload_col, type_col = st.columns([3, 1])

with type_col:
    upload_type = st.radio(
        "File type",
        ["📄 Document", "🖼 Image", "🎬 Video"],
    )

with upload_col:
    if upload_type == "📄 Document":
        uploaded_file = st.file_uploader(
            "Choose a PDF, DOCX, or TXT file",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed"
        )
    elif upload_type == "🖼 Image":
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=["jpg", "jpeg", "png", "bmp", "webp", "gif"],
            label_visibility="collapsed"
        )
    else:
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=["mp4", "avi", "mov", "mkv", "gif"],
            label_visibility="collapsed"
        )
        st.caption("⚠ Long videos (10+ min) may take 10–20 minutes to process.")

# Process button
if uploaded_file:
    if st.button("🚀 Process File", type="primary", use_container_width=True):
        with st.status("Processing your file...", expanded=True) as status:
            try:
                suffix   = os.path.splitext(uploaded_file.name)[1].lower()
                tmp_path = os.path.join(TEMP_DIR, f"upload{suffix}")
                os.makedirs(TEMP_DIR, exist_ok=True)

                with open(tmp_path, "wb") as f:
                    f.write(uploaded_file.read())

                embed_model, _ = get_models()
                chunks = []

                # ── Document ──────────────────────────────────────────────────
                if upload_type == "📄 Document":
                    st.write("📄 Extracting text...")
                    chunks = ingest_document(tmp_path)
                    st.session_state.uploaded_type = "document"

                # ── Image ─────────────────────────────────────────────────────
                elif upload_type == "🖼 Image":
                    st.write("🔍 Running OCR...")
                    st.write("🖼 Generating caption...")
                    st.write("👤 Detecting faces...")
                    result = analyze_image(tmp_path)
                    chunks = result["chunks"]
                    st.session_state.image_result  = result
                    st.session_state.uploaded_type = "image"

                    # Save annotated image
                    annotated_path = os.path.join(TEMP_DIR, "annotated.jpg")
                    draw_faces_on_image(tmp_path, annotated_path)

                # ── Video ─────────────────────────────────────────────────────
                elif upload_type == "🎬 Video":
                    if suffix == ".gif":
                        st.write("🎞 Extracting GIF frames...")
                        chunks = extract_gif_frames(tmp_path)
                        st.session_state.uploaded_type = "gif"
                    else:
                        st.write("🎞 Extracting frames...")
                        st.write("🔍 Analyzing frames...")
                        st.write("🎙 Transcribing audio...")
                        result = analyze_video(tmp_path)
                        chunks = result["chunks"]
                        st.session_state.video_stats   = result["stats"]
                        st.session_state.uploaded_type = "video"

                # Build FAISS index
                st.write("🧠 Building search index...")
                if chunks:
                    index, chunks = build_faiss_index(chunks)
                    st.session_state.index         = index
                    st.session_state.chunks        = chunks
                    st.session_state.file_name     = uploaded_file.name
                    st.session_state.analysis_done = True
                    status.update(
                        label=f"✅ Done! {len(chunks)} chunks indexed.",
                        state="complete"
                    )
                else:
                    status.update(label="❌ No content extracted.", state="error")

            except Exception as e:
                status.update(label=f"❌ Error: {str(e)}", state="error")
                st.exception(e)

st.markdown("---")

# ─── SECTION 2: Analysis Results ─────────────────────────────────────────────
if st.session_state.analysis_done:
    st.subheader("📊 Analysis Results")

    # ── Image results ─────────────────────────────────────────────────────────
    if st.session_state.uploaded_type == "image" and st.session_state.image_result:
        r = st.session_state.image_result

        img_col, info_col = st.columns([1, 1])

        with img_col:
            st.markdown("**Original Image**")
            orig_path = os.path.join(TEMP_DIR, f"upload.jpg")
            if os.path.exists(orig_path):
                st.image(orig_path, use_container_width=True)

            annotated_path = os.path.join(TEMP_DIR, "annotated.jpg")
            if os.path.exists(annotated_path):
                st.markdown("**Detected Faces**")
                st.image(annotated_path, use_container_width=True)

        with info_col:
            st.markdown("**📋 Extracted Information**")

            st.metric("Faces Detected", r["face_count"])

            if r.get("caption"):
                st.markdown("**🖼 AI Caption:**")
                st.info(r["caption"])

            if r.get("ocr_text"):
                st.markdown("**📝 Text Found in Image (OCR):**")
                st.code(r["ocr_text"])
            else:
                st.markdown("**📝 OCR:**")
                st.caption("No text detected in image.")

            st.markdown("**🧩 Combined chunk sent to RAG:**")
            with st.expander("View full chunk"):
                st.text(r.get("combined", ""))

    # ── Video results ─────────────────────────────────────────────────────────
    elif st.session_state.uploaded_type == "video" and st.session_state.video_stats:
        s = st.session_state.video_stats

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Frames Analyzed",       s["frames_analyzed"])
        m2.metric("Speech Segments",       s["speech_segments"])
        m3.metric("Total Faces Detected",  s["total_faces_detected"])
        m4.metric("Total Chunks Indexed",  s["total_chunks"])

        # Show sample frames
        frame_dir = os.path.join(TEMP_DIR, "frames")
        if os.path.exists(frame_dir):
            frame_files = sorted(os.listdir(frame_dir))[:6]
            if frame_files:
                st.markdown("**🎞 Sample Extracted Frames:**")
                cols = st.columns(len(frame_files))
                for col, fname in zip(cols, frame_files):
                    fpath = os.path.join(frame_dir, fname)
                    col.image(fpath, use_container_width=True)

    # ── Document results ──────────────────────────────────────────────────────
    elif st.session_state.uploaded_type == "document":
        st.success(
            f"✅ Document indexed successfully — "
            f"{len(st.session_state.chunks)} chunks ready for search."
        )
        with st.expander("📄 Preview first 3 chunks"):
            for i, chunk in enumerate(st.session_state.chunks[:3], 1):
                st.markdown(f"**Chunk {i}:**")
                st.text(chunk[:300] + "...")
                st.markdown("---")

    st.markdown("---")

# ─── SECTION 3: Suggested Questions ──────────────────────────────────────────
if st.session_state.analysis_done and not st.session_state.messages:
    st.subheader("💡 Try asking:")

    if st.session_state.uploaded_type == "image":
        questions = [
            "What is in this image?",
            "How many faces are detected?",
            "What text appears in the image?"
        ]
    elif st.session_state.uploaded_type in ["video", "gif"]:
        questions = [
            "What happens in this video?",
            "What is being said in the video?",
            "How many faces appear in the video?"
        ]
    else:
        questions = [
            "Summarize this document",
            "What are the key points?",
            "What is the main topic?"
        ]

    cols = st.columns(3)
    for col, q in zip(cols, questions):
        if col.button(q, use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": q})
            st.rerun()

    st.markdown("---")

# ─── SECTION 4: Chat Interface ────────────────────────────────────────────────
st.subheader("💬 Chat")

# Display only current conversation (full history is in sidebar)
if st.session_state.messages:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
else:
    if not st.session_state.analysis_done:
        st.info("Upload and process a file above to start chatting.")

# Chat input
if prompt := st.chat_input("Ask anything about your uploaded file..."):
    if st.session_state.index is None:
        st.warning("Please upload and process a file first!")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching and generating answer..."):
                try:
                    embed_model, llm = get_models()

                    # Retrieve relevant chunks
                    retrieved = retrieve_relevant_chunks(
                        prompt,
                        st.session_state.index,
                        st.session_state.chunks,
                        embed_model
                    )

                    context = format_context(retrieved)
                    answer  = generate_answer(llm, prompt, context)

                    st.markdown(answer)

                    # Show source chunks
                    with st.expander("📚 View source chunks used"):
                        for i, chunk in enumerate(retrieved, 1):
                            st.markdown(f"**Source {i}** "
                                        f"(score: {chunk['score']:.4f})")
                            st.text(chunk["chunk"][:300] + "...")
                            st.markdown("---")

                    st.session_state.messages.append({
                        "role": "assistant", "content": answer
                    })
                    st.rerun()

                except Exception as e:
                    st.error(f"Error: {str(e)}")