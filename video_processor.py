# PURPOSE: Full video analysis pipeline for long videos (10+ minutes).
# Handles MP4, AVI, MOV, MKV and animated GIFs.
# Designed to be called from app.py with an uploaded file path.
# No hardcoded test files — all input comes from the Streamlit uploader.
#
# Pipeline:
#   1. Extract frames every N seconds (not every frame — too slow for long videos)
#   2. Analyze each frame: caption + OCR + face detection
#   3. Extract audio track and transcribe with faster-whisper
#   4. Combine everything into timestamped chunks for RAG

import cv2
import os
import numpy as np
from tqdm import tqdm
from faster_whisper import WhisperModel
try:
    from moviepy.editor import VideoFileClip      # moviepy v1
except ImportError:
    from moviepy import VideoFileClip             # moviepy v2
from image_processor import analyze_image, draw_faces_on_image
from utils import FRAME_INTERVAL, MAX_FRAMES, TEMP_DIR


# ─── Load faster-whisper once ─────────────────────────────────────────────────
# faster-whisper uses CTranslate2 backend — no Numba, no CUDA required
# compute_type="int8" = runs efficiently on CPU only
print("Loading Whisper model (audio transcription)...")
WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")


def extract_frames(video_path, interval_seconds=FRAME_INTERVAL, max_frames=MAX_FRAMES):
    """
    PURPOSE: Extract frames from video at regular intervals.
    For a 30-minute video with interval=30s → extracts 60 frames.
    Caps at MAX_FRAMES to manage memory for very long videos.

    Returns list of:
      {"frame_path": ..., "timestamp": ..., "timestamp_str": ...}
    """
    # Validate file exists before opening
    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"Video file not found: {video_path}\n"
            f"Please upload a video file through the Streamlit interface."
        )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(
            f"Cannot open video: {os.path.basename(video_path)}\n"
            f"Supported formats: MP4, AVI, MOV, MKV"
        )

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / fps if fps > 0 else 0

    print(f"Video info: {duration:.1f}s duration, {fps:.1f} fps, {total_frames} frames")

    # Calculate which frame numbers to extract
    frame_step    = int(fps * interval_seconds)
    frame_numbers = list(range(0, total_frames, frame_step))[:max_frames]

    print(f"Extracting {len(frame_numbers)} frames (1 every {interval_seconds}s)...")

    extracted = []
    frame_dir = os.path.join(TEMP_DIR, "frames")
    os.makedirs(frame_dir, exist_ok=True)

    for frame_num in tqdm(frame_numbers, desc="Extracting frames"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()

        if not ret:
            continue

        timestamp     = frame_num / fps
        timestamp_str = f"{int(timestamp // 60):02d}:{int(timestamp % 60):02d}"

        # Save frame as image
        frame_path = os.path.join(frame_dir, f"frame_{frame_num:06d}.jpg")
        cv2.imwrite(frame_path, frame)

        extracted.append({
            "frame_path"   : frame_path,
            "frame_number" : frame_num,
            "timestamp"    : timestamp,
            "timestamp_str": timestamp_str
        })

    cap.release()
    print(f"Extracted {len(extracted)} frames")
    return extracted


def extract_audio_and_transcribe(video_path):
    """
    PURPOSE: Extract audio track from video and transcribe speech to text
    using faster-whisper (runs locally, no API needed, no Numba required).

    For long videos faster-whisper handles the full audio — it auto-segments
    and returns timestamped segments so we know WHEN things were said.

    Returns list of:
      {"start": float, "end": float, "text": str, "timestamp_str": str}
    """
    print("Extracting audio from video...")

    audio_path = os.path.join(TEMP_DIR, "audio.wav")

    try:
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            print("No audio track found in video")
            return []
        clip.audio.write_audiofile(audio_path, verbose=False, logger=None)
        clip.close()
    except Exception as e:
        print(f"Audio extraction error: {e}")
        return []

    # faster-whisper returns a generator — must iterate to get all segments
    print("Transcribing audio with faster-whisper...")
    segments, info = WHISPER_MODEL.transcribe(
        audio_path,
        beam_size=5,
        language="en"       # set to None for auto language detection
    )

    print(f"Detected language: {info.language} "
          f"(confidence: {info.language_probability:.2f})")

    transcription = []
    for seg in segments:
        start_str = f"{int(seg.start // 60):02d}:{int(seg.start % 60):02d}"
        transcription.append({
            "start"        : seg.start,
            "end"          : seg.end,
            "text"         : seg.text.strip(),
            "timestamp_str": start_str
        })

    print(f"Transcribed {len(transcription)} speech segments")

    if os.path.exists(audio_path):
        os.remove(audio_path)

    return transcription


def analyze_frames(extracted_frames):
    """
    PURPOSE: Run full image analysis (caption + OCR + faces) on each frame.
    Adds analysis results to each frame dict.
    Skips frames that are too similar to previous (avoids duplicate analysis).
    """
    print(f"Analyzing {len(extracted_frames)} frames...")
    analyzed  = []
    prev_desc = ""

    for frame_data in tqdm(extracted_frames, desc="Analyzing frames"):
        result = analyze_image(frame_data["frame_path"])

        # Skip if nearly identical to previous frame description
        if result["combined"] == prev_desc:
            continue

        frame_data.update({
            "caption"   : result["caption"],
            "ocr_text"  : result["ocr_text"],
            "face_count": result["face_count"],
            "face_info" : result["face_info"],
            "combined"  : result["combined"]
        })

        analyzed.append(frame_data)
        prev_desc = result["combined"]

    print(f"Analyzed {len(analyzed)} unique frames")
    return analyzed


def build_video_chunks(analyzed_frames, transcription):
    """
    PURPOSE: Combine frame analysis + audio transcription into
    timestamped text chunks ready for the FAISS embedding pipeline.

    Each chunk covers a time window and includes:
      - What was SEEN in that window (frame captions, OCR, faces)
      - What was SAID in that window (Whisper transcription)

    Example chunk:
      '[00:02:30] Visual: a man in a suit walking down a corridor.
       Text on screen: EPISODE 3. Faces: 1 face detected.
       Audio: "We need to talk about what happened last night."'
    """
    chunks = []

    # ── Frame-based chunks ────────────────────────────────────────────────────
    for frame in analyzed_frames:
        ts  = frame["timestamp_str"]
        sec = frame["timestamp"]

        # Find audio segments that overlap this frame's timestamp
        audio_at_time = [
            t["text"] for t in transcription
            if abs(t["start"] - sec) <= FRAME_INTERVAL
        ]
        audio_text = " ".join(audio_at_time).strip()

        # Build chunk text
        chunk_parts = [f"[{ts}]"]

        if frame.get("caption"):
            chunk_parts.append(f"Visual: {frame['caption']}.")

        if frame.get("ocr_text"):
            chunk_parts.append(f"Text on screen: {frame['ocr_text']}.")

        if frame.get("face_count", 0) > 0:
            chunk_parts.append(
                f"Faces: {frame['face_count']} "
                f"{'face' if frame['face_count'] == 1 else 'faces'} detected."
            )

        if audio_text:
            chunk_parts.append(f"Audio: \"{audio_text}\"")

        chunks.append(" ".join(chunk_parts))

    # ── Pure audio chunks (speech not near any extracted frame) ───────────────
    for seg in transcription:
        if seg["text"]:
            chunks.append(
                f"[{seg['timestamp_str']}] Spoken: \"{seg['text']}\""
            )

    print(f"Built {len(chunks)} video chunks for indexing")
    return chunks


def analyze_video(video_path):
    """
    PURPOSE: Master function — runs full video analysis pipeline.
    Called from app.py after user uploads a video through Streamlit.
    Returns dict with all results + chunks ready for FAISS embedding.

    Flow:
      uploaded video path (from Streamlit temp file)
        → validate file exists
        → extract frames every 30s
        → analyze each frame (caption + OCR + faces)
        → extract + transcribe audio
        → combine into timestamped chunks
        → return chunks for RAG pipeline
    """
    # Validate input
    if not video_path:
        raise ValueError("No video path provided. Please upload a video file.")

    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"Video file not found: {video_path}\n"
            f"Please upload a video file through the Streamlit interface."
        )

    supported = [".mp4", ".avi", ".mov", ".mkv"]
    ext       = os.path.splitext(video_path)[1].lower()
    if ext not in supported:
        raise ValueError(
            f"Unsupported format: {ext}\n"
            f"Supported formats: {', '.join(supported)}"
        )

    print(f"\nAnalyzing video: {os.path.basename(video_path)}")
    print("=" * 50)

    # Step 1: Extract frames
    frames = extract_frames(video_path)

    # Step 2: Analyze frames
    analyzed = analyze_frames(frames)

    # Step 3: Transcribe audio
    transcription = extract_audio_and_transcribe(video_path)

    # Step 4: Build chunks
    chunks = build_video_chunks(analyzed, transcription)

    # Summary stats
    total_faces = sum(f.get("face_count", 0) for f in analyzed)

    return {
        "frames"       : analyzed,
        "transcription": transcription,
        "chunks"       : chunks,
        "stats"        : {
            "frames_analyzed"     : len(analyzed),
            "speech_segments"     : len(transcription),
            "total_faces_detected": total_faces,
            "total_chunks"        : len(chunks)
        }
    }


def extract_gif_frames(gif_path):
    """
    PURPOSE: Extract frames from animated GIF files.
    Called from app.py after user uploads a GIF through Streamlit.
    GIFs don't have audio — only frame analysis is done.
    Returns chunks describing each unique frame of the GIF.
    """
    if not os.path.exists(gif_path):
        raise FileNotFoundError(
            f"GIF file not found: {gif_path}\n"
            f"Please upload a GIF file through the Streamlit interface."
        )

    print(f"Processing GIF: {os.path.basename(gif_path)}")
    cap      = cv2.VideoCapture(gif_path)
    chunks   = []
    frame_no = 0

    frame_dir = os.path.join(TEMP_DIR, "gif_frames")
    os.makedirs(frame_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_path = os.path.join(frame_dir, f"gif_frame_{frame_no:04d}.jpg")
        cv2.imwrite(frame_path, frame)

        result = analyze_image(frame_path)
        if result["combined"]:
            chunks.append(f"[GIF Frame {frame_no}] {result['combined']}")

        frame_no += 1

    cap.release()
    print(f"Processed {frame_no} GIF frames → {len(chunks)} chunks")
    return chunks


# ─── NO standalone test code at the bottom ───────────────────────────────────
# This file is designed to be imported by app.py only.
# To test: run app.py and upload a video through the Streamlit interface.
# Command: python -m streamlit run app.py