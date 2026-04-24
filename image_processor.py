# PURPOSE: Full image analysis pipeline.
# Given an image file it will:
#   1. Extract any text visible in the image (OCR via EasyOCR)
#   2. Generate a natural language description (AI caption via BLIP)
#   3. Detect faces and count them (OpenCV Haar cascade)
#   4. Combine everything into text chunks for the RAG pipeline

import cv2
import numpy as np
import easyocr
import os
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
from utils import FACE_MIN_AREA

# ─── Load models once at module level (avoids reloading) ──────────────────────
print("Loading OCR model...")
OCR_READER = easyocr.Reader(['en'], gpu=False)

print("Loading image captioning model (BLIP)...")
BLIP_PROCESSOR = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
BLIP_MODEL     = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
BLIP_MODEL.eval()

# Haar cascade for face detection
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def extract_text_ocr(image_path):
    """
    PURPOSE: Extract any text visible in the image using EasyOCR.
    Handles signs, subtitles, watermarks, printed text, handwriting.
    Returns a single string of all detected text.
    """
    try:
        results = OCR_READER.readtext(image_path)
        if not results:
            return ""
        # Each result is (bbox, text, confidence)
        # Filter low confidence results (below 30%)
        texts = [r[1] for r in results if r[2] > 0.3]
        return " ".join(texts).strip()
    except Exception as e:
        print(f"OCR error: {e}")
        return ""


def generate_caption(image_path):
    """
    PURPOSE: Generate a natural language description of the image using BLIP.
    BLIP (Bootstrapped Language Image Pretraining) produces captions like:
    'a woman in a red dress standing in front of a building'
    This becomes searchable text in the RAG pipeline.
    """
    try:
        image = Image.open(image_path).convert("RGB")

        # Unconditional caption (describe without any prompt hint)
        inputs = BLIP_PROCESSOR(image, return_tensors="pt")
        with torch.no_grad():
            output = BLIP_MODEL.generate(**inputs, max_new_tokens=100)
        caption = BLIP_PROCESSOR.decode(output[0], skip_special_tokens=True)

        # Conditional caption (guided by prompt)
        inputs2 = BLIP_PROCESSOR(
            image, "a photography of", return_tensors="pt"
        )
        with torch.no_grad():
            output2 = BLIP_MODEL.generate(**inputs2, max_new_tokens=100)
        caption2 = BLIP_PROCESSOR.decode(output2[0], skip_special_tokens=True)

        return f"{caption}. {caption2}".strip()
    except Exception as e:
        print(f"Caption error: {e}")
        return ""


def detect_faces(image_path):
    """
    PURPOSE: Detect faces in the image using OpenCV Haar Cascade.
    Returns count of faces detected and their bounding box coordinates.
    Used to add face context to the RAG chunks:
    e.g. '3 faces detected in this image at positions ...'
    """
    try:
        img  = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            return 0, []

        face_info = []
        for (x, y, w, h) in faces:
            face_info.append({
                "x": int(x), "y": int(y),
                "w": int(w), "h": int(h),
                "area": int(w * h)
            })

        return len(faces), face_info
    except Exception as e:
        print(f"Face detection error: {e}")
        return 0, []


def draw_faces_on_image(image_path, output_path):
    """
    PURPOSE: Draw bounding boxes on detected faces and save result.
    Used to show the user which faces were detected in the Streamlit UI.
    """
    img  = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 230, 100), 2)
        cv2.putText(img, "Face", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 100), 2)

    cv2.imwrite(output_path, img)
    return output_path


def analyze_image(image_path):
    """
    PURPOSE: Master function — runs all analyses on one image.
    Returns a dict with all results + a combined text chunk
    ready to be embedded into the FAISS index.

    Combined chunk example:
      'Image description: a woman in red dress standing outside a cafe.
       Text in image: CAFE DU MONDE OPEN 24 HOURS.
       Faces detected: 2 faces found in this image.'
    """
    print(f"Analyzing image: {os.path.basename(image_path)}")

    # Run all three analyses
    caption    = generate_caption(image_path)
    ocr_text   = extract_text_ocr(image_path)
    face_count, face_info = detect_faces(image_path)

    # Build combined text chunk for RAG
    parts = []

    if caption:
        parts.append(f"Image description: {caption}.")

    if ocr_text:
        parts.append(f"Text visible in image: {ocr_text}.")

    if face_count > 0:
        parts.append(
            f"Faces detected: {face_count} "
            f"{'face' if face_count == 1 else 'faces'} found in this image."
        )
    else:
        parts.append("Faces detected: No faces found in this image.")

    combined_text = " ".join(parts)

    return {
        "caption"    : caption,
        "ocr_text"   : ocr_text,
        "face_count" : face_count,
        "face_info"  : face_info,
        "combined"   : combined_text,
        "chunks"     : [combined_text]   # ready for embedder
    }


if __name__ == "__main__":
    result = analyze_image("test_image.jpg")
    print(f"Caption   : {result['caption']}")
    print(f"OCR Text  : {result['ocr_text']}")
    print(f"Faces     : {result['face_count']}")
    print(f"Combined  : {result['combined']}")