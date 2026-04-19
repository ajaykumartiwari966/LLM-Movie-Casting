# PURPOSE: Accept PDF, DOCX, or TXT files and extract raw text from them.
# This is Step 1 of the RAG pipeline — get the text out of the document
# so it can be split into chunks and converted to embeddings.

import os
import pdfplumber
import fitz                         # PyMuPDF — faster PDF extraction
import docx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils import CHUNK_SIZE, CHUNK_OVERLAP


def extract_text_from_pdf(file_path):
    """
    PURPOSE: Extract all text from a PDF file.
    Uses PyMuPDF (fitz) as primary extractor — fast and handles most PDFs.
    Falls back to pdfplumber for digital PDFs without selectable text.
    Falls back to OCR for scanned/image-based PDFs.
    """
    text = ""

    # Primary: PyMuPDF
    try:
        doc = fitz.open(file_path)
        for page in doc:
            text += page.get_text()
        doc.close()
    except Exception as e:
        print(f"PyMuPDF failed: {e}")

    # Fallback 1: pdfplumber
    if not text.strip():
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            print(f"pdfplumber failed: {e}")

    # Fallback 2: OCR for scanned/image-based PDFs
    if not text.strip():
        try:
            import pytesseract
            from pdf2image import convert_from_path
            pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            print("Attempting OCR on scanned PDF...")
            images = convert_from_path(file_path)
            for i, img in enumerate(images):
                page_text = pytesseract.image_to_string(img)
                text += page_text + "\n"
                print(f"OCR page {i + 1} of {len(images)} done")
            print("OCR extraction complete.")
        except ImportError:
            print("OCR not available. Install: pip install pytesseract pillow pdf2image")
            print("Also install Tesseract from: https://github.com/UB-Mannheim/tesseract/wiki")
        except Exception as e:
            print(f"OCR failed: {e}")

    return text.strip()


def extract_text_from_docx(file_path):
    """
    PURPOSE: Extract all text from a Word (.docx) document.
    Reads paragraph by paragraph to preserve structure.
    """
    doc  = docx.Document(file_path)
    text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    return text.strip()


def extract_text_from_txt(file_path):
    """
    PURPOSE: Read plain text files directly.
    Tries UTF-8 first, falls back to latin-1 for older files.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except UnicodeDecodeError:
        with open(file_path, "r", encoding="latin-1") as f:
            return f.read().strip()


def extract_text(file_path):
    """
    PURPOSE: Auto-detect file type and extract text accordingly.
    Single entry point used by the rest of the pipeline.
    Supported: .pdf, .docx, .txt
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    elif ext == ".txt":
        return extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, DOCX, or TXT.")


def split_text_into_chunks(text):
    """
    PURPOSE: Split large document text into smaller overlapping chunks.
    Why chunking?
      - LLMs have a context window limit (can't read entire document at once)
      - Smaller chunks make retrieval more precise
      - Overlap ensures context isn't lost at chunk boundaries
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_text(text)
    print(f"Document split into {len(chunks)} chunks")
    return chunks


def ingest_document(file_path):
    """
    PURPOSE: Full ingestion pipeline for one document.
    Returns list of text chunks ready for embedding.
    Flow: file -> extract text -> split into chunks -> return chunks
    """
    print(f"Ingesting: {os.path.basename(file_path)}")
    text = extract_text(file_path)
    if not text:
        raise ValueError(
            "No text could be extracted from this document.\n"
            "If this is a scanned PDF, install OCR support:\n"
            "  pip install pytesseract pillow pdf2image\n"
            "  Download Tesseract: https://github.com/UB-Mannheim/tesseract/wiki"
        )
    print(f"Extracted {len(text)} characters")
    chunks = split_text_into_chunks(text)
    return chunks


if __name__ == "__main__":
    test_file = r"D:\LLM Movie Casting\sample.pdf"

    if not os.path.exists(test_file):
        print(f"No test file found at: {test_file}")
        print("Skipping test — ingestor.py is ready to use from the main app.")
    else:
        chunks = ingest_document(test_file)
        print(f"\nFirst chunk preview:\n{chunks[0][:200]}")