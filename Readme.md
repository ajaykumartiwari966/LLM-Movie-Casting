# 🎬 LLM Movie Casting — RAG-Powered Document Q&A

A local Retrieval-Augmented Generation (RAG) app that lets you upload casting
documents (PDF, DOCX, TXT) and ask questions about them using a local Llama 2 LLM.
No internet required after setup — everything runs on your machine.

---

## 📁 Project Structure
# 🎬 LLM Movie Casting — RAG-Powered Document Q&A

A local Retrieval-Augmented Generation (RAG) app that lets you upload casting
documents (PDF, DOCX, TXT) and ask questions about them using a local Llama 2 LLM.
No internet required after setup — everything runs on your machine.

---

## 📁 Project Structure
---

## ⚙️ How It Works
User uploads document
↓
ingestor.py   → Extract raw text from PDF / DOCX / TXT
↓
embedder.py   → Split into chunks → convert to vectors → save to FAISS index
↓
User asks a question
↓
retriever.py  → Embed query → find top 4 most relevant chunks
↓
generator.py  → Send chunks + question to Llama 2 → return answer
↓
app.py        → Display answer in Streamlit UI
---

## 🛠️ Setup Instructions

### 1. Clone or download the project
```bash
cd "D:\LLM Movie Casting"
```

### 2. Create a virtual environment
```powershell
python -m venv .venv
```

### 3. Activate the virtual environment
```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies
```powershell
pip install -r requirements.txt
pip install langchain-text-splitters pytesseract pdf2image pillow
```

### 5. Download the Llama 2 model
- Go to: https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF
- Download: `llama-2-7b-chat.Q4_K_M.gguf` (~4GB)
- Save it to:
D:\LLM Movie Casting\models\llama-2-7b-chat.gguf
### 6. (Optional) Install Tesseract for scanned PDFs
- Download from: https://github.com/UB-Mannheim/tesseract/wiki
- Install to: `C:\Program Files\Tesseract-OCR\`
- Check "Add to PATH" during installation

---

## 🚀 Running the App

```powershell
& "d:/LLM Movie Casting/.venv/Scripts/streamlit.exe" run "d:/LLM Movie Casting/app.py"
```

Then open your browser at:
http://localhost:8501
---

## 📋 Usage

1. **Upload a document** — PDF, DOCX, or TXT (e.g. a casting sheet or screenplay)
2. **Wait for processing** — the document is extracted, chunked, and indexed
3. **Ask questions** — type any question about the document
4. **Get answers** — Llama 2 reads the most relevant sections and responds

---

## ⚙️ Configuration

All settings are in `utils.py`:

| Setting          | Default                        | Description                          |
|------------------|--------------------------------|--------------------------------------|
| `CHUNK_SIZE`     | 500                            | Characters per text chunk            |
| `CHUNK_OVERLAP`  | 50                             | Overlap between chunks               |
| `TOP_K`          | 4                              | Chunks retrieved per query           |
| `EMBEDDING_MODEL`| all-MiniLM-L6-v2               | Sentence embedding model             |
| `MAX_TOKENS`     | 512                            | Max tokens in LLM response           |
| `TEMPERATURE`    | 0.7                            | 0 = focused, 1 = creative            |
| `MODEL_PATH`     | models/llama-2-7b-chat.gguf    | Path to local Llama 2 model          |

---

## 📦 Dependencies

| Package               | Purpose                              |
|-----------------------|--------------------------------------|
| streamlit             | Web UI                               |
| langchain             | RAG pipeline framework               |
| faiss-cpu             | Fast vector similarity search        |
| sentence-transformers | Text embeddings (all-MiniLM-L6-v2)   |
| llama-cpp-python      | Run Llama 2 locally                  |
| pymupdf               | Fast PDF text extraction             |
| pdfplumber            | PDF fallback extractor               |
| python-docx           | Word document extraction             |
| pytesseract           | OCR for scanned PDFs                 |
| torch / transformers  | ML framework                         |

---

## ⚠️ Requirements

- Python 3.11
- Windows 10/11
- ~8GB RAM minimum (16GB recommended for Llama 2 7B)
- ~5GB disk space for model file
- CPU only (GPU not required but speeds up inference)

---

## 🐛 Common Issues

**`No module named 'llama_cpp'`**
→ Install Visual Studio Build Tools and run `pip install llama-cpp-python`

**`No text could be extracted from this document`**
→ Your PDF is scanned. Install Tesseract OCR (see Setup step 6)

**`Model not found`**
→ Download the `.gguf` file and place it in the `models/` folder

**Streamlit not found**
→ Run using the `.venv` path:
`& "d:/LLM Movie Casting/.venv/Scripts/streamlit.exe" run app.py`
---

## 📋 Usage

1. **Upload a document** — PDF, DOCX, or TXT (e.g. a casting sheet or screenplay)
2. **Wait for processing** — the document is extracted, chunked, and indexed
3. **Ask questions** — type any question about the document
4. **Get answers** — Llama 2 reads the most relevant sections and responds

---

## ⚙️ Configuration

All settings are in `utils.py`:

| Setting          | Default                        | Description                          |
|------------------|--------------------------------|--------------------------------------|
| `CHUNK_SIZE`     | 500                            | Characters per text chunk            |
| `CHUNK_OVERLAP`  | 50                             | Overlap between chunks               |
| `TOP_K`          | 4                              | Chunks retrieved per query           |
| `EMBEDDING_MODEL`| all-MiniLM-L6-v2               | Sentence embedding model             |
| `MAX_TOKENS`     | 512                            | Max tokens in LLM response           |
| `TEMPERATURE`    | 0.7                            | 0 = focused, 1 = creative            |
| `MODEL_PATH`     | models/llama-2-7b-chat.gguf    | Path to local Llama 2 model          |

---

## 📦 Dependencies

| Package               | Purpose                              |
|-----------------------|--------------------------------------|
| streamlit             | Web UI                               |
| langchain             | RAG pipeline framework               |
| faiss-cpu             | Fast vector similarity search        |
| sentence-transformers | Text embeddings (all-MiniLM-L6-v2)   |
| llama-cpp-python      | Run Llama 2 locally                  |
| pymupdf               | Fast PDF text extraction             |
| pdfplumber            | PDF fallback extractor               |
| python-docx           | Word document extraction             |
| pytesseract           | OCR for scanned PDFs                 |
| torch / transformers  | ML framework                         |

---

## ⚠️ Requirements

- Python 3.11
- Windows 10/11
- ~8GB RAM minimum (16GB recommended for Llama 2 7B)
- ~5GB disk space for model file
- CPU only (GPU not required but speeds up inference)

---

## 🐛 Common Issues

**`No module named 'llama_cpp'`**
→ Install Visual Studio Build Tools and run `pip install llama-cpp-python`

**`No text could be extracted from this document`**
→ Your PDF is scanned. Install Tesseract OCR (see Setup step 6)

**`Model not found`**
→ Download the `.gguf` file and place it in the `models/` folder

**Streamlit not found**
→ Run using the `.venv` path:
`& "d:/LLM Movie Casting/.venv/Scripts/streamlit.exe" run app.py`