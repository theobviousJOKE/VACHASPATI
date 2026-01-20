# Vachaspati 🕉️📚

**Vachaspati** is an end-to-end **multi-book Sanskrit research and retrieval system** that performs OCR, Sanskrit→English translation, semantic indexing, and citation-grounded question answering over a personal Sanskrit library.

It is designed for **serious Sanskrit research**, not just chat-style QA.

---

## ✨ Core Capabilities

- 📄 **PDF Ingestion Pipeline** (multi-book)
- 🔍 **Sanskrit OCR** using Tesseract (`san` model)
- 🌐 **Sanskrit → English Translation** via local LLaMA models
- 🧠 **Semantic Embeddings** using LaBSE (cross-lingual)
- 📦 **FAISS Vector Store** with metadata persistence
- 🔗 **LangGraph-based deterministic ingestion workflow**
- 📑 **Auto-generated translated English PDFs**
- ❓ **Citation-aware RAG Question Answering**
- 🗃️ **SQLite-based caching** (OCR + Translation reuse)
- 🖥️ **Streamlit UI** for ingestion & querying

---

## 🧠 System Architecture

```
PDFs
 └── OCR (Tesseract - Sanskrit)
      └── Translation (Local LLaMA)
           └── English PDF Generation
                └── Embedding (LaBSE)
                     └── FAISS Index
                          └── RAG QA (LLaMA)
```

---

## 📂 Project Structure

```
Vachaspati/
│
├── app.py                 # Streamlit UI
├── graph_pipeline.py      # LangGraph ingestion pipeline
├── rag_chain.py           # RAG QA engine
├── engines.py             # OCR, Translation, Embedding engines
├── vector_db.py           # FAISS wrapper
├── database.py            # SQLite cache layer
├── utils.py               # Logging, GPU discipline, PDF export
├── requirements.txt
│
├── MODELS/
│   ├── translation/       # ⬅️ PUT YOUR TRANSLATION MODEL HERE
│   └── QueAndAns/         # ⬅️ PUT YOUR QA MODEL HERE
│
├── translated_output/     # Auto-generated English PDFs
├── logs/
│   └── system.log
└── library.db             # SQLite cache
```

> ⚠️ **IMPORTANT**
>
> put your translational model in `MODELS/translation` and your question and answer model in `MODELS/QueAndAns`

---

## 🚀 Getting Started

### 1️⃣ System Dependencies

Make sure the following are installed **system-wide**:

- **Tesseract OCR** with Sanskrit language pack
- **Poppler** (for `pdf2image`)
- **CUDA + compatible NVIDIA drivers** (recommended)

```bash
sudo apt install tesseract-ocr tesseract-ocr-san poppler-utils
```

---

### 2️⃣ Python Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

### 3️⃣ Model Placement

Download or place your **local models**:

```
MODELS/
├── translation/   # Sanskrit → English model
└── QueAndAns/     # RAG QA model
```

Update model paths inside:
- `engines.py` (TranslationEngine)
- `rag_chain.py` (RAGSystem)

---

### 4️⃣ Run the App

```bash
streamlit run app.py
```

---

## 📚 Usage Flow

1. Upload Sanskrit PDFs via sidebar
2. Click **Process Library**
3. Pipeline executes:
   - OCR → Translation → PDF generation → Indexing
4. Ask cross-book research questions
5. Receive **citation-backed answers**

---

## 🧪 Key Design Choices

- **LangGraph** ensures deterministic ingestion
- **SQLite caching** avoids reprocessing PDFs
- **GPU discipline decorators** prevent VRAM leaks
- **FAISS cosine similarity** with normalized vectors
- **English-only embedding** for semantic clarity

---

## 🔮 Future Extensions

- Sanskrit verse alignment
- Shloka-level retrieval
- Multi-lingual answers
- Scholar-mode prompt tuning
- UI source highlighting

---

## 🧑‍🎓 Intended Audience

- Sanskrit researchers
- Philosophy scholars
- Indology labs
- Digital humanities projects

---

## 📜 License

MIT

---

> _Vachaspati — the voice of wisdom, across texts._

