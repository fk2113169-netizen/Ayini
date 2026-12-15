# Ayini — Pakistani Constitutional & Penal Law AI Assistant

**Ayini** is an end-to-end AI legal research assistant tailored for the **Constitution of the Islamic Republic of Pakistan (1973)** and **Pakistani Penal Law** (including the Pakistan Penal Code, 1860). It combines a QLoRA fine-tuned **Qwen 2.5 3B Instruct** model with a hybrid **regex + FAISS** Retrieval-Augmented Generation (RAG) proxy and a zero-dependency matte-dark Server-Sent Events (SSE) web interface.

---

## Architecture Overview

```text
┌─────────────────────────────┐
│   index.html / ayini.html   │  Zero-dependency matte-dark SSE UI
│  (Endpoint popover + MD)    │  Hot-swappable tunnel URL via localStorage
└──────────────┬──────────────┘
               │ HTTPS (SSE /v1/chat/completions)
               ▼
┌─────────────────────────────┐
│  Cloudflare Quick Tunnel    │  cloudflared tunnel --url http://127.0.0.1:8000
└──────────────┬──────────────┘
               │ HTTP :8000
               ▼
┌─────────────────────────────┐
│ server/ayini_rag_server.py  │  Python ThreadingHTTPServer hybrid RAG proxy
│  • Regex Article/Sec match  │  Loads ayini_constitution.index + ayini_chunks.json
│  • FAISS all-MiniLM-L6-v2   │  Injects grounded context into system prompt
└──────────────┬──────────────┘
               │ HTTP 127.0.0.1:11434 (OLLAMA_ORIGINS="*")
               ▼
┌─────────────────────────────┐
│       Ollama Runtime        │  Loaded from server/Modelfile
│ Qwen2.5-3B-Instruct.Q4_K_M  │  temperature=0.2, num_ctx=2048
└─────────────────────────────┘
```

### Model & Training Pipeline
- **Base Model**: `Qwen 2.5 3B Instruct`
- **Fine-Tuning**: 4-bit QLoRA using **Unsloth** + Hugging Face **SFTTrainer** for **3 epochs** on curated Pakistani constitutional and penal law instructions (`Dataset.jsonl`) combined with chunked text from the Constitution of Pakistan PDF (`1333523681_951.pdf`).
- **Quantized Artifact**: Merged and quantized into `Qwen2.5-3B-Instruct.Q4_K_M.gguf` (~1.9 GB, stored externally / excluded from Git via `.gitignore`).
- **Vector RAG Index**: The Constitution PDF is parsed by Article boundaries into `ayini_chunks.json` and embedded into a cosine-normalized **384-dimensional `all-MiniLM-L6-v2`** FAISS `IndexFlatIP` index (`ayini_constitution.index`), verified on **Articles 15, 23, and 25**.

---

## Repository Structure

```text
Ayini/
├── index.html                  # Root web entry point (complete dark-mode SSE UI)
├── frontend/
│   └── ayini.html              # Standalone matte-dark SSE streaming legal chat interface
├── scripts/
│   └── build_rag_index.py      # Constitution PDF Article parser + FAISS index builder
├── server/
│   ├── Modelfile               # Ollama model definition (Q4_K_M GGUF + legal prompt)
│   └── ayini_rag_server.py     # Hybrid regex + FAISS ThreadingHTTPServer proxy (port 8000)
├── requirements.txt            # faiss-cpu, sentence-transformers, pypdf
├── .gitignore                  # Excludes *.gguf, *.safetensors, *.bin, *.index, *.log, __pycache__/, .env
└── README.md
```

---

## Setup & Deployment

### 1. Install Python Dependencies
```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Build & Verify the Constitution FAISS Index
Place the Constitution of Pakistan PDF (`1333523681_951.pdf`) in your working directory (or pass `--pdf /path/to/1333523681_951.pdf`) and run:

```bash
python scripts/build_rag_index.py --pdf 1333523681_951.pdf --output-dir rag_store --verify
```

This generates:
- `rag_store/ayini_constitution.index` — 384-dim cosine-normalized FAISS index
- `rag_store/ayini_chunks.json` — Article-level structured chunks
- `--verify` runs retrieval sanity checks on **Articles 15, 23, and 25**.

### 3. Register the Fine-Tuned GGUF Model in Ollama
Place `Qwen2.5-3B-Instruct.Q4_K_M.gguf` inside `server/` (alongside `server/Modelfile`), start Ollama with CORS enabled, and create the `ayini` model:

```bash
# Start Ollama allowing browser/proxy origins
OLLAMA_ORIGINS="*" ollama serve

# In another terminal, build the Ollama model from server/Modelfile
cd server
ollama create ayini -f Modelfile
```

### 4. Start the Hybrid RAG Proxy Server (Port 8000)
From the repository root (or specifying `--rag-dir`):

```bash
python server/ayini_rag_server.py --host 0.0.0.0 --port 8000 --rag-dir rag_store --model ayini
```

Endpoints exposed:
- `GET /health` — Health & loaded Article chunk status
- `GET /v1/models` — Model list
- `POST /v1/chat/completions` — Hybrid regex + FAISS grounded streaming SSE proxy to Ollama (`127.0.0.1:11434`)

### 5. Expose Over HTTPS via Cloudflare Quick Tunnels
```bash
cloudflared tunnel --url http://127.0.0.1:8000
```
Copy the generated `https://*.trycloudflare.com` URL.

### 6. Open the Web Interface
Open `index.html` (or `frontend/ayini.html`) locally in your browser or via GitHub Pages:
1. Click the top-right **Endpoint** button.
2. Paste your Cloudflare Quick Tunnel URL (or keep `http://127.0.0.1:8000` for local use).
3. Click **Save & Test** to verify connectivity via `/health`.
4. Select one of the 4 legal starter cards or ask any Constitutional / PPC question with live SSE token streaming.

---

## Legal Disclaimer

**Ayini** is an experimental AI research and educational tool designed to assist with exploring the Constitution of Pakistan (1973) and Pakistani Penal Law. Its outputs are generated by a language model augmented with retrieved statutory text and **do not constitute formal legal advice, legal representation, or an authoritative interpretation of law**. Always consult a qualified advocate or refer to official Gazette publications and certified court judgments for legal proceedings or professional decisions.
