# Ayini — Pakistani Constitutional & Penal Law AI & Statutory RAG Toolkit

[![CI](https://github.com/fk2113169-netizen/Ayini/actions/workflows/ci.yml/badge.svg)](https://github.com/fk2113169-netizen/Ayini/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

**Ayini** is a modular, open-source Python library, CLI toolkit, and hybrid RAG inference server for the **Constitution of the Islamic Republic of Pakistan (1973)** and **Pakistani Penal Law** (including the Pakistan Penal Code, 1860). Built for civic-tech and legal-AI developers, Ayini pairs Article-level statutory parsing and hybrid **regex + cosine-normalized FAISS** retrieval with an OpenAI-compatible Server-Sent Events (SSE) proxy and a zero-dependency matte-dark web UI.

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
│     ayini.server (CLI /     │  ThreadingHTTPServer OpenAI-compatible proxy
│  server/ayini_rag_server.py)│  Uses ayini.retriever.StatutoryRetriever:
│                             │   1) Regex Article/ordinal/Section match
│                             │   2) Cosine-normalized 384-dim FAISS search
└──────────────┬──────────────┘
               │ HTTP 127.0.0.1:11434 (OLLAMA_ORIGINS="*")
               ▼
┌─────────────────────────────┐
│       Ollama Runtime        │  Loaded from server/Modelfile
│ Qwen2.5-3B-Instruct.Q4_K_M  │  temperature=0.2, num_ctx=2048
└─────────────────────────────┘
```

### Fine-Tuning & Vector Index Pipeline
- **Fine-Tuned Model**: `Qwen 2.5 3B Instruct` fine-tuned via 4-bit QLoRA (**Unsloth** + Hugging Face **SFTTrainer**, 3 epochs) on Pakistani constitutional & penal law (`Dataset.jsonl` + chunked Constitution PDF `1333523681_951.pdf`), merged and quantized to `Qwen2.5-3B-Instruct.Q4_K_M.gguf` (~1.9 GB).
- **Statutory Vector Index**: `ConstitutionParser` splits the Constitution PDF by Article boundaries (`ayini_chunks.json`) and embeds them into a 384-dim cosine-normalized `all-MiniLM-L6-v2` FAISS `IndexFlatIP` index (`ayini_constitution.index`), verified on **Articles 15, 23, and 25**.

---

## Installation

Install Ayini in editable mode from source (or with dev tools for testing and linting):

```bash
git clone https://github.com/fk2113169-netizen/Ayini.git
cd Ayini

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e .
# Or include pytest + ruff:
pip install -e ".[dev]"
```

---

## Python SDK Usage

Import `ConstitutionParser` and `StatutoryRetriever` directly in your own civic-tech or legal-AI pipelines:

```python
from ayini import ConstitutionParser, StatutoryRetriever

# 1. Parse the Constitution PDF into Article-level chunks and build a FAISS index
parser = ConstitutionParser(embed_model="all-MiniLM-L6-v2")
parser.build_index("1333523681_951.pdf", output_dir="rag_store", verify=True)

# 2. Query with hybrid regex (Article/ordinal/Section) + FAISS semantic retrieval
retriever = StatutoryRetriever(rag_dir="rag_store")
hits = retriever.retrieve("Explain the 25th article and property rights", top_k=4)

for hit in hits:
    print(f"Article {hit['article']} ({hit['match_type']}, score={hit['score']:.3f})")
    print(hit["text"][:200], "\n")

# 3. Build a grounded system prompt for any OpenAI-compatible LLM
system_prompt = retriever.build_grounded_system_prompt(
    "What does Article 25 guarantee?", top_k=4
)
```

---

## CLI Toolkit (`ayini`)

Installing the package exposes the `ayini` console command:

### 1. Build & Verify Statutory Index (`ayini index`)
```bash
ayini index --pdf 1333523681_951.pdf --output-dir rag_store --verify
```

### 2. Query Hybrid Retrieval (`ayini query`)
```bash
# Retrieve top matching Articles directly from the terminal
ayini query "What does the 25th article say?" --rag-dir rag_store --top-k 3

# JSON output for downstream scripts
ayini query "Articles 15 and 23" --rag-dir rag_store --json

# Retrieve + generate a grounded answer via local Ollama
ayini query "Compare Section 302 and Section 322 PPC" --rag-dir rag_store --llm
```

### 3. Start the OpenAI-Compatible SSE Proxy (`ayini serve`)
First register the GGUF model in Ollama:
```bash
OLLAMA_ORIGINS="*" ollama serve
cd server && ollama create ayini -f Modelfile
```
Then launch the proxy on port `8000`:
```bash
ayini serve --host 0.0.0.0 --port 8000 --rag-dir rag_store --model ayini
```
*(Legacy standalone wrappers `python scripts/build_rag_index.py` and `python server/ayini_rag_server.py` remain fully supported.)*

### 4. Expose via Cloudflare Quick Tunnels & Open the Web UI
```bash
cloudflared tunnel --url http://127.0.0.1:8000
```
Open `index.html` (or `frontend/ayini.html`) in any browser, click **Endpoint** in the top-right header, paste your `https://*.trycloudflare.com` URL (or `http://127.0.0.1:8000`), and click **Save & Test**.

---

## Repository Structure

```text
Ayini/
├── src/ayini/
│   ├── __init__.py             # Public exports (ConstitutionParser, StatutoryRetriever, run_server)
│   ├── parser.py               # Article-level statutory PDF parser + FAISS index builder
│   ├── retriever.py            # Hybrid regex (Article/ordinal/Section) + FAISS semantic search
│   ├── server.py               # ThreadingHTTPServer OpenAI-compatible SSE streaming proxy
│   └── cli.py                  # `ayini index`, `ayini serve`, `ayini query` CLI entry points
├── scripts/
│   └── build_rag_index.py      # Backwards-compatible CLI wrapper for ConstitutionParser
├── server/
│   ├── Modelfile               # Ollama model definition (Q4_K_M GGUF + legal system prompt)
│   └── ayini_rag_server.py     # Backwards-compatible CLI wrapper for AyiniProxyServer
├── frontend/
│   └── ayini.html              # Matte-dark SSE streaming legal chat interface
├── index.html                  # Root web entry point (for GitHub Pages / static hosting)
├── tests/
│   ├── test_parser.py          # Offline Article boundary & deduplication unit tests
│   └── test_retriever.py       # Offline ordinal regex ("25th article"), hybrid ranking & CLI tests
├── .github/
│   ├── workflows/ci.yml        # GitHub Actions CI running ruff + pytest
│   └── ISSUE_TEMPLATE/         # Bug report & feature request templates
├── pyproject.toml              # Packaging, `ayini` script entry point, pytest & ruff config
├── requirements.txt            # Core runtime dependencies
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── LICENSE                     # MIT License
└── README.md
```

---

## Testing & Linting

```bash
ruff check .
pytest
```

---

## Open-Source Roadmap

- [ ] **Pakistan Penal Code (PPC) & CrPC Article/Section Chunking**: Extend `ConstitutionParser` into a generic `StatutoryCodeParser` for Chapter/Section-level indexing of PPC, CrPC, CPC, and Qanun-e-Shahadat Order (1984).
- [ ] **Urdu & Bilingual Statutory Retrieval**: Add Urdu-English cross-lingual embedding support and RTL rendering options in `frontend/ayini.html`.
- [ ] **Citation Verification & Case-Law Linking**: Highlight exact retrieved Article clauses inline in the UI alongside Supreme Court / High Court precedent metadata.
- [ ] **Evaluation Benchmark**: Publish an open evaluation suite for Pakistani Constitutional & Penal Law RAG recall and citation faithfulness.

---

## Legal Disclaimer

**Ayini** is an open-source AI research and educational tool for exploring Pakistani Constitutional and Penal Law. Outputs are generated by a language model augmented with retrieved statutory text and **do not constitute formal legal advice, legal representation, or an authoritative interpretation of law**. Always consult a qualified advocate or official Gazette publications for legal proceedings.
