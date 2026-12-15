#!/usr/bin/env python3
"""Build a cosine-normalized FAISS index and Article chunk store from the Constitution of Pakistan PDF."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"

# Matches Article headings such as "15. Freedom of movement, etc.", "1[10A. Right to fair trial.]",
# or "Article 25. Equality of citizens."
ARTICLE_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\[)?(?:Article\s+)?(\d{1,3}[A-Z]{0,2})\.\s+([A-Z][^\n]{2,140})",
    re.MULTILINE,
)

# Detects Table of Contents dot-leader lines like "15. Freedom of movement ...... 9"
TOC_LINE_RE = re.compile(r"(?:\.{4,}|…{2,})\s*\d+\s*$")


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract and lightly normalize text from all pages of the Constitution PDF."""
    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        # Drop isolated page header/footer numbers while preserving Article numbering.
        cleaned_lines = []
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if re.fullmatch(r"\d{1,3}", stripped):
                continue
            if TOC_LINE_RE.search(stripped):
                continue
            cleaned_lines.append(stripped)
        if cleaned_lines:
            pages.append("\n".join(cleaned_lines))
    return "\n".join(pages)


def parse_articles(full_text: str) -> list[dict[str, str]]:
    """Split extracted Constitution text into deduplicated Article-level chunks."""
    matches = list(ARTICLE_HEADER_RE.finditer(full_text))
    if not matches:
        raise ValueError(
            "No Article boundaries matched in PDF text. Verify the PDF contains extractable text."
        )

    articles_by_num: dict[str, dict[str, str]] = {}
    ordered_keys: list[str] = []

    for idx, match in enumerate(matches):
        article_num = match.group(1).strip()
        raw_title = match.group(2).strip().rstrip(".")
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
        body = full_text[start:end].strip()

        # Skip short TOC stubs or footnote fragments; keep substantial Article text.
        if len(body) < 60:
            continue

        # Normalize whitespace inside the chunk while keeping readable paragraphs.
        body = re.sub(r"[ \t]+", " ", body)
        body = re.sub(r"\n{3,}", "\n\n", body)

        formatted_text = f"Article {article_num} — {raw_title}\n{body}"
        key = article_num.upper()

        # Keep the longest body if an Article number appears in both preamble/notes and main text.
        existing = articles_by_num.get(key)
        if existing is None:
            articles_by_num[key] = {
                "id": f"article_{key.lower()}",
                "article": key,
                "title": raw_title,
                "text": formatted_text,
            }
            ordered_keys.append(key)
        elif len(formatted_text) > len(existing["text"]):
            existing["title"] = raw_title
            existing["text"] = formatted_text

    return [articles_by_num[k] for k in ordered_keys]


def build_index(
    pdf_path: Path,
    output_dir: Path,
    model_name: str = DEFAULT_EMBED_MODEL,
) -> tuple[faiss.Index, list[dict[str, str]], SentenceTransformer]:
    """Parse PDF, generate 384-dim normalized embeddings, and write FAISS index + JSON chunks."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Constitution PDF not found at: {pdf_path}")

    print(f"[1/4] Reading PDF: {pdf_path}")
    full_text = extract_pdf_text(pdf_path)

    print("[2/4] Splitting into Article-level chunks...")
    chunks = parse_articles(full_text)
    if not chunks:
        raise RuntimeError("Parsed 0 Article chunks from the PDF.")
    print(f"      Extracted {len(chunks)} Article chunks.")

    print(f"[3/4] Encoding chunks with {model_name}...")
    model = SentenceTransformer(model_name)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Cosine similarity via inner product on L2-normalized vectors.
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "ayini_constitution.index"
    chunks_path = output_dir / "ayini_chunks.json"

    print(f"[4/4] Writing FAISS index ({dim}-dim, {index.ntotal} vectors) -> {index_path}")
    faiss.write_index(index, str(index_path))

    with chunks_path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"      Saved chunk metadata -> {chunks_path}")

    return index, chunks, model


def verify_index(
    index: faiss.Index,
    chunks: list[dict[str, str]],
    model: SentenceTransformer,
    top_k: int = 3,
) -> None:
    """Verify retrieval quality on Articles 15, 23, and 25."""
    test_queries = [
        ("15", "Freedom of movement throughout Pakistan"),
        ("23", "Right to acquire, hold and dispose of property"),
        ("25", "Equality of citizens before law and no discrimination on basis of sex"),
    ]
    print("\n[Verification] Running semantic checks on Articles 15, 23, and 25:")
    for expected_art, query in test_queries:
        q_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype=np.float32)
        scores, indices = index.search(q_vec, top_k)
        hits = [
            f"Article {chunks[i]['article']} ({scores[0][rank]:.3f})"
            for rank, i in enumerate(indices[0])
            if 0 <= i < len(chunks)
        ]
        matched = any(
            0 <= i < len(chunks) and chunks[i]["article"].upper() == expected_art
            for i in indices[0]
        )
        status = "PASS" if matched else "WARN"
        print(f"  [{status}] Expected Art. {expected_art} | Query: '{query}' -> {', '.join(hits)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Ayini's Article-level FAISS index from the Constitution of Pakistan PDF."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("1333523681_951.pdf"),
        help="Path to the Constitution of Pakistan PDF (default: 1333523681_951.pdf)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("rag_store"),
        help="Directory to write ayini_constitution.index and ayini_chunks.json (default: rag_store)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help=f"SentenceTransformer embedding model (default: {DEFAULT_EMBED_MODEL})",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-build verification queries on Articles 15, 23, and 25",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    index, chunks, model = build_index(args.pdf, args.output_dir, args.model)
    if args.verify:
        verify_index(index, chunks, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
