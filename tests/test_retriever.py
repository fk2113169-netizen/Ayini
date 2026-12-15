"""Offline unit tests for StatutoryRetriever regex lookup, hybrid ranking, and CLI."""

from __future__ import annotations

import numpy as np

from ayini.cli import build_parser
from ayini.retriever import StatutoryRetriever

TEST_CHUNKS = [
    {
        "id": "article_15",
        "article": "15",
        "title": "Freedom of movement, etc",
        "text": "Article 15 — Freedom of movement, etc\nEvery citizen shall have the right to enter and move freely throughout Pakistan.",
    },
    {
        "id": "article_23",
        "article": "23",
        "title": "Provision as to property",
        "text": "Article 23 — Provision as to property\nEvery citizen shall have the right to acquire, hold and dispose of property.",
    },
    {
        "id": "article_25",
        "article": "25",
        "title": "Equality of citizens",
        "text": "Article 25 — Equality of citizens\nAll citizens are equal before law and are entitled to equal protection of law.",
    },
    {
        "id": "article_10a",
        "article": "10A",
        "title": "Right to fair trial",
        "text": "Article 10A — Right to fair trial\nA person shall be entitled to a fair trial and due process.",
    },
]

# Orthogonal unit embeddings corresponding to TEST_CHUNKS: [15, 23, 25, 10A]
TEST_EMBEDDINGS = np.eye(4, dtype=np.float32)


class _DummyEmbedder:
    """Deterministic keyword-based embedder for offline hybrid ranking tests."""

    def encode(
        self,
        texts: list[str],
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)
            if "movement" in lower or "travel" in lower:
                vec[0] = 0.95
            if "property" in lower or "land" in lower:
                vec[1] = 0.95
            if "equality" in lower or "discrimination" in lower:
                vec[2] = 0.95
            if "trial" in lower or "due process" in lower:
                vec[3] = 0.95
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            vectors.append(vec)
        return np.asarray(vectors, dtype=np.float32)


class _MockFaissIndex:
    """Minimal FAISS-like IndexFlatIP stub for testing index.search integration offline."""

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix

    def search(self, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        sims = self.matrix @ query_vec[0]
        order = np.argsort(-sims)[:k]
        return sims[order].reshape(1, -1), order.reshape(1, -1)


def test_extract_article_numbers_handles_ordinals_and_variants() -> None:
    assert StatutoryRetriever.extract_article_numbers("What does the 25th article say?") == ["25"]
    assert StatutoryRetriever.extract_article_numbers("Read the 1st article and 10A article") == [
        "1",
        "10A",
    ]
    assert StatutoryRetriever.extract_article_numbers("Explain Article 25 and Art. 10A") == [
        "25",
        "10A",
    ]
    assert StatutoryRetriever.extract_article_numbers("Articles 15, 23, and 25") == [
        "15",
        "23",
        "25",
    ]
    assert StatutoryRetriever.extract_article_numbers("Petition under 184(3)") == ["184"]


def test_extract_section_numbers() -> None:
    assert StatutoryRetriever.extract_section_numbers(
        "Compare Section 302 PPC with Sec. 322"
    ) == ["302", "322"]


def test_ordinal_lookup_resolves_25th_article_to_article_25() -> None:
    retriever = StatutoryRetriever(
        rag_dir=None,
        chunks=TEST_CHUNKS,
        embedder=_DummyEmbedder(),
        embeddings=TEST_EMBEDDINGS,
    )
    hits = retriever.retrieve("25th article", top_k=3)

    assert len(hits) == 3
    assert hits[0]["article"] == "25"
    assert hits[0]["id"] == "article_25"
    assert hits[0]["match_type"] == "regex"
    assert hits[0]["score"] == 1.0


def test_hybrid_ranking_prioritizes_regex_then_deduplicated_semantic_hits() -> None:
    retriever = StatutoryRetriever(
        rag_dir=None,
        chunks=TEST_CHUNKS,
        index=_MockFaissIndex(TEST_EMBEDDINGS),
        embedder=_DummyEmbedder(),
    )
    hits = retriever.retrieve("25th article and right to acquire property", top_k=3)

    assert [h["article"] for h in hits] == ["25", "23", "15"]
    assert hits[0]["match_type"] == "regex"
    assert hits[1]["article"] == "23"
    assert hits[1]["match_type"] == "faiss"
    # Ensure Article 25 is never duplicated across regex and semantic stages.
    assert len({h["id"] for h in hits}) == len(hits)


def test_grounded_system_prompt_contains_retrieved_article_and_section() -> None:
    retriever = StatutoryRetriever(
        rag_dir=None,
        chunks=TEST_CHUNKS,
        embedder=_DummyEmbedder(),
        embeddings=TEST_EMBEDDINGS,
    )
    prompt = retriever.build_grounded_system_prompt(
        "Explain the 25th article and Section 302 PPC", top_k=2
    )

    assert "Article 25 — Equality of citizens" in prompt
    assert "[REGEX | score=1.000]" in prompt
    assert "Section 302" in prompt


def test_cli_subcommands_parse_cleanly() -> None:
    cli_parser = build_parser()

    idx_args = cli_parser.parse_args(["index", "--pdf", "const.pdf", "--verify"])
    assert idx_args.command == "index"
    assert idx_args.verify is True

    serve_args = cli_parser.parse_args(["serve", "--port", "8080"])
    assert serve_args.command == "serve"
    assert serve_args.port == 8080

    query_args = cli_parser.parse_args(["query", "25th article", "--top-k", "3", "--json"])
    assert query_args.command == "query"
    assert query_args.question == "25th article"
    assert query_args.top_k == 3
    assert query_args.json is True
