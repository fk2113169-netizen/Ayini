"""Offline unit tests for Ayini's Article-level ConstitutionParser."""

from __future__ import annotations

import pytest

from ayini.parser import ConstitutionParser

SAMPLE_CONSTITUTION_TEXT = """
PART II — FUNDAMENTAL RIGHTS AND PRINCIPLES OF POLICY

1[10A. Right to fair trial.
For the determination of his civil rights and obligations or in any criminal charge
against him a person shall be entitled to a fair trial and due process.]

15. Freedom of movement, etc.
Every citizen shall have the right to remain in, and, subject to any reasonable
restriction imposed by law in the public interest, enter and move freely throughout
Pakistan and to reside and settle in any part thereof.

23. Provision as to property.
Every citizen shall have the right to acquire, hold and dispose of property in any
part of Pakistan, subject to the Constitution and any reasonable restrictions
imposed by law in the public interest.

25. Equality of citizens.
(1) All citizens are equal before law and are entitled to equal protection of law.
(2) There shall be no discrimination on the basis of sex.
(3) Nothing in this Article shall prevent the State from making any special provision
for the protection of women and children.
"""


def test_parse_text_splits_articles_and_amendment_prefixes() -> None:
    parser = ConstitutionParser(min_chunk_chars=40)
    chunks = parser.parse_text(SAMPLE_CONSTITUTION_TEXT)

    assert [c["article"] for c in chunks] == ["10A", "15", "23", "25"]
    assert chunks[0]["id"] == "article_10a"
    assert chunks[0]["title"] == "Right to fair trial"
    assert "fair trial and due process" in chunks[0]["text"]
    assert chunks[3]["id"] == "article_25"
    assert "equal protection of law" in chunks[3]["text"]


def test_parse_text_prefers_longest_body_on_duplicate_article() -> None:
    duplicated_text = """
25. Equality of citizens.
Short cross-reference note exceeding minimum chunk character threshold here.

25. Equality of citizens.
(1) All citizens are equal before law and are entitled to equal protection of law.
(2) There shall be no discrimination on the basis of sex.
(3) Nothing in this Article shall prevent the State from making any special provision
for the protection of women and children.
"""
    parser = ConstitutionParser(min_chunk_chars=30)
    chunks = parser.parse_text(duplicated_text)

    assert len(chunks) == 1
    assert chunks[0]["article"] == "25"
    assert "protection of women and children" in chunks[0]["text"]


def test_parse_text_raises_when_no_articles_match() -> None:
    parser = ConstitutionParser()
    with pytest.raises(ValueError, match="No Article boundaries matched"):
        parser.parse_text("This text has no constitutional article headers.")
