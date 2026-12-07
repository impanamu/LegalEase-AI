
import sys
import re
from statistics import mean

from app.db.session import SessionLocal
from app.models.document import Document

from app.services.chunking_baseline import (
    split_text_into_chunks as baseline_chunker
)
from app.services.chunking_service import (
    split_text_into_chunks as clause_aware_chunker
)


CLAUSE_PATTERN = re.compile(
    r"(?<!\d)(?<!\S)\d{1,2}\.\s+(?=[A-Z])"
)

CHUNK_SIZE = 1000
OVERLAP = 200


def get_clause_sections(text: str) -> list[str]:
    matches = list(CLAUSE_PATTERN.finditer(text))
    sections = []

    for index, match in enumerate(matches):
        start = match.start()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(text)

        section = text[start:end].strip()

        if section:
            sections.append(section)

    return sections


def evaluate_strategy(name: str, chunks: list[str], sections: list[str]):
    eligible_sections = [
        section for section in sections
        if len(section) <= CHUNK_SIZE
    ]

    preserved = sum(
        1 for section in eligible_sections
        if any(section in chunk for chunk in chunks)
    )

    split_or_missing = len(eligible_sections) - preserved

    lengths = [len(chunk) for chunk in chunks]

    print(f"\n{'=' * 50}")
    print(name)
    print(f"{'=' * 50}")

    print(f"Total chunks: {len(chunks)}")
    print(
        f"Average chunk length: "
        f"{mean(lengths):.2f}" if lengths else
        "Average chunk length: 0"
    )
    print(f"Minimum chunk length: {min(lengths) if lengths else 0}")
    print(f"Maximum chunk length: {max(lengths) if lengths else 0}")

    print(f"Total detected clauses: {len(sections)}")
    print(f"Clauses eligible to remain intact: {len(eligible_sections)}")
    print(f"Complete clauses preserved: {preserved}")
    print(f"Split or missing eligible clauses: {split_or_missing}")

    preservation_rate = (
        preserved / len(eligible_sections) * 100
        if eligible_sections else 0
    )

    print(f"Clause preservation rate: {preservation_rate:.2f}%")


def main(document_id: int):
    db = SessionLocal()

    try:
        document = (
            db.query(Document)
            .filter(Document.id == document_id)
            .first()
        )

        if document is None:
            raise ValueError(f"Document {document_id} not found")

        if not document.extracted_text:
            raise ValueError("Document has no extracted text")

        text = " ".join(document.extracted_text.split())

        sections = get_clause_sections(text)

        baseline_chunks = baseline_chunker(
            text,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP
        )

        clause_aware_chunks = clause_aware_chunker(
            text,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP
        )

        print(f"Document ID: {document_id}")
        print(f"Filename: {document.filename}")
        print(f"Extracted text length: {len(text)} characters")

        evaluate_strategy(
            "BASELINE: Fixed-size chunking",
            baseline_chunks,
            sections
        )

        evaluate_strategy(
            "NEW: Clause-aware chunking",
            clause_aware_chunks,
            sections
        )

    finally:
        db.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: uv run python evaluate_chunking.py <document_id>")
        sys.exit(1)

    try:
        document_id = int(sys.argv[1])

        if document_id <= 0:
            raise ValueError("Document ID must be positive")

        main(document_id)

    except Exception as exc:
        print(f"Evaluation failed: {exc}")
        sys.exit(1)
