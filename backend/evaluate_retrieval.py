
import sys

import faiss
import numpy as np
from app.db.session import SessionLocal
from app.models.document import Document
from app.services.chunking_baseline import split_text_into_chunks as baseline_chunker
from app.services.chunking_service import split_text_into_chunks as clause_aware_chunker
from app.services.embedding_service import generate_embedding, generate_embeddings

QUESTIONS = [
    {
        "question": "Who is responsible for minor repairs?",
        "expected_clauses": [9, 16]
    },
    {
        "question": "What happens if the tenant does not vacate after the agreement expires?",
        "expected_clauses": [16, 17]
    },
    {
        "question": "Can the tenant retain possession if the owner does not refund the security deposit?",
        "expected_clauses": [6]
    },
    {
        "question": "Who is responsible for electricity and water charges?",
        "expected_clauses": [5]
    }
]

CHUNK_SIZE = 1000
OVERLAP = 200
TOP_K = 3


def build_temporary_index(chunks):
    embeddings = generate_embeddings(chunks)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


def search_temporary_index(index, chunks, question):
    query_embedding = generate_embedding(question)
    query_vector = np.asarray(
        [query_embedding],
        dtype=np.float32
    )

    k = min(TOP_K, index.ntotal)
    scores, indices = index.search(query_vector, k)

    results = []

    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index == -1:
            continue

        results.append({
            "content": chunks[int(chunk_index)],
            "score": float(score)
        })

    return results


def evaluate_strategy(name, chunks):
    index = build_temporary_index(chunks)

    total_expected = 0
    total_retrieved = 0

    print(f"\n{'=' * 65}")
    print(name)
    print(f"{'=' * 65}")

    for item in QUESTIONS:
        question = item["question"]
        expected_clauses = item["expected_clauses"]

        results = search_temporary_index(
            index,
            chunks,
            question
        )

        retrieved_text = " ".join(
            result["content"] for result in results
        )

        # Check whether each expected clause appears in the retrieved text.
        found_clauses = [
            clause for clause in expected_clauses
            if clause_pattern_found(retrieved_text, clause)
        ]

        total_expected += len(expected_clauses)
        total_retrieved += len(found_clauses)

        print(f"\nQuestion: {question}")
        print(f"Expected clauses: {expected_clauses}")
        print(f"Retrieved expected clauses: {found_clauses}")
        print(
            f"Result: {len(found_clauses)}/"
            f"{len(expected_clauses)} expected clauses found"
        )

        for rank, result in enumerate(results, start=1):
            print(
                f"  Rank {rank}: "
                f"similarity={result['score']:.4f}"
            )

    recall = (
        total_retrieved / total_expected * 100
        if total_expected else 0
    )

    print(f"\nOverall clause Recall@{TOP_K}: {recall:.2f}%")

    return recall


def clause_pattern_found(text, clause_number):
    import re

    pattern = rf"(?<!\d){clause_number}\.\s+(?=[A-Z])"
    return re.search(pattern, text) is not None


def main(document_id):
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

        print(f"Document: {document.filename}")
        print(f"Baseline chunks: {len(baseline_chunks)}")
        print(f"Clause-aware chunks: {len(clause_aware_chunks)}")

        baseline_recall = evaluate_strategy(
            "BASELINE: Fixed-size chunking",
            baseline_chunks
        )

        clause_aware_recall = evaluate_strategy(
            "NEW: Clause-aware chunking",
            clause_aware_chunks
        )

        print(f"\n{'=' * 65}")
        print("FINAL COMPARISON")
        print(f"{'=' * 65}")
        print(f"Baseline Recall@{TOP_K}: {baseline_recall:.2f}%")
        print(f"Clause-aware Recall@{TOP_K}: {clause_aware_recall:.2f}%")
        print(
            f"Difference: "
            f"{clause_aware_recall - baseline_recall:+.2f} "
            "percentage points"
        )

    finally:
        db.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: uv run python evaluate_retrieval.py <document_id>")
        sys.exit(1)

    try:
        document_id = int(sys.argv[1])

        if document_id <= 0:
            raise ValueError("Document ID must be positive")

        main(document_id)

    except ValueError as exc:
        print(f"Evaluation failed: {exc}")
        sys.exit(1)
