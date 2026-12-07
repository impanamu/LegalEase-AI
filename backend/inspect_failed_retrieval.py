
import numpy as np
import faiss

from app.db.session import SessionLocal
from app.models.document import Document

from app.services.chunking_baseline import (
    split_text_into_chunks as baseline_chunker
)
from app.services.chunking_service import (
    split_text_into_chunks as clause_aware_chunker
)
from app.services.embedding_service import (
    generate_embedding,
    generate_embeddings
)

QUESTION = "Who is responsible for maintenance expenses?"
DOCUMENT_ID = 3
TOP_K = 3


def inspect_strategy(name, text, chunker):
    chunks = chunker(text, chunk_size=1000, overlap=200)

    embeddings = np.asarray(
        generate_embeddings(chunks),
        dtype=np.float32
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    query_embedding = np.asarray(
        [generate_embedding(QUESTION)],
        dtype=np.float32
    )

    scores, indices = index.search(
        query_embedding,
        min(TOP_K, index.ntotal)
    )

    print(f"\n{'=' * 70}")
    print(name)
    print(f"{'=' * 70}")

    print(f"Total chunks: {len(chunks)}")

    print("\nALL GENERATED CHUNKS")

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i}: {len(chunk)} characters")
        print("-" * 50)
        print(chunk)

    print("\nTOP 3 RETRIEVED CHUNKS")

    for rank, (score, index_id) in enumerate(
        zip(scores[0], indices[0]), start=1
    ):
        if index_id == -1:
            continue

        print(f"\nRank: {rank}")
        print(f"Similarity: {score:.4f}")
        print(f"Chunk index: {index_id}")
        print("-" * 50)
        print(chunks[int(index_id)])


def main():
    db = SessionLocal()

    try:
        document = (
            db.query(Document)
            .filter(Document.id == DOCUMENT_ID)
            .first()
        )

        if document is None or not document.extracted_text:
            raise ValueError("Document not found or text is missing")

        text = " ".join(document.extracted_text.split())

        print(f"Question: {QUESTION}")
        print(f"Document: {document.filename}")

        inspect_strategy(
            "BASELINE: Fixed-size chunking",
            text,
            baseline_chunker
        )

        inspect_strategy(
            "CLAUSE-AWARE CHUNKING",
            text,
            clause_aware_chunker
        )

    finally:
        db.close()


if __name__ == "__main__":
    main()
