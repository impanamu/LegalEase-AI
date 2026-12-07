
from pathlib import Path

import faiss
import numpy as np
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.services.embedding_service import generate_embedding
from app.services.vector_index_service import VECTOR_DIR


def search_document(
    db: Session,
    document_id: int,
    query: str,
    top_k: int = 3
) -> list[dict]:

    index_path = VECTOR_DIR / f"document_{document_id}.index"

    if not index_path.exists():
        raise FileNotFoundError("Document index not found")

    index = faiss.read_index(str(index_path))

    query_embedding = generate_embedding(query)
    query_vector = np.asarray(
        [query_embedding],
        dtype=np.float32
    )

    k = min(top_k, index.ntotal)

    scores, chunk_ids = index.search(query_vector, k)

    results = []

    for score, chunk_id in zip(scores[0], chunk_ids[0]):
        if chunk_id == -1:
            continue

        chunk = (
            db.query(DocumentChunk)
            .filter(
                DocumentChunk.id == int(chunk_id),
                DocumentChunk.document_id == document_id
            )
            .first()
        )

        if chunk:
            results.append({
                "chunk_id": chunk.id,
                "content": chunk.content,
                "score": float(score)
            })

    return results
