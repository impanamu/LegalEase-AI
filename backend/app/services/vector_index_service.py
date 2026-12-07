
from pathlib import Path

import faiss
import numpy as np
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.services.embedding_service import generate_embeddings


VECTOR_DIR = (
    Path(__file__).resolve().parents[2]
    / "storage"
    / "faiss"
)


def build_document_index(
    db: Session,
    document_id: int,
) -> str:
    """
    Build and persist a FAISS index for one document.

    FAISS IDs correspond to PostgreSQL chunk IDs.

    Database changes are flushed but not committed.
    The caller controls the database transaction.
    """

    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )

    if not chunks:
        raise ValueError("No chunks found for this document")

    texts = [chunk.content for chunk in chunks]

    embeddings = generate_embeddings(texts)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array")

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Embedding count does not match document chunk count"
        )

    dimension = embeddings.shape[1]

    # Inner product on normalized vectors gives cosine similarity.
    base_index = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIDMap2(base_index)

    chunk_ids = np.asarray(
        [chunk.id for chunk in chunks],
        dtype=np.int64,
    )

    index.add_with_ids(embeddings, chunk_ids)

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    index_path = VECTOR_DIR / f"document_{document_id}.index"
    temp_path = VECTOR_DIR / f"document_{document_id}.index.tmp"

    try:
        # Write the new index to a temporary file first.
        faiss.write_index(index, str(temp_path))

        # Replace the target index after the temporary write succeeds.
        temp_path.replace(index_path)

        # Update FAISS IDs in PostgreSQL.
        for chunk in chunks:
            chunk.faiss_id = chunk.id

        # Flush changes, but let the caller commit.
        db.flush()

    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    return str(index_path)
