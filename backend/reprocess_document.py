
import shutil
import sys
from pathlib import Path

import faiss
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import SessionLocal
from app.models.document import Document
from app.services.document_service import create_document_chunks
from app.services.vector_index_service import (
    build_document_index,
    VECTOR_DIR,
)


def reprocess_document(document_id: int) -> None:
    db = SessionLocal()

    index_path = VECTOR_DIR / f"document_{document_id}.index"
    backup_path = VECTOR_DIR / f"document_{document_id}.index.backup"

    try:
        # Step 1: Lock and retrieve the document.
        document = (
            db.query(Document)
            .filter(Document.id == document_id)
            .with_for_update()
            .first()
        )

        if document is None:
            raise ValueError(
                f"Document {document_id} does not exist."
            )

        if document.status != "processed":
            raise ValueError(
                f"Document {document_id} is not processed. "
                f"Current status: {document.status}"
            )

        if not document.extracted_text:
            raise ValueError(
                f"Document {document_id} has no extracted text."
            )

        print(f"\nReprocessing document {document_id}")
        print(f"Filename: {document.filename}")

        # Step 2: Verify the old index exists.
        if not index_path.exists():
            raise FileNotFoundError(
                f"Existing FAISS index not found: {index_path}"
            )

        VECTOR_DIR.mkdir(parents=True, exist_ok=True)

        # Step 3: Back up the existing index.
        shutil.copy2(index_path, backup_path)

        print("Existing FAISS index backed up.")

        # Step 4: Replace chunks inside the current transaction.
        chunks = create_document_chunks(
            db=db,
            document_id=document_id,
            extracted_text=document.extracted_text,
        )

        if not chunks:
            raise ValueError("Chunking produced no chunks.")

        print(f"Generated {len(chunks)} new chunks.")

        # Step 5: Build the replacement index.
        new_index_path = build_document_index(
            db=db,
            document_id=document_id,
        )

        print(f"New FAISS index created: {new_index_path}")

        # Step 6: Verify the newly generated index.
        new_index = faiss.read_index(new_index_path)

        saved_chunk_count = len(chunks)
        indexed_vector_count = new_index.ntotal

        if saved_chunk_count != indexed_vector_count:
            raise RuntimeError(
                "Chunk count and FAISS vector count do not match. "
                f"Chunks: {saved_chunk_count}, "
                f"Vectors: {indexed_vector_count}"
            )

        # Step 7: Commit all database changes together.
        db.commit()

        # Step 8: Remove backup after successful commit.
        backup_path.unlink(missing_ok=True)

        print("\nReprocessing completed successfully.")
        print(f"Document ID: {document_id}")
        print(f"New chunks: {saved_chunk_count}")
        print(f"FAISS vectors: {indexed_vector_count}")

    except Exception as exc:
        print(f"\nReprocessing failed: {exc}")

        db.rollback()

        # Restore the old index if a backup exists.
        if backup_path.exists():
            shutil.copy2(backup_path, index_path)
            backup_path.unlink(missing_ok=True)

            print("Previous FAISS index restored.")

        raise

    finally:
        db.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Usage: uv run python reprocess_document.py <document_id>"
        )
        sys.exit(1)

    try:
        document_id = int(sys.argv[1])

        if document_id <= 0:
            raise ValueError("Document ID must be positive.")

        reprocess_document(document_id)

    except (
        ValueError,
        SQLAlchemyError,
        FileNotFoundError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}")
        sys.exit(1)
