
from pathlib import Path
from uuid import uuid4

import pymupdf
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.chunking_service import split_text_into_chunks


UPLOAD_DIR = Path(__file__).resolve().parents[2] / "storage" / "uploads"


def save_and_extract_pdf(content: bytes) -> tuple[str, str]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{uuid4().hex}.pdf"
    file_path = UPLOAD_DIR / filename

    file_path.write_bytes(content)

    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            extracted_text = "\n".join(
                page.get_text("text") for page in pdf
            )

        relative_path = f"storage/uploads/{filename}"

        return relative_path, extracted_text

    except Exception:
        file_path.unlink(missing_ok=True)
        raise


def get_user_documents(db: Session, user_id: int):
    return (
        db.query(Document)
        .filter(Document.user_id == user_id)
        .order_by(Document.created_at.desc())
        .all()
    )


def get_user_document(
    db: Session,
    document_id: int,
    user_id: int,
) -> Document | None:
    return (
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.user_id == user_id,
        )
        .first()
    )


def create_document_chunks(
    db: Session,
    document_id: int,
    extracted_text: str,
) -> list[DocumentChunk]:
    """
    Replace document chunks within the caller's transaction.

    This function flushes changes but does not commit.
    The calling workflow controls the transaction.
    """

    chunks = split_text_into_chunks(extracted_text)

    db.query(DocumentChunk).filter(
        DocumentChunk.document_id == document_id
    ).delete(synchronize_session=False)

    document_chunks = [
        DocumentChunk(
            document_id=document_id,
            chunk_index=index,
            content=chunk,
            page_number=None,
        )
        for index, chunk in enumerate(chunks)
    ]

    db.add_all(document_chunks)

    # Generate database IDs without committing.
    db.flush()

    return document_chunks
