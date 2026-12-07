
from app.db.session import SessionLocal
from app.models.document import Document
from app.services.document_service import create_document_chunks

db = SessionLocal()

try:
    document = (
        db.query(Document)
        .filter(Document.id == 2)
        .first()
    )

    if not document:
        print("Document not found")
    else:
        chunks = create_document_chunks(
            db,
            document.id,
            document.extracted_text,
        )

        db.commit()

        print("Total chunks saved:", len(chunks))

        for chunk in chunks:
            print(
                f"Chunk index: {chunk.chunk_index}, "
                f"Length: {len(chunk.content)}"
            )

except Exception:
    db.rollback()
    raise

finally:
    db.close()
