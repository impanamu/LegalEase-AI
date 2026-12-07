
from app.db.session import SessionLocal
from app.services.vector_index_service import build_document_index


db = SessionLocal()

try:
    index_path = build_document_index(
        db=db,
        document_id=2,
    )

    db.commit()

    print("FAISS index created successfully!")
    print("Index location:", index_path)

except Exception:
    db.rollback()
    raise

finally:
    db.close()
