
from app.db.session import SessionLocal
from app.services.search_service import search_document

db = SessionLocal()

try:
    results = search_document(
        db=db,
        document_id=2,
        query="Who is responsible for minor repairs?",
        top_k=3
    )

    for result in results:
        print("\n" + "=" * 70)
        print("CHUNK ID:", result["chunk_id"])
        print("SIMILARITY:", result["score"])
        print("-" * 70)
        print(result["content"])

finally:
    db.close()
