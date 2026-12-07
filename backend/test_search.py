from app.db.session import SessionLocal
from app.services.search_service import search_document

db = SessionLocal()

try:
    results = search_document(
        db=db,
        document_id=2,
        query="What are the conditions for ending this agreement?",
        top_k=3
    )

    for result in results:
        print("\nChunk ID:", result["chunk_id"])
        print("Similarity:", round(result["score"], 4))
        print("Content:", result["content"][:300])

finally:
    db.close()