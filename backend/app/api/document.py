
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.document import Document
from app.models.user import User
from app.schemas.document import (
    DocumentAnswerResponse,
    DocumentQuestionRequest,
    DocumentResponse,
    DocumentSearchRequest,
    DocumentTextResponse,
)
from app.services.document_service import (
    create_document_chunks,
    get_user_document,
    get_user_documents,
    save_and_extract_pdf,
)
from app.services.rag_service import answer_document_question
from app.services.search_service import search_document
from app.services.vector_index_service import (
    VECTOR_DIR,
    build_document_index,
)


router = APIRouter(prefix="/documents", tags=["Documents"])

MAX_FILE_SIZE = 10 * 1024 * 1024

CURRENT_USER_DEPENDENCY = Depends(get_current_user)
DB_DEPENDENCY = Depends(get_db)
PDF_FILE_DEPENDENCY = File(...)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = PDF_FILE_DEPENDENCY,
    current_user: User = CURRENT_USER_DEPENDENCY,
    db: Session = DB_DEPENDENCY,
):
    if Path(file.filename or "").suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed",
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit",
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file",
        )

    file_path = None
    document = None

    index_path = None

    try:
        # Step 1: Save PDF and extract text.
        file_path, extracted_text = save_and_extract_pdf(content)

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in this PDF. OCR may be required.",
            )

        # Step 2: Save initial document record.
        document = Document(
            user_id=current_user.id,
            filename=file.filename,
            file_path=file_path,
            extracted_text=extracted_text,
            status="processing",
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        # Step 3: Start a new transaction for processing.
        create_document_chunks(
            db=db,
            document_id=document.id,
            extracted_text=extracted_text,
        )

        # Step 4: Generate embeddings and FAISS index.
        index_path = build_document_index(
            db=db,
            document_id=document.id,
        )

        # Step 5: Mark document as processed.
        document.status = "processed"

        # Commit chunks, FAISS IDs, and status together.
        db.commit()
        db.refresh(document)

        return document

    except HTTPException:
        db.rollback()

        if file_path:
            Path(file_path).unlink(missing_ok=True)

        raise

    except Exception as exc:
        db.rollback()

        # Mark the previously committed document as failed.
        if document is not None:
            try:
                failed_document = (
                    db.query(Document)
                    .filter(Document.id == document.id)
                    .first()
                )

                if failed_document:
                    failed_document.status = "failed"
                    db.commit()

            except SQLAlchemyError:
                db.rollback()

        # Remove the uploaded PDF.
        if file_path:
            Path(file_path).unlink(missing_ok=True)

        # Remove the FAISS index if it was created.
        if document is not None:
            failed_index_path = (
                VECTOR_DIR / f"document_{document.id}.index"
            )
            failed_index_path.unlink(missing_ok=True)

            temp_index_path = (
                VECTOR_DIR / f"document_{document.id}.index.tmp"
            )
            temp_index_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Document processing failed",
        ) from exc

    finally:
        await file.close()


@router.get(
    "/",
    response_model=list[DocumentResponse],
)
def list_documents(
    current_user: User = CURRENT_USER_DEPENDENCY,
    db: Session = DB_DEPENDENCY,
):
    return get_user_documents(
        db=db,
        user_id=current_user.id,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
)
def get_document(
    document_id: int,
    current_user: User = CURRENT_USER_DEPENDENCY,
    db: Session = DB_DEPENDENCY,
):
    document = get_user_document(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    return document


@router.get(
    "/{document_id}/text",
    response_model=DocumentTextResponse,
)
def get_document_text(
    document_id: int,
    current_user: User = CURRENT_USER_DEPENDENCY,
    db: Session = DB_DEPENDENCY,
):
    document = get_user_document(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    return document


@router.post("/{document_id}/search")
def search_document_endpoint(
    document_id: int,
    search_data: DocumentSearchRequest,
    current_user: User = CURRENT_USER_DEPENDENCY,
    db: Session = DB_DEPENDENCY,
):
    document = get_user_document(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    try:
        results = search_document(
            db=db,
            document_id=document_id,
            query=search_data.query,
            top_k=search_data.top_k,
        )

        return {
            "document_id": document_id,
            "query": search_data.query,
            "results": results,
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Document search index not found",
        )


@router.post(
    "/{document_id}/ask",
    response_model=DocumentAnswerResponse,
)
def ask_document_question(
    document_id: int,
    request: DocumentQuestionRequest,
    current_user: User = CURRENT_USER_DEPENDENCY,
    db: Session = DB_DEPENDENCY,
):
    document = get_user_document(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    if document.status != "processed":
        raise HTTPException(
            status_code=409,
            detail="Document is not ready for questions",
        )

    try:
        result = answer_document_question(
            db=db,
            document_id=document_id,
            question=request.question,
        )

        return {
            "document_id": document_id,
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"],
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Document search index not found",
        )

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Unable to generate an answer. Please try again.",
        )
