


from pathlib import Path

import pytest

from app.models.document import Document


# --------------------------------------------------
# Helper: Mock successful PDF processing
# --------------------------------------------------

def mock_successful_processing(monkeypatch, tmp_path, extracted_text=None):
    if extracted_text is None:
        extracted_text = "This is a sample rental agreement."

    def mock_save_and_extract_pdf(content):
        file_path = tmp_path / "uploaded_test.pdf"
        file_path.write_bytes(content)

        return str(file_path), extracted_text

    monkeypatch.setattr(
        "app.api.document.save_and_extract_pdf",
        mock_save_and_extract_pdf,
    )

    monkeypatch.setattr(
        "app.api.document.create_document_chunks",
        lambda **kwargs: [],
    )

    monkeypatch.setattr(
        "app.api.document.build_document_index",
        lambda **kwargs: None,
    )


# --------------------------------------------------
# 1. Successful PDF Upload
# --------------------------------------------------

def test_upload_valid_pdf(
    client,
    auth_headers,
    monkeypatch,
    tmp_path,
    db_session,
):
    mock_successful_processing(
        monkeypatch,
        tmp_path,
    )

    response = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "agreement.pdf",
                b"%PDF-1.4 sample PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["filename"] == "agreement.pdf"
    assert data["status"] == "processed"
    assert "id" in data
    assert "created_at" in data

    document = db_session.query(Document).filter(
        Document.id == data["id"]
    ).first()

    assert document is not None
    assert document.status == "processed"


# --------------------------------------------------
# 2. Reject Non-PDF Files
# --------------------------------------------------

def test_upload_non_pdf_file(client, auth_headers):
    response = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "agreement.txt",
                b"This is a text file.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are allowed"


# --------------------------------------------------
# 3. Reject Invalid PDF Signature
# --------------------------------------------------

def test_upload_invalid_pdf_signature(client, auth_headers):
    response = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "agreement.pdf",
                b"This is not a valid PDF.",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid PDF file"


# --------------------------------------------------
# 4. Reject Files Larger Than 10 MB
# --------------------------------------------------

def test_upload_oversized_pdf(client, auth_headers):
    oversized_content = (
        b"%PDF-1.4"
        + b"A" * (10 * 1024 * 1024 + 1)
    )

    response = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "large_agreement.pdf",
                oversized_content,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "File size exceeds the 10 MB limit"


# --------------------------------------------------
# 5. Reject PDF With No Extractable Text
# --------------------------------------------------

def test_upload_empty_pdf(
    client,
    auth_headers,
    monkeypatch,
    tmp_path,
    db_session,
):
    mock_successful_processing(
        monkeypatch,
        tmp_path,
        extracted_text="   ",
    )

    response = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "empty.pdf",
                b"%PDF-1.4 sample PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "No extractable text found in this PDF. OCR may be required."
    )

    assert db_session.query(Document).count() == 0

    assert not (tmp_path / "uploaded_test.pdf").exists()


# --------------------------------------------------
# 6. Handle Corrupted PDF
# --------------------------------------------------

def test_upload_corrupted_pdf(
    client,
    auth_headers,
    monkeypatch,
    db_session,
):
    def mock_corrupted_pdf(content):
        raise ValueError("Corrupted PDF")

    monkeypatch.setattr(
        "app.api.document.save_and_extract_pdf",
        mock_corrupted_pdf,
    )

    response = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "corrupted.pdf",
                b"%PDF-1.4 corrupted content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Document processing failed"

    assert db_session.query(Document).count() == 0


# --------------------------------------------------
# 7. Reject Upload Without Authentication
# --------------------------------------------------

def test_upload_without_authentication(client):
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "agreement.pdf",
                b"%PDF-1.4 sample PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 401


# --------------------------------------------------
# 8. Handle Processing Failure
# --------------------------------------------------

def test_upload_processing_failure(
    client,
    auth_headers,
    monkeypatch,
    tmp_path,
    db_session,
):
    def mock_save_and_extract_pdf(content):
        file_path = tmp_path / "failed_upload.pdf"
        file_path.write_bytes(content)

        return str(file_path), "Sample legal agreement text."

    def mock_chunk_failure(**kwargs):
        raise RuntimeError("Chunk generation failed")

    monkeypatch.setattr(
        "app.api.document.save_and_extract_pdf",
        mock_save_and_extract_pdf,
    )

    monkeypatch.setattr(
        "app.api.document.create_document_chunks",
        mock_chunk_failure,
    )

    response = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "agreement.pdf",
                b"%PDF-1.4 sample PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500

    document = db_session.query(Document).first()

    assert document is not None
    assert document.status == "failed"

    assert not (tmp_path / "failed_upload.pdf").exists()
