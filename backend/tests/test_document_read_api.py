


# --------------------------------------------------
# GET DOCUMENT METADATA
# --------------------------------------------------

def test_get_own_document(
    client,
    auth_headers,
    test_documents,
):
    """A user can retrieve their own document metadata."""

    user1_document, _ = test_documents

    response = client.get(
        f"/api/v1/documents/{user1_document.id}",
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == user1_document.id
    assert data["filename"] == "user1_agreement.pdf"
    assert data["status"] == "processed"


def test_get_another_users_document(
    client,
    auth_headers,
    test_documents,
):
    """A user cannot retrieve another user's document metadata."""

    _, user2_document = test_documents

    response = client.get(
        f"/api/v1/documents/{user2_document.id}",
        headers=auth_headers,
    )

    assert response.status_code == 404


def test_get_nonexistent_document(client, auth_headers):
    """A nonexistent document returns 404."""

    response = client.get(
        "/api/v1/documents/99999",
        headers=auth_headers,
    )

    assert response.status_code == 404


# --------------------------------------------------
# GET EXTRACTED DOCUMENT TEXT
# --------------------------------------------------

def test_get_own_document_text(
    client,
    auth_headers,
    test_documents,
):
    """A user can retrieve extracted text from their own document."""

    user1_document, _ = test_documents

    response = client.get(
        f"/api/v1/documents/{user1_document.id}/text",
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == user1_document.id
    assert data["filename"] == "user1_agreement.pdf"
    assert data["extracted_text"] == "User 1 rental agreement."


def test_get_another_users_document_text(
    client,
    auth_headers,
    test_documents,
):
    """A user cannot read another user's extracted document text."""

    _, user2_document = test_documents

    response = client.get(
        f"/api/v1/documents/{user2_document.id}/text",
        headers=auth_headers,
    )

    assert response.status_code == 404


def test_get_document_text_without_authentication(
    client,
    test_documents,
):
    """Extracted document text requires authentication."""

    user1_document, _ = test_documents

    response = client.get(
        f"/api/v1/documents/{user1_document.id}/text",
    )

    assert response.status_code == 401


def test_get_document_without_authentication(
    client,
    test_documents,
):
    """Document metadata requires authentication."""

    user1_document, _ = test_documents

    response = client.get(
        f"/api/v1/documents/{user1_document.id}",
    )

    assert response.status_code == 401
