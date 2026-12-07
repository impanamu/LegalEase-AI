


def test_documents_require_authentication(client):
    """Unauthenticated users cannot access the document list."""

    response = client.get("/api/v1/documents")

    assert response.status_code == 401


def test_invalid_token_is_rejected(client):
    """Requests with invalid JWT tokens are rejected."""

    response = client.get(
        "/api/v1/documents",
        headers={
            "Authorization": "Bearer invalid.token"
        },
    )

    assert response.status_code == 401


def test_user_can_access_own_document(
    client,
    auth_headers,
    test_documents,
):
    """A user can access their own uploaded document."""

    user1_document, _ = test_documents

    response = client.get(
        f"/api/v1/documents/{user1_document.id}",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == user1_document.id


def test_user_cannot_access_another_users_document(
    client,
    auth_headers,
    test_documents,
):
    """A user cannot access another user's document."""

    _, user2_document = test_documents

    response = client.get(
        f"/api/v1/documents/{user2_document.id}",
        headers=auth_headers,
    )

    assert response.status_code == 404


def test_user_can_only_see_own_documents(
    client,
    auth_headers,
    test_documents,
):
    """The document list contains only the authenticated user's documents."""

    user1_document, user2_document = test_documents

    response = client.get(
        "/api/v1/documents",
        headers=auth_headers,
    )

    assert response.status_code == 200

    documents = response.json()
    document_ids = [document["id"] for document in documents]

    assert user1_document.id in document_ids
    assert user2_document.id not in document_ids
