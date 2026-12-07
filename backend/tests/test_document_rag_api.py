


# --------------------------------------------------
# SEARCH API TESTS
# --------------------------------------------------

def test_search_own_document(
    client,
    auth_headers,
    test_documents,
    monkeypatch,
):
    """A user can search their own document."""

    user1_document, _ = test_documents

    mock_results = [
        {
            "chunk_id": 1,
            "content": "The monthly rent must be paid by the 7th.",
            "clause_references": [2],
            "similarity_score": 0.89,
        }
    ]

    monkeypatch.setattr(
        "app.api.document.search_document",
        lambda **kwargs: mock_results,
    )

    response = client.post(
        f"/api/v1/documents/{user1_document.id}/search",
        headers=auth_headers,
        json={
            "query": "When is rent due?",
            "top_k": 3,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["document_id"] == user1_document.id
    assert len(data["results"]) == 1
    assert data["results"][0]["clause_references"] == [2]


def test_search_another_users_document(
    client,
    auth_headers,
    test_documents,
    monkeypatch,
):
    """A user cannot search another user's document."""

    _, user2_document = test_documents

    def search_should_not_run(**kwargs):
        raise AssertionError("Search should not run for unauthorized access")

    monkeypatch.setattr(
        "app.api.document.search_document",
        search_should_not_run,
    )

    response = client.post(
        f"/api/v1/documents/{user2_document.id}/search",
        headers=auth_headers,
        json={
            "query": "What is the rent?",
        },
    )

    assert response.status_code == 404


def test_search_nonexistent_document(client, auth_headers):
    """Searching for a nonexistent document returns 404."""

    response = client.post(
        "/api/v1/documents/99999/search",
        headers=auth_headers,
        json={
            "query": "What is the rent?",
        },
    )

    assert response.status_code == 404


def test_search_missing_faiss_index(
    client,
    auth_headers,
    test_documents,
    monkeypatch,
):
    """A missing FAISS index returns a controlled 404."""

    user1_document, _ = test_documents

    def missing_index(**kwargs):
        raise FileNotFoundError("Index not found")

    monkeypatch.setattr(
        "app.api.document.search_document",
        missing_index,
    )

    response = client.post(
        f"/api/v1/documents/{user1_document.id}/search",
        headers=auth_headers,
        json={
            "query": "What is the rent?",
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document search index not found"


def test_search_requires_authentication(
    client,
    test_documents,
):
    """Searching requires a valid authentication token."""

    user1_document, _ = test_documents

    response = client.post(
        f"/api/v1/documents/{user1_document.id}/search",
        json={
            "query": "What is the rent?",
        },
    )

    assert response.status_code == 401


# --------------------------------------------------
# RAG QUESTION-ANSWERING API TESTS
# --------------------------------------------------

def test_ask_own_document(
    client,
    auth_headers,
    test_documents,
    monkeypatch,
):
    """A user can ask questions about their own document."""

    user1_document, _ = test_documents

    mock_result = {
        "answer": "The agreement states that rent is due by the 7th.",
        "sources": [
            {
                "chunk_id": 1,
                "content": "The monthly rent must be paid by the 7th.",
                "clause_references": [2],
                "similarity_score": 0.89,
            }
        ],
    }

    monkeypatch.setattr(
        "app.api.document.answer_document_question",
        lambda **kwargs: mock_result,
    )

    response = client.post(
        f"/api/v1/documents/{user1_document.id}/ask",
        headers=auth_headers,
        json={
            "question": "When is rent due?",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["document_id"] == user1_document.id
    assert data["question"] == "When is rent due?"
    assert "7th" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["clause_references"] == [2]


def test_ask_another_users_document(
    client,
    auth_headers,
    test_documents,
    monkeypatch,
):
    """A user cannot ask questions about another user's document."""

    _, user2_document = test_documents

    def answer_should_not_run(**kwargs):
        raise AssertionError("RAG should not run for unauthorized access")

    monkeypatch.setattr(
        "app.api.document.answer_document_question",
        answer_should_not_run,
    )

    response = client.post(
        f"/api/v1/documents/{user2_document.id}/ask",
        headers=auth_headers,
        json={
            "question": "What is the rent?",
        },
    )

    assert response.status_code == 404


def test_ask_unprocessed_document(
    client,
    auth_headers,
    test_documents,
    db_session,
    monkeypatch,
):
    """An unprocessed document cannot be queried."""

    user1_document, _ = test_documents

    user1_document.status = "processing"
    db_session.commit()

    def answer_should_not_run(**kwargs):
        raise AssertionError("RAG should not run for unprocessed documents")

    monkeypatch.setattr(
        "app.api.document.answer_document_question",
        answer_should_not_run,
    )

    response = client.post(
        f"/api/v1/documents/{user1_document.id}/ask",
        headers=auth_headers,
        json={
            "question": "What is the rent?",
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Document is not ready for questions"


def test_ask_missing_faiss_index(
    client,
    auth_headers,
    test_documents,
    monkeypatch,
):
    """A missing FAISS index returns a controlled 404."""

    user1_document, _ = test_documents

    def missing_index(**kwargs):
        raise FileNotFoundError("Index not found")

    monkeypatch.setattr(
        "app.api.document.answer_document_question",
        missing_index,
    )

    response = client.post(
        f"/api/v1/documents/{user1_document.id}/ask",
        headers=auth_headers,
        json={
            "question": "What is the rent?",
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document search index not found"


def test_ask_requires_authentication(
    client,
    test_documents,
):
    """Asking questions requires authentication."""

    user1_document, _ = test_documents

    response = client.post(
        f"/api/v1/documents/{user1_document.id}/ask",
        json={
            "question": "What is the rent?",
        },
    )

    assert response.status_code == 401
