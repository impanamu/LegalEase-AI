
# -------------------------------
# REGISTRATION TESTS
# -------------------------------

def test_register_user_success(client):
    """A new user can register successfully."""

    response = client.post(
        "/api/v1/users/register",
        json={
            "email": "newuser@example.com",
            "password": "password123",
        },
    )

    assert response.status_code == 201
    assert response.json()["email"] == "newuser@example.com"
    assert "id" in response.json()
    assert "created_at" in response.json()
    assert "hashed_password" not in response.json()


def test_register_duplicate_email(client, test_users):
    """Registration with an existing email is rejected."""

    user1, _ = test_users

    response = client.post(
        "/api/v1/users/register",
        json={
            "email": user1.email,
            "password": "anotherpassword123",
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Email already registered"


def test_register_short_password(client):
    """Passwords shorter than eight characters are rejected."""

    response = client.post(
        "/api/v1/users/register",
        json={
            "email": "shortpass@example.com",
            "password": "12345",
        },
    )

    assert response.status_code == 422


def test_register_missing_password(client):
    """Registration without a password is rejected."""

    response = client.post(
        "/api/v1/users/register",
        json={
            "email": "missingpass@example.com",
        },
    )

    assert response.status_code == 422


# -------------------------------
# JSON LOGIN TESTS
# -------------------------------

def test_login_success(client, test_users):
    """A user can log in with valid credentials."""

    user1, _ = test_users

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": user1.email,
            "password": "password123",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert len(data["access_token"]) > 0


def test_login_wrong_password(client, test_users):
    """Login with an incorrect password is rejected."""

    user1, _ = test_users

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": user1.email,
            "password": "wrongpassword",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid email or password"


def test_login_nonexistent_user(client):
    """Login with an unregistered email is rejected."""

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "unknown@example.com",
            "password": "password123",
        },
    )

    assert response.status_code == 401


# -------------------------------
# SWAGGER OAUTH2 LOGIN TESTS
# -------------------------------

def test_oauth_login_success(client, test_users):
    """Swagger OAuth2 login accepts valid credentials."""

    user1, _ = test_users

    response = client.post(
        "/api/v1/auth/token",
        data={
            "username": user1.email,
            "password": "password123",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "access_token" in data
    assert data["token_type"] == "bearer"


def test_oauth_login_invalid_credentials(client, test_users):
    """Swagger OAuth2 login rejects invalid credentials."""

    user1, _ = test_users

    response = client.post(
        "/api/v1/auth/token",
        data={
            "username": user1.email,
            "password": "wrongpassword",
        },
    )

    assert response.status_code == 401


# -------------------------------
# CURRENT USER TESTS
# -------------------------------

def test_get_current_user_success(client, auth_headers, test_users):
    """An authenticated user can retrieve their profile."""

    user1, _ = test_users

    response = client.get(
        "/api/v1/auth/me",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == user1.id
    assert response.json()["email"] == user1.email
    assert "hashed_password" not in response.json()


def test_get_current_user_without_token(client):
    """The current-user endpoint requires authentication."""

    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401


def test_get_current_user_with_invalid_token(client):
    """The current-user endpoint rejects invalid tokens."""

    response = client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": "Bearer invalid.token"
        },
    )

    assert response.status_code == 401
