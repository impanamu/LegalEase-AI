
import time

import pytest

from app.core.token import create_access_token, verify_access_token


def test_create_and_verify_access_token():
    token = create_access_token(user_id=1)

    assert isinstance(token, str)
    assert verify_access_token(token) == 1


def test_verify_invalid_token():
    assert verify_access_token("invalid.token.value") is None


def test_verify_empty_token():
    assert verify_access_token("") is None


def test_verify_expired_token():
    from datetime import UTC, datetime, timedelta

    import jwt

    from app.core.config import settings

    expired_payload = {
        "sub": "1",
        "exp": datetime.now(UTC) - timedelta(minutes=1),
    }

    expired_token = jwt.encode(
        expired_payload,
        settings.SECRET_KEY,
        algorithm="HS256",
    )

    assert verify_access_token(expired_token) is None


def test_verify_token_without_subject():
    import jwt

    from app.core.config import settings

    payload = {
        "exp": int(time.time()) + 300,
    }

    token = jwt.encode(
        payload,
        settings.SECRET_KEY,
        algorithm="HS256",
    )

    assert verify_access_token(token) is None
