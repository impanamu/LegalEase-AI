
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.db.base import Base
from app.db.session import get_db
from app.core.token import create_access_token
from app.core.security import hash_password
from app.models.user import User
from app.models.document import Document


TEST_DATABASE_URL = "sqlite://"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine,
)


@pytest.fixture
def db_session():
    Base.metadata.create_all(bind=test_engine)

    db = TestingSessionLocal()

    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def test_users(db_session):
    user1 = User(
        email="user1@example.com",
        hashed_password=hash_password("password123"),
    )

    user2 = User(
        email="user2@example.com",
        hashed_password=hash_password("password123"),
    )

    db_session.add_all([user1, user2])
    db_session.commit()

    db_session.refresh(user1)
    db_session.refresh(user2)

    return user1, user2


@pytest.fixture
def test_documents(db_session, test_users):
    user1, user2 = test_users

    document1 = Document(
        user_id=user1.id,
        filename="user1_agreement.pdf",
        file_path="storage/uploads/user1_agreement.pdf",
        extracted_text="User 1 rental agreement.",
        status="processed",
    )

    document2 = Document(
        user_id=user2.id,
        filename="user2_agreement.pdf",
        file_path="storage/uploads/user2_agreement.pdf",
        extracted_text="User 2 rental agreement.",
        status="processed",
    )

    db_session.add_all([document1, document2])
    db_session.commit()

    db_session.refresh(document1)
    db_session.refresh(document2)

    return document1, document2


@pytest.fixture
def client(db_session):
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def auth_headers(test_users):
    user1, _ = test_users
    token = create_access_token(user_id=user1.id)

    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def second_user_headers(test_users):
    _, user2 = test_users
    token = create_access_token(user_id=user2.id)

    return {"Authorization": f"Bearer {token}"}
