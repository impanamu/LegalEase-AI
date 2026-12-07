from fastapi import FastAPI

from app.api.user import router as user_router
from app.api.auth import router as auth_router
from app.api.document import router as document_router

app = FastAPI(
    title="LegalEase AI",
    description="AI-powered Legal Document Simplification Platform",
    version="1.0.0"
)

app.include_router(user_router, prefix="/api/v1")
app.include_router(auth_router, prefix="/api/v1")
app.include_router(document_router, prefix="/api/v1")

@app.get("/")
def root():
    return {"message": "Welcome to LegalEase AI"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}