
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    id: int
    filename: str
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentTextResponse(BaseModel):
    id: int
    filename: str
    extracted_text: str | None

    model_config = ConfigDict(from_attributes=True)


class DocumentSearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class DocumentQuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class SourceChunk(BaseModel):
    chunk_id: int
    content: str
    clause_references: list[int] = Field(default_factory=list)
    similarity_score: float


class DocumentAnswerResponse(BaseModel):
    document_id: int
    question: str
    answer: str
    sources: list[SourceChunk]
