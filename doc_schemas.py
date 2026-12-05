from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    id: int
    title: str
    source_type: str
    filename: str | None
    char_count: int
    chunk_count: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Limit the search to these documents; empty = search all documents.
    document_ids: list[int] = Field(default_factory=list)
    history: list[DocChatMessage] = Field(default_factory=list, max_length=20)


class SourceChunk(BaseModel):
    number: int
    cited: bool
    document_id: int
    document_title: str
    chunk_index: int
    page: int | None
    score: float
    content: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
