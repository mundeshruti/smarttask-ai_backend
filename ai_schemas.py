from typing import Literal

from pydantic import BaseModel, Field

from doc_schemas import SourceChunk


class ImproveDescriptionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    notes: str = Field(default="", max_length=2000)


class ImproveDescriptionResponse(BaseModel):
    description: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


class ChatResponse(BaseModel):
    answer: str
    task_ids: list[int]
    # Document chunks given to the model; `cited` = used in the answer.
    sources: list[SourceChunk] = []


class TaskStats(BaseModel):
    total: int
    pending: int
    completed: int
    overdue: int
    due_today: int
    due_this_week: int
    high_priority_pending: int


class SummaryResponse(BaseModel):
    summary: str
    stats: TaskStats
    task_ids: list[int]


class PrioritizeResponse(BaseModel):
    plan: str
    task_ids: list[int]


class AIHealthResponse(BaseModel):
    ollama_running: bool
    model: str
    model_installed: bool
