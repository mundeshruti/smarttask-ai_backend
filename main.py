import logging
from contextlib import asynccontextmanager

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

import ai_service
import llm
import rag_service
from database import Base, engine, get_db
from doc_schemas import (
    AskRequest,
    AskResponse,
    DocumentResponse,
)
from models import Document, DocumentChunk, Task
from rag_service import DocumentError
from schemas import TaskCreate, TaskUpdate, TaskResponse
from ai_schemas import (
    AIHealthResponse,
    ChatRequest,
    ChatResponse,
    ImproveDescriptionRequest,
    ImproveDescriptionResponse,
    PrioritizeResponse,
    SummaryResponse,
)
from llm import LLMUnavailableError


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="SmartTask AI API",
    description="Task management API for SmartTask AI",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "SmartTask AI API is running"}


# Get all tasks
@app.get("/tasks", response_model=list[TaskResponse])
def get_tasks(db: Session = Depends(get_db)):
    return db.query(Task).order_by(Task.id.desc()).all()


# Create a task
@app.post("/tasks", response_model=TaskResponse, status_code=201)
def create_task(data: TaskCreate, db: Session = Depends(get_db)):
    task = Task(**data.model_dump())
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


@app.put("/tasks/{task_id}", response_model=TaskResponse)
def update_task(
    task_id: int,
    task_data: TaskUpdate,
    db: Session = Depends(get_db),
):
    task = db.query(Task).filter(Task.id == task_id).first()

    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")

    updates = task_data.model_dump(exclude_unset=True)

    for field, value in updates.items():
        setattr(task, field, value)

    db.commit()
    db.refresh(task)

    return task

# Delete a task
@app.delete("/tasks/{task_id}", status_code=204)
def delete_task(task_id: int, db: Session = Depends(get_db)):
    task = db.get(Task, task_id)

    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")

    db.delete(task)
    db.commit()
    return Response(status_code=204)


# ---------------------------------------------------------------------------
# AI endpoints (local LLM via Ollama)
# ---------------------------------------------------------------------------

@app.exception_handler(LLMUnavailableError)
async def llm_unavailable_handler(request: Request, exc: LLMUnavailableError):
    logger.warning("Local LLM unavailable: %s", exc)
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/ai/health", response_model=AIHealthResponse)
def ai_health():
    return llm.health()


@app.post(
    "/ai/improve-task-description",
    response_model=ImproveDescriptionResponse,
)
def improve_description(data: ImproveDescriptionRequest):
    try:
        description = ai_service.improve_task_description(
            title=data.title,
            notes=data.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ImproveDescriptionResponse(description=description)


@app.post("/ai/chat", response_model=ChatResponse)
def ai_chat(data: ChatRequest, db: Session = Depends(get_db)):
    """Ask AI: answers from the user's tasks and the most relevant document chunks."""
    history = [m.model_dump() for m in data.history]
    return ai_service.chat_about_tasks(db, data.message, history)


@app.post("/ai/chat/stream")
def ai_chat_stream(data: ChatRequest, db: Session = Depends(get_db)):
    """Same as /ai/chat, but streamed as NDJSON lines:
    {"type":"text","content":...} while generating, then
    {"type":"done","task_ids":[...],"sources":[...]}."""
    history = [m.model_dump() for m in data.history]
    chunks = ai_service.stream_chat_about_tasks(db, data.message, history)
    return StreamingResponse(chunks, media_type="application/x-ndjson")


@app.get("/ai/summary", response_model=SummaryResponse)
def ai_summary(db: Session = Depends(get_db)):
    return ai_service.summarize_tasks(db)


@app.get("/ai/prioritize", response_model=PrioritizeResponse)
def ai_prioritize(db: Session = Depends(get_db)):
    return ai_service.prioritize_tasks(db)


# ---------------------------------------------------------------------------
# Documents: upload PDF / text, then ask questions about them (RAG)
# ---------------------------------------------------------------------------

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


@app.exception_handler(DocumentError)
async def document_error_handler(request: Request, exc: DocumentError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _document_response(document: Document, chunk_count: int) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        title=document.title,
        source_type=document.source_type,
        filename=document.filename,
        char_count=document.char_count,
        chunk_count=chunk_count,
        created_at=document.created_at,
    )


@app.get("/documents", response_model=list[DocumentResponse])
def list_documents(db: Session = Depends(get_db)):
    rows = (
        db.query(Document, func.count(DocumentChunk.id))
        .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
        .group_by(Document.id)
        .order_by(Document.id.desc())
        .all()
    )
    return [_document_response(doc, count) for doc, count in rows]


@app.post("/documents", response_model=DocumentResponse, status_code=201)
def add_document(
    file: UploadFile | None = File(default=None),
    text: str | None = Form(default=None),
    title: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    """Add text OR a document to the knowledge base (multipart/form-data).

    Send exactly one of:
      - `file`: a PDF, .txt or .md file (max 20 MB)
      - `text`: plain text
    `title` is optional; it defaults to the file name or the start of the text.
    """
    title = (title or "").strip() or None
    text = (text or "").strip()
    has_file = file is not None and bool(file.filename)

    if has_file and text:
        raise HTTPException(status_code=422, detail="Send either a file or text, not both.")
    if not has_file and not text:
        raise HTTPException(status_code=422, detail="Send a file or some text.")

    if has_file:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File is too large (max 20 MB).")
        if not data:
            raise HTTPException(status_code=422, detail="The uploaded file is empty.")
        document = rag_service.add_file_document(db, file.filename, data, title)
    else:
        document = rag_service.add_text_document(db, title, text)

    return _document_response(document, len(document.chunks))


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    db.delete(document)
    db.commit()
    return Response(status_code=204)


@app.post("/documents/ask", response_model=AskResponse)
def ask_documents(data: AskRequest, db: Session = Depends(get_db)):
    """Answer a question in natural language from the stored document chunks."""
    history = [m.model_dump() for m in data.history]
    return rag_service.answer_question(
        db, data.question, data.document_ids or None, history
    )
