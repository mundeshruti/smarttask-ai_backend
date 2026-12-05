
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from database import Base


class Task(Base):
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, default="")
    priority = Column(String(20), default="Medium")
    due_date = Column(Date, nullable=True)
    completed = Column(Boolean, default=False)


class Document(Base):
    """A PDF or piece of text the user added to the knowledge base."""

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    source_type = Column(String(20), nullable=False)  # "pdf" | "text"
    filename = Column(String(255), nullable=True)
    char_count = Column(Integer, nullable=False, default=0)
    created_at = Column(
        DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    chunks = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DocumentChunk(Base):
    """One piece of a document plus its embedding vector."""

    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index = Column(Integer, nullable=False)
    page = Column(Integer, nullable=True)  # PDF page the chunk starts on
    content = Column(Text, nullable=False)
    # float32 vector stored as raw bytes (768 dims -> 3 KB)
    embedding = Column(LargeBinary, nullable=False)

    document = relationship("Document", back_populates="chunks")
