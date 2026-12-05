"""Document Q&A (RAG) with the local LLM.

Ingest:  PDF / text -> clean text -> overlapping chunks -> embeddings
         (nomic-embed-text) -> stored in MySQL (documents, document_chunks).
Ask:     question -> embedding -> cosine similarity against stored chunks ->
         top matches given to Mistral -> natural-language answer + sources.
"""

import io
import os
import re
from dataclasses import dataclass

import numpy as np
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sqlalchemy.orm import Session

import llm
from models import Document, DocumentChunk

CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "800"))        # characters
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))  # characters
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.35"))
MAX_TEXT_CHARS = 2_000_000
MAX_HISTORY_MESSAGES = 6

# nomic-embed-text works best with these task prefixes.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class DocumentError(ValueError):
    """The uploaded document can't be used (empty, unreadable, too big...)."""


@dataclass
class _Unit:
    text: str
    page: int | None


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)        # re-join hyphenated words
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(data: bytes) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for pages that contain text."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise DocumentError("This PDF is password-protected.") from exc
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:
                pages.append((number, text))
    except DocumentError:
        raise
    except (PdfReadError, Exception) as exc:
        raise DocumentError("Could not read this PDF. Is the file valid?") from exc

    if not pages:
        raise DocumentError(
            "No text found in this PDF. It is probably a scanned image; "
            "scanned PDFs need OCR, which is not supported yet."
        )
    return pages


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _split_long(text: str, page: int | None) -> list[_Unit]:
    """Split a paragraph that is longer than CHUNK_SIZE into sentence units."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    units = []
    for sentence in sentences:
        while len(sentence) > CHUNK_SIZE:          # very long sentence: hard cut
            cut = sentence.rfind(" ", 0, CHUNK_SIZE)
            cut = cut if cut > CHUNK_SIZE // 2 else CHUNK_SIZE
            units.append(_Unit(sentence[:cut].strip(), page))
            sentence = sentence[cut:].strip()
        if sentence:
            units.append(_Unit(sentence, page))
    return units


def _units(pages: list[tuple[int | None, str]]) -> list[_Unit]:
    units = []
    for page, text in pages:
        for paragraph in text.split("\n\n"):
            paragraph = paragraph.replace("\n", " ").strip()
            if not paragraph:
                continue
            if len(paragraph) <= CHUNK_SIZE:
                units.append(_Unit(paragraph, page))
            else:
                units.extend(_split_long(paragraph, page))
    return units


def chunk_pages(pages: list[tuple[int | None, str]]) -> list[_Unit]:
    """Group paragraphs/sentences into ~CHUNK_SIZE chunks with overlap."""
    chunks: list[_Unit] = []
    current: list[_Unit] = []
    length = 0

    for unit in _units(pages):
        if current and length + len(unit.text) + 1 > CHUNK_SIZE:
            chunks.append(_Unit(" ".join(u.text for u in current), current[0].page))
            # carry the last few units over so context isn't cut mid-thought
            overlap: list[_Unit] = []
            overlap_len = 0
            for previous in reversed(current):
                if overlap_len + len(previous.text) > CHUNK_OVERLAP:
                    break
                overlap.insert(0, previous)
                overlap_len += len(previous.text) + 1
            current, length = overlap, overlap_len
        current.append(unit)
        length += len(unit.text) + 1

    if current:
        chunks.append(_Unit(" ".join(u.text for u in current), current[0].page))
    return chunks


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

def _to_bytes(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _store(
    db: Session,
    title: str,
    source_type: str,
    filename: str | None,
    pages: list[tuple[int | None, str]],
) -> Document:
    total_chars = sum(len(text) for _, text in pages)
    if total_chars == 0:
        raise DocumentError("The document is empty.")
    if total_chars > MAX_TEXT_CHARS:
        raise DocumentError("The document is too large (max ~2 million characters).")

    chunks = chunk_pages(pages)
    # Embed everything first, so a failure doesn't leave a half-saved document.
    vectors = llm.embed([DOC_PREFIX + c.text for c in chunks])

    document = Document(
        title=title.strip()[:255],
        source_type=source_type,
        filename=filename,
        char_count=total_chars,
    )
    document.chunks = [
        DocumentChunk(
            chunk_index=index,
            page=chunk.page,
            content=chunk.text,
            embedding=_to_bytes(vector),
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def add_text_document(db: Session, title: str | None, text: str) -> Document:
    text = _clean(text)
    if not text:
        raise DocumentError("The text is empty.")
    if not title:
        # Use the first few words of the text as the title.
        words = text.split()
        title = " ".join(words[:8]) + ("..." if len(words) > 8 else "")
    return _store(db, title, "text", None, [(None, text)])


def add_file_document(
    db: Session, filename: str, data: bytes, title: str | None = None
) -> Document:
    name = filename or "document"
    lower = name.lower()

    if lower.endswith(".pdf") or data[:5] == b"%PDF-":
        pages = extract_pdf_pages(data)
        source_type = "pdf"
    elif lower.endswith((".txt", ".md", ".csv")):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        pages = [(None, _clean(text))]
        source_type = "text"
    else:
        raise DocumentError("Unsupported file type. Upload a PDF, .txt or .md file.")

    default_title = re.sub(r"\.[A-Za-z0-9]+$", "", name)
    return _store(db, title or default_title, source_type, name, pages)


# ---------------------------------------------------------------------------
# Search + answer
# ---------------------------------------------------------------------------

def search(
    db: Session, query: str, document_ids: list[int] | None = None, top_k: int = TOP_K
) -> list[dict]:
    rows_query = db.query(
        DocumentChunk.id,
        DocumentChunk.document_id,
        DocumentChunk.chunk_index,
        DocumentChunk.page,
        DocumentChunk.content,
        DocumentChunk.embedding,
        Document.title,
    ).join(Document, Document.id == DocumentChunk.document_id)
    if document_ids:
        rows_query = rows_query.filter(DocumentChunk.document_id.in_(document_ids))
    rows = rows_query.all()
    if not rows:
        return []

    matrix = np.stack([np.frombuffer(r.embedding, dtype=np.float32) for r in rows])
    query_vec = np.asarray(llm.embed([QUERY_PREFIX + query])[0], dtype=np.float32)

    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
    scores = (matrix @ query_vec) / np.where(norms == 0, 1, norms)

    best = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "chunk_id": rows[i].id,
            "document_id": rows[i].document_id,
            "document_title": rows[i].title,
            "chunk_index": rows[i].chunk_index,
            "page": rows[i].page,
            "score": round(float(scores[i]), 3),
            "content": rows[i].content,
        }
        for i in best
        if scores[i] >= MIN_SCORE
    ]


def _clean_history(history: list[dict] | None) -> list[dict]:
    cleaned = []
    for item in (history or [])[-MAX_HISTORY_MESSAGES:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


NOT_FOUND_ANSWER = (
    "I couldn't find anything about that in your documents. "
    "Try rephrasing the question or upload a document that covers it."
)


def answer_question(
    db: Session,
    question: str,
    document_ids: list[int] | None = None,
    history: list[dict] | None = None,
) -> dict:
    question = question.strip()
    history = _clean_history(history)

    if db.query(Document.id).first() is None:
        return {
            "answer": "There are no documents yet. Upload a PDF or add some text first.",
            "sources": [],
        }

    # For short follow-ups ("and the deadline?") include the previous question
    # in the search so retrieval knows what the conversation is about.
    search_query = question
    previous_user = [m["content"] for m in history if m["role"] == "user"]
    if previous_user and len(question.split()) < 8:
        search_query = f"{previous_user[-1]} {question}"

    sources = search(db, search_query, document_ids)
    if not sources:
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    context = "\n\n".join(
        f"[{n}] (from \"{s['document_title']}\""
        + (f", page {s['page']}" if s["page"] else "")
        + f")\n{s['content']}"
        for n, s in enumerate(sources, start=1)
    )

    system = (
        "You answer questions using ONLY the numbered sources below, which "
        "come from the user's uploaded documents.\n"
        "- Answer in clear, natural language, as if explaining to a colleague.\n"
        "- After each fact, cite the source number in square brackets, e.g. [1] or [2][3].\n"
        "- If the sources do not contain the answer, reply exactly: "
        f"\"{NOT_FOUND_ANSWER}\"\n"
        "- Never use outside knowledge and never invent details.\n\n"
        f"SOURCES:\n{context}"
    )

    answer = llm.chat(
        [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]
    )

    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    for n, source in enumerate(sources, start=1):
        source["number"] = n
        source["cited"] = n in cited
    return {"answer": answer, "sources": sources}
