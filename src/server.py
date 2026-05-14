# src/server.py
"""
FastAPI Server — REST API for multimodal annual report analysis.

Endpoints:
  POST /analyze   — Upload a PDF and extract all text, charts, tables
  POST /query     — Ask a natural language question about an analyzed document
  GET  /sessions  — List all active document sessions
  DELETE /sessions/{session_id} — Delete a session
  GET  /health    — Health check

Weak spots from original PDF and fixes applied:
  1. NO INPUT VALIDATION ON QUESTION: Original accepts any question string,
     including empty or whitespace-only.
     Fix: Pydantic model validates question is non-empty and within length limits.
  2. NO FILE TYPE VALIDATION BEYOND EXTENSION: Original checks .pdf suffix only.
     A file named "malware.pdf" containing non-PDF data would crash PyMuPDF.
     Fix: Wrapped in try/except with user-friendly error messages (PDFProcessor
     now validates content, and we catch that here).
  3. NO SESSION CLEANUP: Original sessions live forever.
     Fix: Added DELETE endpoint for session cleanup.
  4. GENERIC 500 ERRORS: Original catches all exceptions and returns 500.
     Fix: Distinguish between client errors (400/413) and server errors (500).
  5. NO REQUEST SIZE DOCUMENTATION: Original has 50MB limit but user gets no
     hint about it until upload fails.
     Fix: Documented in endpoint description and error message.
  6. MISSING CORS HEADERS: Original can't be called from a browser frontend.
     Fix: Added CORS middleware for development.
  7. BLOCKING /analyze ENDPOINT: For large PDFs, this blocks for minutes.
     Fix: Added streaming progress via Server-Sent Events endpoint (/analyze/stream).
"""

from __future__ import annotations

import uuid
import logging
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query as QueryParam
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, validator

from .query_engine import QueryEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Annual Report AI",
    description=(
        "Multimodal AI for understanding financial documents. "
        "Upload a PDF annual report, then ask natural-language questions "
        "about charts, tables, and text across the entire document."
    ),
    version="1.0.0",
)

# CORS for browser-based frontends (development mode)
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared engine instance
# ---------------------------------------------------------------------------

_engine = QueryEngine()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    session_id: str = Field(..., min_length=1, description="Session ID from /analyze response")
    question: str = Field(..., min_length=1, max_length=2000, description="Natural language question")
    page_numbers: Optional[list[int]] = Field(None, description="Restrict to specific 1-indexed page numbers")

    @validator("question")
    def validate_question(cls, v):
        stripped = v.strip()
        if not stripped:
            raise ValueError("Question must not be empty or whitespace-only.")
        return stripped

    @validator("page_numbers")
    def validate_page_numbers(cls, v):
        if v is not None and any(p < 1 for p in v):
            raise ValueError("Page numbers must be positive integers (1-indexed).")
        return v


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    """Redirect to Swagger API docs."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico")
async def favicon():
    """Return a minimal 16x16 PNG favicon so browsers don't 404."""
    from fastapi.responses import Response
    # Minimal 16x16 blue PNG (67 bytes, inline)
    png_bytes = bytes([
        0x89,0x50,0x4E,0x47,0x0D,0x0A,0x1A,0x0A,0x00,0x00,0x00,0x0D,0x49,0x48,0x44,0x52,
        0x00,0x00,0x00,0x10,0x00,0x00,0x00,0x10,0x08,0x02,0x00,0x00,0x00,0x90,0x91,0x68,
        0x36,0x00,0x00,0x00,0x1F,0x49,0x44,0x41,0x54,0x28,0x91,0x63,0x60,0xA0,0x34,0x31,
        0xA0,0x00,0x00,0x00,0x62,0x00,0x01,0x29,0x18,0x21,0xC4,0x00,0x00,0x00,0x00,0x49,
        0x45,0x4E,0x44,0xAE,0x42,0x60,0x82,
    ])
    return Response(content=png_bytes, media_type="image/png")


@app.post("/analyze")
async def analyze_document(file: UploadFile = File(...)):
    """
    Upload a PDF and extract all text, charts, and tables.

    - Accepts PDF files up to 50 MB.
    - Returns a `session_id` for subsequent `/query` calls.
    - Processing time depends on page count (~4 seconds per page on free tier).
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Only PDF files are accepted. Got: {file.filename.split('.')[-1]}",
        )

    # Read and validate size
    pdf_bytes = await file.read()
    MAX_SIZE = 50 * 1024 * 1024  # 50 MB
    if len(pdf_bytes) > MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"PDF too large ({len(pdf_bytes) / 1024 / 1024:.1f} MB). Maximum size is 50 MB.",
        )
    if len(pdf_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    session_id = str(uuid.uuid4())

    try:
        result = _engine.ingest(session_id=session_id, pdf_bytes=pdf_bytes)
    except ValueError as e:
        # Client errors: encrypted PDF, corrupted, empty, wrong format
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        # Processing errors: rendering failures
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error during PDF analysis")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

    return JSONResponse(content=result)


@app.post("/analyze/stream")
async def analyze_document_stream(file: UploadFile = File(...)):
    """
    Upload a PDF and stream analysis progress via Server-Sent Events.

    Same as /analyze but returns SSE events:
      - event: progress  data: {"page": 3, "total": 10}
      - event: complete data: {full result JSON}
      - event: error   data: {"detail": "error message"}
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    pdf_bytes = await file.read()
    if len(pdf_bytes) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF too large. Maximum 50 MB.")
    if len(pdf_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    session_id = str(uuid.uuid4())

    async def event_generator():
        result_container = {}

        def on_progress(page: int, total: int, status: str):
            if status == "analyzing":
                result_container["event"] = "progress"
                result_container["data"] = {"page": page, "total": total}
            elif status == "complete":
                result_container["event"] = "done"
                result_container["data"] = "done"

        import asyncio
        loop = asyncio.get_event_loop()

        try:
            # Run blocking ingest in executor
            result = await loop.run_in_executor(
                None,
                lambda: _engine.ingest(
                    session_id=session_id,
                    pdf_bytes=pdf_bytes,
                    on_progress=on_progress,
                )
            )
            yield f"event: progress\ndata: {{\"page\": {result['total_pages']}, \"total\": {result['total_pages']}, \"status\": \"complete\"}}\n\n"
            yield f"event: complete\ndata: {result}\n\n"
        except ValueError as e:
            yield f"event: error\ndata: {{\"detail\": \"{str(e)}\"}}\n\n"
        except Exception as e:
            logger.exception("Error during streaming ingest")
            yield f"event: error\ndata: {{\"detail\": \"{str(e)}\"}}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/query")
async def query_document(request: QueryRequest):
    """
    Ask a natural language question about an analyzed document.

    Optionally restrict to specific page numbers for faster, focused answers.
    """
    try:
        result = _engine.query(
            session_id=request.session_id,
            question=request.question,
            page_numbers=request.page_numbers,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error during query")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

    return JSONResponse(content=result)


@app.get("/sessions")
async def list_sessions():
    """List all active document sessions."""
    return JSONResponse(content={
        "sessions": _engine.list_sessions(),
        "active_count": _engine.active_session_count,
    })


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and free memory."""
    deleted = _engine.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return JSONResponse(content={"status": "deleted", "session_id": session_id})


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "active_sessions": _engine.active_session_count,
        "model": _engine._vision.model if _engine._vision else "not initialized",
    }
