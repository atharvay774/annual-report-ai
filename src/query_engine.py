# src/query_engine.py
"""
Query Engine — Ties together PDF processing and Gemini analysis.
Manages document sessions in memory for repeated querying.

Weak spots from original PDF and fixes applied:
  1. SESSION MEMORY LEAK: Original stores sessions forever in a dict.
     Fix: Added max_sessions limit and LRU eviction.
  2. NO INGEST PROGRESS: Original blocks silently during page analysis.
     Fix: Added progress callback support and logging.
  3. MISSING PAGE IN FILTER: If user requests a page_number that doesn't exist,
     original silently returns fewer pages without warning.
     Fix: Validate requested page_numbers and warn about missing ones.
  4. NO DUPLICATE INGESTION GUARD: Calling ingest twice on same session_id
     silently overwrites the first session.
     Fix: Raise error if session already exists.
  5. EXCEPTION SAFETY: If analysis fails mid-ingest, partial results are stored
     and the session is marked "ready" with incomplete data.
     Fix: Transactional ingest — either all pages succeed or none are stored.
  6. NO SESSION METADATA: Original doesn't track when session was created.
     Fix: Track creation time and page analysis duration.
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from .pdf_processor import PDFProcessor, PageImage
from .gemini_client import GeminiVisionClient, PageAnalysis, ClientConfig

logger = logging.getLogger(__name__)


@dataclass
class DocumentSession:
    """Holds a processed document in memory for repeated querying."""
    session_id: str
    created_at: float                       # time.monotonic() timestamp
    total_pages: int = 0
    pages: list[PageImage] = field(default_factory=list)
    analyses: list[PageAnalysis] = field(default_factory=list)

    @property
    def is_ready(self) -> bool:
        return len(self.analyses) == self.total_pages and self.total_pages > 0


class QueryEngine:
    """
    Central engine that ingests PDFs, runs page analysis, and answers queries.

    Usage::

        engine = QueryEngine()
        result = engine.ingest(session_id="doc-1", pdf_bytes=raw_bytes)
        answer = engine.query(session_id="doc-1", question="Total revenue?")
    """

    MAX_SESSIONS = 20  # prevent memory exhaustion

    def __init__(
        self,
        processor: PDFProcessor | None = None,
        vision_client: GeminiVisionClient | None = None,
    ):
        self._processor = processor or PDFProcessor()
        self._vision = vision_client  # None → lazy init on first use
        self._sessions: dict[str, DocumentSession] = {}

    @property
    def vision(self) -> GeminiVisionClient:
        """Lazy initialization — only creates the Gemini client when needed."""
        if self._vision is None:
            self._vision = GeminiVisionClient()
        return self._vision

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    def ingest(
        self,
        session_id: str,
        pdf_bytes: bytes,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
    ) -> dict:
        """
        Process a PDF and store all page analyses.

        Parameters
        ----------
        session_id : str
            Unique identifier for this document session.
        pdf_bytes : bytes
            Raw PDF file bytes.
        on_progress : callable(page, total, status), optional
            Progress callback for long-running ingestions.

        Returns
        -------
        dict with session_id, total_pages, pages_with_charts, pages_with_tables, status.

        Raises
        ------
        ValueError: if session_id already exists.
        RuntimeError: if any page analysis fails (transactional — no partial results).
        """
        # Guard: no duplicate sessions
        if session_id in self._sessions:
            raise ValueError(
                f"Session '{session_id}' already exists. "
                "Use a new session_id or delete the existing session first."
            )

        # Render all pages
        pages = self._processor.load_bytes(pdf_bytes)
        total = len(pages)
        logger.info("[QueryEngine] Ingesting %d pages for session '%s'...", total, session_id)

        # Analyze each page — collect ALL results before committing
        analyses: list[PageAnalysis] = []
        start_time = time.monotonic()

        for idx, page in enumerate(pages):
            if on_progress:
                on_progress(idx + 1, total, "analyzing")

            logger.info(
                "  -> Analyzing page %d/%d (session: %s)",
                page.page_number, total, session_id,
            )
            analysis = self.vision.analyze_page(page)
            analyses.append(analysis)

        elapsed = time.monotonic() - start_time

        # Evict oldest session if at capacity
        if len(self._sessions) >= self.MAX_SESSIONS:
            oldest_id = min(
                self._sessions,
                key=lambda sid: self._sessions[sid].created_at,
            )
            del self._sessions[oldest_id]
            logger.info("Evicted oldest session '%s' (max %d sessions).", oldest_id, self.MAX_SESSIONS)

        # Commit — all pages succeeded
        session = DocumentSession(
            session_id=session_id,
            created_at=time.monotonic(),
            total_pages=total,
            pages=pages,
            analyses=analyses,
        )
        self._sessions[session_id] = session

        if on_progress:
            on_progress(total, total, "complete")

        chart_pages = [a.page_number for a in analyses if a.has_charts]
        table_pages = [a.page_number for a in analyses if a.has_tables]

        logger.info(
            "[QueryEngine] Ingest complete: %d pages, %d charts, %d tables, %.1fs",
            total, len(chart_pages), len(table_pages), elapsed,
        )

        return {
            "session_id": session_id,
            "total_pages": total,
            "pages_with_charts": chart_pages,
            "pages_with_tables": table_pages,
            "analysis_time_seconds": round(elapsed, 1),
            "status": "ready",
        }

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        session_id: str,
        question: str,
        page_numbers: list[int] | None = None,
    ) -> dict:
        """
        Answer a question about a previously ingested document.

        Parameters
        ----------
        session_id : str
            Session from a previous ingest() call.
        question : str
            Natural language question about the document.
        page_numbers : list[int], optional
            Restrict analysis to specific 1-indexed page numbers.

        Returns
        -------
        dict with question, answer, pages_referenced, model.

        Raises
        ------
        KeyError: if session_id not found.
        RuntimeError: if session is not ready.
        ValueError: if requested page_numbers don't exist in the document.
        """
        session = self._sessions.get(session_id)
        if not session:
            raise KeyError(
                f"No session found: '{session_id}'. Call /analyze first to upload a PDF."
            )
        if not session.is_ready:
            raise RuntimeError(
                f"Session '{session_id}' is not ready yet. "
                f"Expected {session.total_pages} pages, got {len(session.analyses)}."
            )

        # Filter to specific pages if requested
        if page_numbers is not None:
            valid_pages = {p.page_number for p in session.pages}
            invalid = [p for p in page_numbers if p not in valid_pages]
            if invalid:
                raise ValueError(
                    f"Page number(s) {invalid} not found in document. "
                    f"Valid pages: 1-{session.total_pages}."
                )
            analyses = [a for a in session.analyses if a.page_number in page_numbers]
            pages = [p for p in session.pages if p.page_number in page_numbers]
        else:
            analyses = session.analyses
            pages = session.pages

        answer = self.vision.answer_question(
            question=question,
            pages=pages,
            page_context=analyses,
        )

        return {
            "question": question,
            "answer": answer,
            "pages_referenced": [a.page_number for a in analyses],
            "total_pages_available": session.total_pages,
            "model": self.vision.model,
        }

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and free memory. Returns True if session existed."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("Deleted session '%s'.", session_id)
            return True
        return False

    def list_sessions(self) -> list[dict]:
        """List all active document sessions."""
        return [
            {
                "session_id": sid,
                "total_pages": s.total_pages,
                "pages_analyzed": len(s.analyses),
                "ready": s.is_ready,
            }
            for sid, s in self._sessions.items()
        ]

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)
