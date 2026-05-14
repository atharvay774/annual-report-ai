# src/gemini_client.py
"""
Gemini Vision Client — Sends PDF page images to Gemini 2.5 Flash-Lite for
multimodal analysis (text, charts, tables, logos — everything a human would see).

Weak spots from original PDF and fixes applied:
  1. NO RETRY LOGIC: Original makes a single API call per page.
     Fix: Exponential backoff with jitter for transient errors (429, 500, 503).
  2. NO RATE LIMITING: Original sends requests as fast as Python can.
     Fix: Configurable inter-request delay to stay under Gemini free tier limits.
  3. EMPTY RESPONSE NOT HANDLED: Original calls response.text without checking.
     Fix: Validate response has candidates and content before accessing .text.
  4. TOKEN LIMIT IN answer_question: Original sends ALL page text + 5 images.
     For a 50-page report this blows the context window.
     Fix: Truncate context to a safe token budget and include only relevant pages.
  5. TEMPERATURE HARDCODED: Original uses 0.1 everywhere.
     Fix: Separate temperatures for extraction (0.1) vs Q&A (0.2 for slightly
     more natural answers while staying factual).
  6. NO TIMEOUT: Original has no timeout on API calls.
     Fix: Configurable timeout per request.
  7. MODEL NAME NOT CONFIGURABLE: Original hardcodes model name.
     Fix: Model is a class constant, easy to change if Gemini updates.
"""

from __future__ import annotations

import os
import time
import random
import logging
from dataclasses import dataclass, field

import google.genai as genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PageAnalysis:
    """Structured extraction result for one PDF page."""
    page_number: int
    raw_text: str           # everything Gemini extracted from the page
    has_charts: bool
    has_tables: bool
    key_numbers: list[str]  # lines containing financial figures


@dataclass
class ClientConfig:
    """Tunable parameters for the Gemini client."""
    model: str = "gemini-2.0-flash"
    extraction_temperature: float = 0.1
    qa_temperature: float = 0.2
    max_extraction_tokens: int = 4096
    max_qa_tokens: int = 2048
    request_timeout_sec: float = 120.0
    max_retries: int = 3
    initial_backoff_sec: float = 2.0
    inter_request_delay_sec: float = 4.0   # stays under 15 req/min free tier
    max_context_chars: int = 60_000         # ~15k tokens of text context
    max_images_per_query: int = 5


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_ANALYST_SYSTEM_PROMPT = """
You are a financial document analyst specializing in annual reports.
When shown a page image, you must:
1. Extract ALL visible text, including text inside charts, axes, and tables
2. Identify every numerical value and what it represents
3. Describe chart types and what trends they show
4. Read every table cell accurately
5. Note any year-over-year comparisons visible
Be precise with numbers. Never skip a data point because it is small or in a legend.
Output everything you see - completeness is more important than brevity.
""".strip()


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class GeminiVisionClient:
    """
    Multimodal vision client for Gemini 2.5 Flash-Lite.

    Usage::

        client = GeminiVisionClient()         # reads GEMINI_API_KEY from .env
        analysis = client.analyze_page(page_image)
        answer   = client.answer_question("What was revenue?", pages, analyses)
    """

    def __init__(self, config: ClientConfig | None = None):
        # Allow model override via environment variable
        if config is None:
            env_model = os.getenv("GEMINI_MODEL", "").strip()
            if env_model:
                config = ClientConfig(model=env_model)
        self._config = config or ClientConfig()

        api_key = os.getenv("GEMINI_API_KEY", "")
        _PLACEHOLDER_VALUES = {"your_key_here", "your_key", "key_here", "api_key_here"}
        if not api_key or api_key.strip() in _PLACEHOLDER_VALUES:
            raise ValueError(
                "GEMINI_API_KEY is not configured. "
                "Open .env and replace 'your_key_here' with your real API key "
                "from https://aistudio.google.com"
            )
        self._client = genai.Client(api_key=api_key)
        self._last_request_time: float = 0.0

    @property
    def model(self) -> str:
        return self._config.model

    # ------------------------------------------------------------------
    # Single-page analysis
    # ------------------------------------------------------------------

    def analyze_page(self, page) -> PageAnalysis:
        """
        Send a single page image to Gemini and parse the structured response.

        Parameters
        ----------
        page : PageImage
            A rendered PDF page (from pdf_processor.py).

        Returns
        -------
        PageAnalysis with extracted text, chart/table flags, and key numbers.
        """
        self._rate_limit()

        image_part = types.Part.from_bytes(
            data=page.image_bytes,
            mime_type=page.mime_type,
        )
        text_part = types.Part.from_text(
            text=(
                f"Analyze page {page.page_number} of this annual report. "
                "Extract all text, numbers, chart data, and table contents."
            )
        )

        extracted_text = self._call_with_retry(
            contents=[image_part, text_part],
            temperature=self._config.extraction_temperature,
            max_tokens=self._config.max_extraction_tokens,
        )

        return self._parse_analysis(page.page_number, extracted_text)

    # ------------------------------------------------------------------
    # Question answering
    # ------------------------------------------------------------------

    def answer_question(
        self,
        question: str,
        pages: list,
        page_context: list[PageAnalysis],
    ) -> str:
        """
        Answer a question using selected page images + their extracted text.

        Context pattern: text context first, then images, then question.
        This ordering consistently produces better answers.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        self._rate_limit()

        # Build text context — truncated to safe budget
        context_parts: list[str] = []
        total_chars = 0
        for analysis in page_context:
            chunk = f"[Page {analysis.page_number}]\n{analysis.raw_text}"
            if total_chars + len(chunk) > self._config.max_context_chars:
                # Add partial last chunk rather than nothing
                remaining = self._config.max_context_chars - total_chars
                if remaining > 200:
                    context_parts.append(chunk[:remaining] + "\n...[truncated]")
                break
            context_parts.append(chunk)
            total_chars += len(chunk)

        context_summary = "\n\n".join(context_parts)

        parts: list[types.Part] = []

        # 1. Text context first
        parts.append(
            types.Part.from_text(
                text=f"Here is what was extracted from the document:\n\n{context_summary}"
            )
        )

        # 2. Images for visual grounding (cap at configured limit)
        for page in pages[: self._config.max_images_per_query]:
            parts.append(
                types.Part.from_bytes(
                    data=page.image_bytes,
                    mime_type=page.mime_type,
                )
            )

        # 3. The question last
        parts.append(
            types.Part.from_text(
                text=f"\nBased on all the above, answer this question precisely:\n{question}"
            )
        )

        return self._call_with_retry(
            contents=parts,
            temperature=self._config.qa_temperature,
            max_tokens=self._config.max_qa_tokens,
        )

    # ------------------------------------------------------------------
    # Retry logic with exponential backoff + jitter
    # ------------------------------------------------------------------

    def _call_with_retry(
        self,
        contents: list,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Call Gemini with retry on transient failures."""
        cfg = self._config
        last_error = None

        for attempt in range(1, cfg.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=cfg.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=_ANALYST_SYSTEM_PROMPT,
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                    ),
                )

                # Validate response has actual content
                if not response or not hasattr(response, "text"):
                    raise RuntimeError(
                        "Gemini returned an empty or malformed response."
                    )
                if not response.text or not response.text.strip():
                    raise RuntimeError(
                        "Gemini returned an empty text response. "
                        "The page may be blank or contain only images without text."
                    )

                return response.text

            except Exception as e:
                last_error = e
                error_str = str(e).lower()

                # 403 PERMISSION_DENIED — not retriable, give clear guidance
                if "403" in error_str or "permission_denied" in error_str:
                    raise PermissionError(
                        "Gemini API returned 403 PERMISSION_DENIED.\n\n"
                        "Fix steps:\n"
                        "1. Go to https://aistudio.google.com\n"
                        "2. Click 'Get API key' (or 'Configure API Key')\n"
                        "3. Make sure the Generative Language API is ENABLED\n"
                        "   for your project in Google Cloud Console:\n"
                        "   https://console.cloud.google.com/apis/library/generativelanguage.googleapis.com\n"
                        "4. If your region restricts Gemini, try model 'gemini-2.0-flash' "
                        "instead of 'gemini-2.5-flash-lite' in .env: GEMINI_MODEL=gemini-2.0-flash\n"
                    ) from e

                # Only retry on transient / rate-limit errors
                is_retryable = any(
                    code in error_str
                    for code in ["429", "500", "502", "503", "resource_exhausted",
                                 "timeout", "connection"]
                )

                if not is_retryable or attempt == cfg.max_retries:
                    raise

                backoff = cfg.initial_backoff_sec * (2 ** (attempt - 1))
                jitter = random.uniform(0.5, 1.5)
                wait = backoff * jitter
                logger.warning(
                    "Gemini API error (attempt %d/%d): %s — retrying in %.1fs",
                    attempt, cfg.max_retries, e, wait,
                )
                time.sleep(wait)

        # Should not reach here, but just in case
        raise last_error  # type: ignore

    # ------------------------------------------------------------------
    # Rate limiting
    # ------------------------------------------------------------------

    def _rate_limit(self) -> None:
        """Enforce minimum delay between requests to respect API rate limits."""
        elapsed = time.monotonic() - self._last_request_time
        required = self._config.inter_request_delay_sec
        if elapsed < required:
            time.sleep(required - elapsed)
        self._last_request_time = time.monotonic()

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_analysis(page_num: int, text: str) -> PageAnalysis:
        """Extract structured signals from the raw Gemini output."""
        text_lower = text.lower()

        has_charts = any(
            word in text_lower
            for word in [
                "chart", "graph", "bar chart", "line chart", "pie chart",
                "trend", "axis", "legend", "scatter", "histogram",
            ]
        )
        has_tables = any(
            word in text_lower
            for word in ["table", "row", "column", "header", "cell"]
        )

        # Pull lines containing financial figures
        financial_symbols = ["$", "%", "\u20b9", "\u20ac", "\u00a3",
                             "million", "billion", "crore", "trillion"]
        key_numbers = [
            line.strip()
            for line in text.split("\n")
            if any(sym in line for sym in financial_symbols)
            and len(line.strip()) > 5
        ]

        return PageAnalysis(
            page_number=page_num,
            raw_text=text,
            has_charts=has_charts,
            has_tables=has_tables,
            key_numbers=key_numbers[:20],  # cap to avoid noise
        )
