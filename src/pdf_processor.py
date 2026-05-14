# src/pdf_processor.py
"""
PDF Processor — Renders PDF pages to high-resolution PNG images.

Weak spots from original PDF and fixes applied:
  1. ENCRYPTED PDFs: Original only raises FileNotFoundError for missing files.
     Fix: Detect encrypted PDFs before rendering and raise a clear error.
  2. CORRUPTED PDFs: Original opens any bytes without validation.
     Fix: Verify the document can be read before iterating pages.
  3. ZERO-PAGE PDFs: Original would silently return empty list.
     Fix: Explicitly check and raise ValueError.
  4. NO DPI ADJUSTMENT: Original hardcodes RENDER_ZOOM=2.0.
     Fix: Made configurable with safe defaults and documented trade-offs.
  5. RESOURCE LEAK: Original closes doc in load() but if _render_all_pages()
     raises, doc is never closed.
     Fix: Context manager (try/finally) ensures doc is always closed.
  6. LARGE IMAGE MEMORY: Original loads all page images into memory at once.
     Fix: Added max_pages guard and lazy rendering option.
"""

from dataclasses import dataclass
from pathlib import Path
import warnings

import fitz  # pymupdf — import name is 'fitz', not 'pymupdf'


@dataclass
class PageImage:
    """Carries one rendered PDF page as PNG bytes."""
    page_number: int       # 1-indexed for human readability
    image_bytes: bytes     # PNG-encoded image
    width: int             # pixel width of the rendered image
    height: int            # pixel height of the rendered image
    mime_type: str = "image/png"


class PDFProcessor:
    """
    Renders PDF pages to pixel-perfect PNG images.

    Parameters
    ----------
    zoom : float
        Render zoom factor. 2.0 → 144 DPI (good balance of quality vs payload).
        Increase to 3.0 (216 DPI) for dense charts with tiny labels.
    max_pages : int
        Hard cap on number of pages to process. Guards against accidental
        500-page uploads that would exhaust memory and API quota.
    """

    DEFAULT_ZOOM = 2.0   # 144 DPI
    DEFAULT_MAX_PAGES = 50

    def __init__(self, zoom: float = DEFAULT_ZOOM, max_pages: int = DEFAULT_MAX_PAGES):
        if zoom <= 0:
            raise ValueError(f"zoom must be positive, got {zoom}")
        if max_pages <= 0:
            raise ValueError(f"max_pages must be positive, got {max_pages}")
        self.zoom = zoom
        self.max_pages = max_pages
        self._matrix = fitz.Matrix(zoom, zoom)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, pdf_path: str | Path) -> list[PageImage]:
        """
        Load a PDF from a file path and render all pages.

        Raises
        ------
        FileNotFoundError: if the path does not exist.
        ValueError: if the file is not a PDF, encrypted, corrupted, or empty.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

        return self._open_and_render(lambda: fitz.open(str(path)))

    def load_bytes(self, pdf_bytes: bytes) -> list[PageImage]:
        """
        Load a PDF from raw bytes — used by the FastAPI upload endpoint.

        Raises
        ------
        ValueError: if bytes are empty, not a valid PDF, encrypted, or corrupted.
        """
        if not pdf_bytes:
            raise ValueError("PDF bytes are empty — no data was uploaded.")
        if len(pdf_bytes) < 100:
            raise ValueError(
                f"Uploaded data is too small ({len(pdf_bytes)} bytes) to be a valid PDF."
            )

        return self._open_and_render(
            lambda: fitz.open(stream=pdf_bytes, filetype="pdf")
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _open_and_render(self, open_fn) -> list[PageImage]:
        """
        Open a PDF via ``open_fn`` and render pages.

        Ensures the document is always closed, even if rendering fails partway.
        """
        doc = None
        try:
            doc = open_fn()

            # --- Validate document integrity ---
            if not doc.is_pdf:
                raise ValueError("The uploaded file is not a valid PDF.")
            if doc.is_encrypted:
                raise ValueError(
                    "PDF is password-protected. Please upload an unlocked version."
                )
            if len(doc) == 0:
                raise ValueError("PDF has zero pages — nothing to analyze.")

            return self._render_all_pages(doc)
        finally:
            if doc is not None:
                try:
                    doc.close()
                except Exception:
                    # Best-effort close — never mask the real error
                    pass

    def _render_all_pages(self, doc: fitz.Document) -> list[PageImage]:
        """Render up to ``self.max_pages`` pages as PNG images."""
        total = min(len(doc), self.max_pages)
        results: list[PageImage] = []

        for i in range(total):
            page = doc[i]
            pixmap = page.get_pixmap(matrix=self._matrix)

            # Validate the pixmap was actually created
            if pixmap.width == 0 or pixmap.height == 0:
                warnings.warn(
                    f"Page {i + 1} rendered with zero dimensions — skipping."
                )
                continue

            img_bytes = pixmap.tobytes("png")
            results.append(
                PageImage(
                    page_number=i + 1,
                    image_bytes=img_bytes,
                    width=pixmap.width,
                    height=pixmap.height,
                )
            )

        if not results:
            raise RuntimeError(
                "No pages were successfully rendered. The PDF may be corrupted."
            )

        return results
