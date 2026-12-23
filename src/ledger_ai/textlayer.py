"""Text for a document, to give the model alongside the page images.

PDFs: the embedded text layer (exact, when the PDF was generated digitally).
Pages without one, such as phone scans, are rendered and OCRed instead.
Photos: OCR with the chosen engine (may misread digits or skip lines).
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

from ledger_ai.ocr import OcrEngine, ocr_text

# Rendering scale for OCRing image-only PDF pages (72 dpi x 3 = 216 dpi).
OCR_RENDER_SCALE = 3
# Longest side of a rendered page, so huge pages don't become huge images.
MAX_RENDER_PX = 4096


@dataclass
class DocumentText:
    text: str
    source: str  # "pdf" (exact) or "ocr" (may contain errors)


def render_scale(page, minimum: float) -> float:
    """Scale to render a PDF page at without losing the resolution of its images.

    Phone scanners put a high-resolution photo on a small page (e.g. a 604 x
    3264 px image on a 133 x 720 pt page), so rendering by page size alone
    throws most of the scan away.
    """
    import pypdfium2

    scale = minimum
    for obj in page.get_objects():
        if obj.type != pypdfium2.raw.FPDF_PAGEOBJ_IMAGE:
            continue
        left, _, right, _ = obj.get_bounds()
        if right > left:
            scale = max(scale, obj.get_px_size()[0] / (right - left))
    width, height = page.get_size()
    return min(scale, MAX_RENDER_PX / max(width, height))


def _page_texts(path: Path, ocr: OcrEngine | None) -> tuple[list[str], bool]:
    """Text of each page, OCRing pages that have no text layer. Returns (texts, used_ocr)."""
    import pypdfium2

    texts, used_ocr = [], False
    pdf = pypdfium2.PdfDocument(path)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for i, page in enumerate(pdf):
                text = page.get_textpage().get_text_range().strip()
                if not text and ocr is not None:
                    image = Path(tmp) / f"page-{i + 1}.png"
                    page.render(scale=render_scale(page, OCR_RENDER_SCALE)).to_pil().save(image)
                    text = (ocr_text(image, ocr) or "").strip()
                    used_ocr = used_ocr or bool(text)
                texts.append(text)
    finally:
        pdf.close()
    return texts, used_ocr


def _join_pages(texts: list[str]) -> str:
    return "\n\n".join(f"--- page {i} ---\n{t}" for i, t in enumerate(texts, 1) if t)


def pdf_text(path: Path) -> str:
    """The PDF's embedded text layer only."""
    texts, _ = _page_texts(path, ocr=None)
    return _join_pages(texts)


def document_text(path: Path, ocr: OcrEngine) -> DocumentText | None:
    if path.suffix.lower() == ".pdf":
        texts, used_ocr = _page_texts(path, ocr)
        joined = _join_pages(texts)
        return DocumentText(joined, "ocr" if used_ocr else "pdf") if joined else None
    text = ocr_text(path, ocr)
    return DocumentText(text, "ocr") if text else None
