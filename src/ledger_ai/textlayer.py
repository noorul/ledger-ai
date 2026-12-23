"""Text for a document, to give the model alongside the page images.

PDFs: the embedded text layer (exact, when the PDF was generated digitally).
Photos: OCR with the chosen engine (may misread digits or skip lines).
"""

from dataclasses import dataclass
from pathlib import Path

from ledger_ai.ocr import OcrEngine, ocr_text


@dataclass
class DocumentText:
    text: str
    source: str  # "pdf" (exact) or "ocr" (may contain errors)


def pdf_text(path: Path) -> str:
    import pypdfium2

    pdf = pypdfium2.PdfDocument(path)
    try:
        pages = [page.get_textpage().get_text_range() for page in pdf]
    finally:
        pdf.close()
    return "\n\n".join(f"--- page {i} ---\n{t.strip()}" for i, t in enumerate(pages, 1) if t.strip())


def document_text(path: Path, ocr: OcrEngine) -> DocumentText | None:
    if path.suffix.lower() == ".pdf":
        layer = pdf_text(path)
        return DocumentText(layer, "pdf") if layer else None
    text = ocr_text(path, ocr)
    return DocumentText(text, "ocr") if text else None
