"""Text for a document, to give the model alongside the page images.

PDFs: the embedded text layer (exact, when the PDF was generated digitally).
Photos: Apple Vision OCR (macOS only; may misread digits or skip lines).
"""

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

OCR_SOURCE = Path(__file__).with_name("ocr.swift")
CACHE_DIR = Path.home() / ".cache" / "ledger-ai"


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


def _ocr_binary() -> Path | None:
    """Compile ocr.swift once per source version; None if Swift isn't available."""
    swiftc = shutil.which("swiftc")
    if swiftc is None:
        return None
    digest = hashlib.sha256(OCR_SOURCE.read_bytes()).hexdigest()[:12]
    binary = CACHE_DIR / f"ocr-{digest}"
    if not binary.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run([swiftc, "-O", str(OCR_SOURCE), "-o", str(binary)], check=True, capture_output=True)
        except subprocess.CalledProcessError:
            return None
    return binary


def ocr_text(path: Path) -> str | None:
    binary = _ocr_binary()
    if binary is None:
        return None
    try:
        result = subprocess.run([str(binary), str(path)], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def document_text(path: Path) -> DocumentText | None:
    if path.suffix.lower() == ".pdf":
        layer = pdf_text(path)
        return DocumentText(layer, "pdf") if layer else None
    ocr = ocr_text(path)
    return DocumentText(ocr, "ocr") if ocr else None
