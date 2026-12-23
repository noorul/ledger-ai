"""Shared test helpers: invoice factory and tiny generated documents.

Tests never touch real receipts, the journal, or a model: documents are
generated here, and model backends are replaced by fakes in each test.
"""

from pathlib import Path

import pytest
from PIL import Image

from ledger_ai.models import Charge, Invoice, LineItem


def bug(reason: str) -> pytest.MarkDecorator:
    """Mark a test of the *correct* behaviour that fails because of a known bug.

    strict=True: once the bug is fixed the test passes, which pytest reports as
    an error (XPASS(strict)) until the marker is removed together with the fix.
    """
    return pytest.mark.xfail(strict=True, reason=f"bug: {reason}")


def make_invoice(**overrides) -> Invoice:
    """A small invoice that reconciles: 25.50 - 2.50 + 1.84 + 4.00 = 28.84."""
    fields = dict(
        vendor="Acme Stores",
        invoice_number=None,
        date_printed=None,
        invoice_date="2026-10-21",
        currency="INR",
        line_items=[
            LineItem(description="Widget", quantity="2", unit_price="10.00", amount="20.00"),
            LineItem(description="Gadget", quantity="1", unit_price="5.50", amount="5.50"),
        ],
        subtotal="25.50",
        discounts=[Charge(label="Promo", amount="2.50")],
        taxes=[Charge(label="GST", amount="1.84")],
        fees=[Charge(label="Delivery", amount="4.00")],
        total="28.84",
    )
    fields.update(overrides)
    return Invoice(**fields)


def write_pdf(path: Path, lines: list[str] | None) -> Path:
    """Write a one-page PDF; with `lines`, it has a real text layer, else a blank page."""
    stream = b""
    if lines:
        ops = ["BT", "/F1 12 Tf", "50 750 Td", "14 TL"]
        ops += [f"({line}) Tj T*" for line in lines]
        ops.append("ET")
        stream = "\n".join(ops).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % n + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
    return path


def write_scan_pdf(path: Path, page_pt=(133, 720), image_px=(604, 3264)) -> Path:
    """A PDF like a phone scan: one large image stretched over a small page, no text layer."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(*page_pt)
    image = pdfium.PdfImage.new(pdf)
    image.set_bitmap(pdfium.PdfBitmap.from_pil(Image.new("RGB", image_px, "white")))
    image.set_matrix(pdfium.PdfMatrix().scale(*page_pt))
    page.insert_obj(image)
    page.gen_content()
    pdf.save(path)
    pdf.close()
    return path


def write_png(path: Path) -> Path:
    Image.new("RGB", (4, 4), "white").save(path)
    return path


@pytest.fixture
def text_pdf(tmp_path: Path) -> Path:
    return write_pdf(tmp_path / "invoice.pdf", ["ACME STORES", "Widget 2 x 10.00 20.00", "TOTAL 28.84"])


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    return write_pdf(tmp_path / "blank.pdf", None)


@pytest.fixture
def scan_pdf(tmp_path: Path) -> Path:
    return write_scan_pdf(tmp_path / "scan.pdf")


@pytest.fixture
def png(tmp_path: Path) -> Path:
    return write_png(tmp_path / "receipt.png")
