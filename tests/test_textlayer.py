"""Document text: the PDF text layer for real; photos through a fake OCR engine."""

from types import SimpleNamespace

import pypdfium2
import pytest
from conftest import write_scan_pdf
from PIL import Image

from ledger_ai.ocr import TextBox
from ledger_ai.textlayer import MAX_RENDER_PX, document_text, pdf_text, render_scale


class FakeEngine:
    name = "fake"

    def __init__(self, boxes=None):
        self.result = boxes
        self.paths = []
        self.sizes = []

    def boxes(self, path):
        self.paths.append(path)
        with Image.open(path) as image:
            self.sizes.append(image.size)
        return self.result


def test_pdf_text_layer(text_pdf):
    text = pdf_text(text_pdf)
    assert text.startswith("--- page 1 ---")
    assert "TOTAL 28.84" in text


def test_blank_pdf_has_no_text(blank_pdf):
    assert pdf_text(blank_pdf) == ""


def test_pdfs_with_a_text_layer_are_not_ocred(text_pdf):
    engine = FakeEngine([TextBox("ignored", 0, 0, 0.1)])
    doc = document_text(text_pdf, engine)
    assert doc.source == "pdf" and "ACME STORES" in doc.text
    assert engine.paths == []


def test_scanned_pdf_pages_are_ocred(blank_pdf):
    engine = FakeEngine([TextBox("SCANNED TOTAL 28.84", 0.1, 0.5, 0.01)])
    doc = document_text(blank_pdf, engine)
    assert doc.source == "ocr"  # the model is told this text may contain errors
    assert doc.text == "--- page 1 ---\nSCANNED TOTAL 28.84"
    [page_image] = engine.paths
    assert page_image.suffix == ".png" and not page_image.exists()  # rendered to a temp file, then removed


def test_scanned_pdf_without_readable_text(blank_pdf):
    assert document_text(blank_pdf, FakeEngine([])) is None


def test_photos_use_the_ocr_engine(png):
    doc = document_text(png, FakeEngine([TextBox("TOTAL 28", 0.1, 0.5, 0.01)]))
    assert doc.source == "ocr" and doc.text == "TOTAL 28"
    assert document_text(png, FakeEngine([])) is None


# --- rendering scanned pages at their own resolution ------------------------------------


def first_page_scale(path, minimum):
    pdf = pypdfium2.PdfDocument(path)
    try:
        return render_scale(pdf[0], minimum)
    finally:
        pdf.close()


def test_scan_is_rendered_at_the_resolution_of_its_image(scan_pdf):
    assert first_page_scale(scan_pdf, 2) == pytest.approx(604 / 133)


def test_text_pdf_uses_the_minimum_scale(text_pdf):
    assert first_page_scale(text_pdf, 2) == 2


def test_images_shown_with_no_width_are_ignored():
    # pdfium drops such images when writing a PDF, so use a fake page to reach the guard.
    flat_image = SimpleNamespace(
        type=pypdfium2.raw.FPDF_PAGEOBJ_IMAGE, get_bounds=lambda: (10, 0, 10, 720), get_px_size=lambda: (604, 3264)
    )
    page = SimpleNamespace(get_objects=lambda: [flat_image], get_size=lambda: (133, 720))
    assert render_scale(page, 2) == 2


def test_render_size_is_capped(tmp_path):
    huge = write_scan_pdf(tmp_path / "huge.pdf", page_pt=(1000, 1000), image_px=(9000, 9000))
    assert first_page_scale(huge, 2) == pytest.approx(MAX_RENDER_PX / 1000)


def test_scan_is_ocred_at_full_resolution(scan_pdf):
    engine = FakeEngine([TextBox("TOTAL", 0.1, 0.5, 0.01)])
    document_text(scan_pdf, engine)
    [(width, height)] = engine.sizes  # the scan's full resolution, not 399 x 2160 from the page size alone
    assert width == 604 and height == pytest.approx(3264, rel=0.01)
