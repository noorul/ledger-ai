"""Document text: the PDF text layer for real; photos through a fake OCR engine."""

from ledger_ai.ocr import TextBox
from ledger_ai.textlayer import document_text, pdf_text


class FakeEngine:
    name = "fake"

    def __init__(self, boxes=None):
        self.result = boxes
        self.paths = []

    def boxes(self, path):
        self.paths.append(path)
        return self.result


def test_pdf_text_layer(text_pdf):
    text = pdf_text(text_pdf)
    assert text.startswith("--- page 1 ---")
    assert "TOTAL 28.84" in text


def test_blank_pdf_has_no_text(blank_pdf):
    assert pdf_text(blank_pdf) == ""


def test_pdfs_use_the_text_layer_not_ocr(text_pdf, blank_pdf):
    engine = FakeEngine([TextBox("ignored", 0, 0, 0.1)])
    doc = document_text(text_pdf, engine)
    assert doc.source == "pdf" and "ACME STORES" in doc.text
    assert document_text(blank_pdf, engine) is None
    assert engine.paths == []


def test_photos_use_the_ocr_engine(png):
    doc = document_text(png, FakeEngine([TextBox("TOTAL 28", 0.1, 0.5, 0.01)]))
    assert doc.source == "ocr" and doc.text == "TOTAL 28"
    assert document_text(png, FakeEngine([])) is None
