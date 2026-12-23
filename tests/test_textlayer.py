"""Document text: PDF text layer for real, OCR with the Swift compiler and binary faked."""

import subprocess
from types import SimpleNamespace

import pytest

from ledger_ai import textlayer
from ledger_ai.textlayer import document_text, ocr_text, pdf_text


def test_pdf_text_layer(text_pdf):
    text = pdf_text(text_pdf)
    assert text.startswith("--- page 1 ---")
    assert "TOTAL 28.84" in text


def test_blank_pdf_has_no_text(blank_pdf):
    assert pdf_text(blank_pdf) == ""


# --- OCR: compile once, cache, run --------------------------------------------------


@pytest.fixture
def ocr_env(monkeypatch, tmp_path):
    """Fake swiftc and the OCR binary; record every subprocess call."""
    calls = []
    state = SimpleNamespace(calls=calls, returncode=0, stdout="  OCR TEXT \n", swiftc="/usr/bin/swiftc")

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == state.swiftc:
            (tmp_path / "cache" / cmd[-1].rsplit("/", 1)[-1]).touch()  # "compile" the binary
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.CompletedProcess(cmd, state.returncode, stdout=state.stdout)

    monkeypatch.setattr(textlayer, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(textlayer.shutil, "which", lambda name: state.swiftc)
    monkeypatch.setattr(textlayer.subprocess, "run", fake_run)
    return state


def test_ocr_compiles_once_then_reuses_binary(ocr_env, png):
    assert ocr_text(png) == "OCR TEXT"
    assert ocr_text(png) == "OCR TEXT"
    compiles = [c for c in ocr_env.calls if c[0] == ocr_env.swiftc]
    assert len(compiles) == 1
    assert ocr_env.calls[-1][-1] == str(png)


def test_ocr_failure_returns_none(ocr_env, png):
    ocr_env.returncode = 1
    assert ocr_text(png) is None


def test_ocr_without_swift(ocr_env, png):
    ocr_env.swiftc = None
    assert ocr_text(png) is None
    assert ocr_env.calls == []


# --- document_text: choose the source by file type -------------------------------------


def test_document_text_for_pdf(text_pdf, blank_pdf):
    doc = document_text(text_pdf)
    assert doc.source == "pdf" and "ACME STORES" in doc.text
    assert document_text(blank_pdf) is None


def test_document_text_for_photo(ocr_env, png):
    doc = document_text(png)
    assert doc.source == "ocr" and doc.text == "OCR TEXT"
    ocr_env.stdout = "   "
    assert document_text(png) is None


# --- OCR failures fall back to no text ---------------------------------------------------


def ocr_failing_with(monkeypatch, tmp_path, error_for):
    """Fake swiftc and the OCR binary; `error_for(cmd)` returns an exception to raise, or None."""

    def fake_run(cmd, **kwargs):
        if error := error_for(cmd):
            raise error
        (tmp_path / cmd[-1].rsplit("/", 1)[-1]).touch()
        return subprocess.CompletedProcess(cmd, 0, stdout="text")

    monkeypatch.setattr(textlayer, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(textlayer.shutil, "which", lambda name: "/usr/bin/swiftc")
    monkeypatch.setattr(textlayer.subprocess, "run", fake_run)


def test_ocr_timeout_means_no_text(monkeypatch, tmp_path, png):
    ocr_failing_with(
        monkeypatch, tmp_path, lambda cmd: None if "swiftc" in cmd[0] else subprocess.TimeoutExpired(cmd, 120)
    )
    assert ocr_text(png) is None


def test_failed_ocr_compile_means_no_text(monkeypatch, tmp_path, png):
    ocr_failing_with(
        monkeypatch, tmp_path, lambda cmd: subprocess.CalledProcessError(1, cmd) if "swiftc" in cmd[0] else None
    )
    assert ocr_text(png) is None
