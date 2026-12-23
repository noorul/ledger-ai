"""OCR engines and row grouping. No real OCR runs: RapidOCR and the Swift tool are faked."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ledger_ai import ocr
from ledger_ai.ocr import (
    AppleVisionEngine,
    NoOcrEngine,
    RapidOcrEngine,
    TextBox,
    get_engine,
    group_rows,
    ocr_text,
)

# --- grouping boxes into rows ---------------------------------------------------------


def test_boxes_on_the_same_line_form_one_row_left_to_right():
    boxes = [
        TextBox("248.85", left=0.7, middle=0.101, height=0.01),
        TextBox("ONION", left=0.05, middle=0.100, height=0.01),
        TextBox("75.00", left=0.4, middle=0.099, height=0.01),
        TextBox("HEAVEN GREENS", left=0.3, middle=0.02, height=0.01),
    ]
    assert group_rows(boxes) == "HEAVEN GREENS\nONION   75.00   248.85"


def test_boxes_further_apart_than_half_a_line_are_separate_rows():
    boxes = [TextBox("a", 0.1, 0.100, 0.01), TextBox("b", 0.1, 0.107, 0.01)]
    assert group_rows(boxes) == "a\nb"


class FakeEngine:
    name = "fake"

    def __init__(self, boxes):
        self.result = boxes

    def boxes(self, path):
        return self.result


@pytest.mark.parametrize("boxes", [None, []])
def test_no_boxes_means_no_text(png, boxes):
    assert ocr_text(png, FakeEngine(boxes)) is None


def test_ocr_text_groups_engine_boxes(png):
    assert ocr_text(png, FakeEngine([TextBox("TOTAL", 0.1, 0.5, 0.01)])) == "TOTAL"


# --- choosing an engine ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "engine"), [("rapidocr", RapidOcrEngine), ("apple", AppleVisionEngine), ("none", NoOcrEngine)]
)
def test_engines_by_name(name, engine):
    assert isinstance(get_engine(name), engine) and get_engine(name).name == name


def test_unknown_engine():
    with pytest.raises(ValueError, match="unknown OCR engine 'tesseract'; choose from rapidocr, apple, none"):
        get_engine("tesseract")


def test_no_ocr_engine(png):
    assert NoOcrEngine().boxes(png) is None


# --- RapidOCR (fake reader) ---------------------------------------------------------------


@pytest.fixture
def fake_rapidocr(monkeypatch):
    """Replace the rapidocr package with a reader that returns `state.result`."""
    state = SimpleNamespace(created=0, result=None, paths=[])

    class RapidOCR:
        def __init__(self):
            state.created += 1

        def __call__(self, path):
            state.paths.append(path)
            return state.result

    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=RapidOCR))
    monkeypatch.setattr(RapidOcrEngine, "_reader", None)
    return state


def rapid_result(boxes, texts, width=200, height=100):
    return SimpleNamespace(
        boxes=None if boxes is None else np.array(boxes, dtype=float),
        txts=texts,
        img=np.zeros((height, width, 3)),
    )


def test_rapidocr_boxes_are_converted_to_fractions(fake_rapidocr, png):
    corners = [[20, 10], [60, 8], [60, 18], [20, 20]]  # pixels, slightly tilted
    fake_rapidocr.result = rapid_result([corners], ("ONION",))
    [box] = RapidOcrEngine().boxes(png)
    assert box == TextBox("ONION", left=0.1, middle=0.14, height=0.12)
    assert fake_rapidocr.paths == [str(png)]


def test_rapidocr_reader_is_created_once(fake_rapidocr, png):
    fake_rapidocr.result = rapid_result(None, None)
    assert RapidOcrEngine().boxes(png) == []  # nothing found on the image
    RapidOcrEngine().boxes(png)
    assert fake_rapidocr.created == 1


# --- Apple Vision (fake swiftc and OCR tool) --------------------------------------------------


@pytest.fixture
def apple_env(monkeypatch, tmp_path):
    """Fake swiftc and the compiled tool; record every subprocess call."""
    calls = []
    state = SimpleNamespace(
        calls=calls,
        returncode=0,
        stdout="0.10\t0.20\t0.01\tONION\n0.70\t0.20\t0.01\t248.85\nmalformed line\n",
        swiftc="/usr/bin/swiftc",
        seen=None,
        error=None,
    )

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == state.swiftc:
            if isinstance(state.error, subprocess.CalledProcessError):
                raise state.error
            (tmp_path / "cache" / cmd[-1].rsplit("/", 1)[-1]).touch()  # "compile" the tool
            return subprocess.CompletedProcess(cmd, 0)
        if isinstance(state.error, subprocess.TimeoutExpired):
            raise state.error
        try:  # what the tool would have been given
            with Image.open(cmd[-1]) as image:
                state.seen = (image.size, image.mode)
        except OSError:
            state.seen = "unreadable"
        return subprocess.CompletedProcess(cmd, state.returncode, stdout=state.stdout)

    monkeypatch.setattr(ocr, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(ocr.shutil, "which", lambda name: state.swiftc)
    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    return state


def test_apple_compiles_once_and_parses_boxes(apple_env, png):
    engine = AppleVisionEngine()
    assert engine.boxes(png) == [TextBox("ONION", 0.1, 0.2, 0.01), TextBox("248.85", 0.7, 0.2, 0.01)]
    engine.boxes(png)
    assert [c[0] for c in apple_env.calls].count(apple_env.swiftc) == 1
    assert ocr_text(png, engine) == "ONION   248.85"


def test_apple_tool_failure(apple_env, png):
    apple_env.returncode = 1
    assert AppleVisionEngine().boxes(png) is None


def test_apple_without_swift(apple_env, png):
    apple_env.swiftc = None
    assert AppleVisionEngine().boxes(png) is None
    assert apple_env.calls == []


def test_apple_timeout_means_no_text(apple_env, png):
    apple_env.error = subprocess.TimeoutExpired("ocr", 120)
    assert AppleVisionEngine().boxes(png) is None


def test_apple_failed_compile_means_no_text(apple_env, png):
    apple_env.error = subprocess.CalledProcessError(1, "swiftc")
    assert AppleVisionEngine().boxes(png) is None


def test_narrow_photo_is_enlarged_for_apple(apple_env, tmp_path):
    photo = tmp_path / "long-receipt.jpeg"
    Image.new("RGB", (200, 1000), "white").save(photo)
    AppleVisionEngine().boxes(photo)
    assert apple_env.seen == ((800, 4000), "L")  # 4x, greyscale
    assert not Path(apple_env.calls[-1][-1]).exists()  # the enlarged copy is cleaned up


def test_wide_photo_is_used_as_is(apple_env, tmp_path):
    photo = tmp_path / "wide.png"
    Image.new("RGB", (1000, 500), "white").save(photo)
    AppleVisionEngine().boxes(photo)
    assert apple_env.calls[-1][-1] == str(photo) and apple_env.seen == ((1000, 500), "RGB")


def test_unreadable_image_is_passed_as_is(apple_env, tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    AppleVisionEngine().boxes(broken)
    assert apple_env.calls[-1][-1] == str(broken) and apple_env.seen == "unreadable"
