"""OCR engines behind one interface, so they can be swapped and compared.

Every engine turns an image into text boxes with positions as fractions of the
image size. `ocr_text` then groups the boxes into rows (item name, MRP, qty and
amount on one line), so all engines share the same layout logic.

Engines:
- `rapidocr`: PaddleOCR models on ONNX Runtime; any OS (the default).
- `apple`: Apple Vision via a small Swift program; macOS only.
- `none`: no OCR.
"""

import hashlib
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol

from PIL import Image, ImageOps

DEFAULT_ENGINE = "rapidocr"


@dataclass(frozen=True)
class TextBox:
    text: str
    left: float  # left edge, 0 (left of image) .. 1 (right)
    middle: float  # vertical centre, 0 (top of image) .. 1 (bottom)
    height: float  # box height as a fraction of the image height


class OcrEngine(Protocol):
    name: str

    def boxes(self, path: Path) -> list[TextBox] | None:
        """Text boxes found in the image, or None if the engine is unavailable or failed."""
        ...


def group_rows(boxes: list[TextBox]) -> str:
    """Join boxes into lines: boxes whose centres are within ~half a box height share a row."""
    rows: list[list[TextBox]] = []
    for box in sorted(boxes, key=lambda b: b.middle):
        if rows and abs(rows[-1][0].middle - box.middle) < box.height * 0.6:
            rows[-1].append(box)
        else:
            rows.append([box])
    return "\n".join("   ".join(b.text for b in sorted(row, key=lambda b: b.left)) for row in rows)


def ocr_text(path: Path, engine: OcrEngine) -> str | None:
    boxes = engine.boxes(path)
    if not boxes:
        return None
    return group_rows(boxes)


# --- RapidOCR ------------------------------------------------------------------------


class RapidOcrEngine:
    name = "rapidocr"
    _reader: ClassVar[Any] = None  # loading the models takes a moment; share one reader

    def boxes(self, path: Path) -> list[TextBox] | None:
        try:
            from rapidocr import RapidOCR
        except ImportError:  # pragma: no cover (rapidocr is a dependency; kept for slim installs)
            return None
        if RapidOcrEngine._reader is None:
            RapidOcrEngine._reader = RapidOCR()
        result = RapidOcrEngine._reader(str(path))
        if result.boxes is None:
            return []
        height, width = result.img.shape[:2]
        found = []
        for corners, text in zip(result.boxes.tolist(), result.txts, strict=True):
            xs, ys = [x for x, _ in corners], [y for _, y in corners]
            found.append(
                TextBox(
                    text=text,
                    left=min(xs) / width,
                    middle=(min(ys) + max(ys)) / 2 / height,
                    height=(max(ys) - min(ys)) / height,
                )
            )
        return found


# --- Apple Vision ----------------------------------------------------------------------

OCR_SOURCE = Path(__file__).with_name("ocr.swift")
CACHE_DIR = Path.home() / ".cache" / "ledger-ai"

# Apple Vision skips small, faint print. Messaging apps cap the long side of a
# photo (WhatsApp: 1600 px), so long receipts arrive as narrow as ~260 px.
MIN_OCR_WIDTH = 800


def _swift_binary() -> Path | None:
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


def prepare_for_ocr(path: Path, workdir: Path) -> Path:
    """Enlarge narrow photos and boost their contrast so Apple Vision can read small print.

    Returns the image to run OCR on: a processed copy in `workdir`, or `path`
    itself when the photo is wide enough or can't be opened.
    """
    try:
        with Image.open(path) as image:
            if image.width >= MIN_OCR_WIDTH:
                return path
            scale = math.ceil(MIN_OCR_WIDTH / image.width)
            grey = ImageOps.autocontrast(ImageOps.grayscale(image), cutoff=1)
            enlarged = grey.resize((image.width * scale, image.height * scale), Image.Resampling.LANCZOS)
    except OSError:
        return path
    out = workdir / "ocr-input.png"
    enlarged.save(out)
    return out


def _parse_box(line: str) -> TextBox | None:
    """One line of ocr.swift output: left, middle, height (fractions) and text, tab-separated."""
    parts = line.split("\t", 3)
    if len(parts) != 4:
        return None
    left, middle, height, text = parts
    return TextBox(text=text, left=float(left), middle=float(middle), height=float(height))


class AppleVisionEngine:
    name = "apple"

    def boxes(self, path: Path) -> list[TextBox] | None:
        binary = _swift_binary()
        if binary is None:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            image = prepare_for_ocr(path, Path(tmp))
            try:
                result = subprocess.run([str(binary), str(image)], capture_output=True, text=True, timeout=120)
            except subprocess.TimeoutExpired:
                return None
        if result.returncode != 0:
            return None
        return [box for line in result.stdout.splitlines() if (box := _parse_box(line))]


# --- No OCR ------------------------------------------------------------------------------


class NoOcrEngine:
    name = "none"

    def boxes(self, path: Path) -> list[TextBox] | None:
        return None


ENGINES: dict[str, type[OcrEngine]] = {
    RapidOcrEngine.name: RapidOcrEngine,
    AppleVisionEngine.name: AppleVisionEngine,
    NoOcrEngine.name: NoOcrEngine,
}


def get_engine(name: str) -> OcrEngine:
    try:
        return ENGINES[name]()
    except KeyError:
        raise ValueError(f"unknown OCR engine {name!r}; choose from {', '.join(ENGINES)}") from None
