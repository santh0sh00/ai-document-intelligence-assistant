
from io import BytesIO

from PIL import Image

from src.utils import clean_text

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - optional dependency
    fitz = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional dependency
    PdfReader = None

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional dependency
    pytesseract = None

try:
    from paddleocr import PaddleOCR
except ImportError:  # pragma: no cover - optional dependency
    PaddleOCR = None


_OCR_ENGINE = None


def _get_paddle_ocr():
    global _OCR_ENGINE
    if _OCR_ENGINE is None and PaddleOCR is not None:
        try:
            _OCR_ENGINE = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        except Exception:
            _OCR_ENGINE = False
    return _OCR_ENGINE if _OCR_ENGINE is not False else None


def _ocr_image(image: Image.Image) -> str:
    image_rgb = image.convert("RGB")
    engine = _get_paddle_ocr()
    if engine is not None:
        try:
            result = engine.ocr(image_rgb, cls=True)
            text_blocks = []
            for page in result or []:
                for line in page or []:
                    if not line:
                        continue
                    text = line[1][0] if len(line) > 1 and line[1] else ""
                    if text:
                        text_blocks.append(text)
            if text_blocks:
                return clean_text("\n".join(text_blocks))
        except Exception:
            pass

    if pytesseract is not None:
        try:
            return clean_text(pytesseract.image_to_string(image_rgb))
        except Exception:
            return ""
    return ""


def extract_text_from_image(file_bytes: bytes) -> str:
    image = Image.open(BytesIO(file_bytes))
    return _ocr_image(image)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    if fitz is not None:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        all_text = []

        try:
            for page_number in range(len(doc)):
                page = doc[page_number]
                page_text = page.get_text().strip()

                if page_text:
                    all_text.append(page_text)
                else:
                    pixmap = page.get_pixmap(dpi=300)
                    image = Image.open(BytesIO(pixmap.tobytes("png")))
                    all_text.append(_ocr_image(image))
        finally:
            doc.close()

        return clean_text("\n\n".join(all_text))

    if PdfReader is not None:
        try:
            reader = PdfReader(BytesIO(file_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            return clean_text("\n\n".join(page for page in pages if page))
        except Exception:
            return ""

    return ""


def extract_text(file_bytes: bytes, filename: str) -> str:
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    if lower_name.endswith((".png", ".jpg", ".jpeg")):
        return extract_text_from_image(file_bytes)

    raise ValueError(
        f"Unsupported file type: {filename}. Please upload a PDF, PNG or JPG."
    )
