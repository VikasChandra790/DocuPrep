import io
import re
from pypdf import PdfReader


def extract_pages_from_pdf(file_bytes: bytes) -> list[dict]:
    """Extracts cleaned text and 1-based page numbers from PDF bytes."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []

    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        # Collapse extra whitespace/newlines into single spaces
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        if cleaned:
            pages.append({"page": idx, "text": cleaned})

    return pages