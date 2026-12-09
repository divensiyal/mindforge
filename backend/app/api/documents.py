"""Turn uploaded files into plain-text documents. PDFs are parsed server-side;
.txt and .md are decoded as UTF-8."""

import io
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from app.eval.schemas import Document

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_BYTES = 10 * 1024 * 1024
TEXT_SUFFIXES = {".txt", ".md", ".markdown"}


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("encrypted PDFs are not supported")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as e:
        raise ValueError(f"not a readable PDF ({e})") from e
    # One page = one paragraph block, so the chunker keeps page context together.
    text = "\n\n".join(p.strip() for p in pages if p.strip())
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines


@router.post("/parse", response_model=Document)
async def parse(file: UploadFile) -> Document:
    name = Path(file.filename or "document").name
    suffix = Path(name).suffix.lower()
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    try:
        if suffix == ".pdf":
            text = pdf_to_text(data)
        elif suffix in TEXT_SUFFIXES:
            text = data.decode("utf-8", errors="replace")
        else:
            raise ValueError("supported formats: .pdf, .txt, .md")
    except ValueError as e:
        raise HTTPException(422, f"{name}: {e}") from e
    if not text.strip():
        raise HTTPException(422, f"{name}: no extractable text (scanned PDFs need OCR first).")
    return Document(id=Path(name).stem, text=text)
