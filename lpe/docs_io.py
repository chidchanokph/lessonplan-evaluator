"""Read lesson plans from uploaded files (.txt, .md, .docx, .pdf) into plain text."""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path

SUPPORTED = (".txt", ".md", ".docx", ".pdf")


def _decode(data: bytes) -> str:
    # utf-8 first; cp874 (= TIS-620 + extras) is common for Thai files from Windows
    for enc in ("utf-8-sig", "cp874"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _docx_text(data: bytes) -> str:
    """Paragraphs and tables in document order (tables are common in Thai plans)."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(io.BytesIO(data))
    out: list[str] = []
    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            out.append(Paragraph(el, doc).text)
        elif tag == "tbl":
            for row in Table(el, doc).rows:
                cells: list[str] = []
                for c in row.cells:            # merged cells repeat: keep once
                    t = c.text.strip()
                    if t and (not cells or cells[-1] != t):
                        cells.append(t)
                if cells:
                    out.append(" | ".join(cells))
            out.append("")
    return "\n".join(out)


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def clean_text(text: str) -> str:
    """NFC-normalise, drop NULs, trim trailing spaces and collapse 3+ blank lines."""
    text = unicodedata.normalize("NFC", text).replace("\x00", "").replace("\r\n", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def read_plan(filename: str, data: bytes) -> str:
    """Extract plain text from an uploaded lesson plan file."""
    ext = Path(filename).suffix.lower()
    if ext in (".txt", ".md"):
        text = _decode(data)
    elif ext == ".docx":
        text = _docx_text(data)
    elif ext == ".pdf":
        text = _pdf_text(data)
    else:
        raise ValueError(f"unsupported file type {ext!r}; use one of {SUPPORTED}")
    return clean_text(text)
