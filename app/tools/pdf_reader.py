"""
tools/pdf_reader.py
-------------------
PDF text extraction using pdfplumber.
Extracts text page by page, cleans it, and returns
a single string ready for the RAG pipeline.
"""

import io
import pdfplumber
from app.core.logger import logger
from app.core.exceptions import FileReadError, EmptyFileError


def extract_text_from_pdf_bytes(file_bytes: bytes, filename: str = "") -> str:
    """
    Extract all text from a PDF given its raw bytes.

    Args:
        file_bytes: Raw bytes from FastAPI UploadFile.read()
        filename:   Original filename for error messages.

    Returns:
        Extracted text as a single string.

    Raises:
        FileReadError:  If PDF cannot be parsed.
        EmptyFileError: If PDF has no extractable text.
    """
    try:
        text_pages = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            total_pages = len(pdf.pages)
            logger.info(f"pdf_reader | file={filename} | pages={total_pages}")

            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    cleaned = _clean_text(page_text)
                    if cleaned:
                        text_pages.append(f"[Page {i+1}]\n{cleaned}")

        if not text_pages:
            raise EmptyFileError(filename or "PDF file")

        full_text = "\n\n".join(text_pages)
        word_count = len(full_text.split())
        logger.info(f"pdf_reader | extracted {word_count} words from {total_pages} pages")
        return full_text

    except (EmptyFileError, FileReadError):
        raise
    except Exception as e:
        raise FileReadError(f"Could not parse PDF '{filename}': {str(e)}")


def get_pdf_metadata(file_bytes: bytes) -> dict:
    """
    Extract metadata from a PDF (title, author, pages, etc.)
    Returns a dict — values may be None if not set in the PDF.
    """
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            meta = pdf.metadata or {}
            return {
                "pages":    len(pdf.pages),
                "title":    meta.get("Title",    ""),
                "author":   meta.get("Author",   ""),
                "subject":  meta.get("Subject",  ""),
                "creator":  meta.get("Creator",  ""),
            }
    except Exception:
        return {"pages": 0, "title": "", "author": "", "subject": "", "creator": ""}


def _clean_text(text: str) -> str:
    """Remove excessive whitespace and blank lines from extracted text."""
    lines   = text.splitlines()
    cleaned = [line.strip() for line in lines if line.strip()]
    return " ".join(cleaned)