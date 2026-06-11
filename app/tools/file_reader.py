import os
from app.core.exceptions import FileReadError, EmptyFileError, UnsupportedFileTypeError
from app.core.logger import logger


def read_upload_bytes(file_bytes: bytes, filename: str = "") -> str:
    try:
        text = file_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        raise FileReadError(f"Cannot decode '{filename}'. Must be UTF-8 plain text.")
    if not text:
        raise EmptyFileError(filename)
    logger.debug(f"file_reader | decoded '{filename}' | {len(text.split())} words")
    return text


def read_file_from_disk(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    _, ext = os.path.splitext(file_path)
    if ext.lower() != ".txt":
        raise UnsupportedFileTypeError(ext)
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    if not content:
        raise EmptyFileError(os.path.basename(file_path))
    return content