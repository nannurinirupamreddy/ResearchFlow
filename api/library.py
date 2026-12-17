"""The document library behind the API: PDFs on disk, chunked and indexed with BM25.

Chunking matches the retrieval eval exactly (1,000-character chunks, 200
overlap), and BM25 is the retriever the eval picked (96.9% Recall@4 on the 32
labeled questions in eval/questions.json), so the API serves what was measured.
BM25 also needs no API key, so search works offline.
"""
from __future__ import annotations

import io
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from rank_bm25 import BM25Okapi

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")


class UploadError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class Chunk:
    file: str
    page: int  # 1-based, as a reader would cite it
    text: str


def safe_filename(name: str) -> str:
    """Keep only the base name and plain characters, so an upload named
    '../../etc/x.pdf' can never be written outside the library folder."""
    base = Path(name.replace("\\", "/")).name
    base = SAFE_NAME.sub("_", base).strip(" .")
    if not base.lower().endswith(".pdf") or len(base) < 5:
        raise UploadError(415, "only .pdf files are accepted")
    return base[:120]


class Library:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        self._lock = threading.Lock()
        self.chunks: list[Chunk] = []
        self.pages: dict[str, int] = {}
        self.index: BM25Okapi | None = None
        self.reload()

    def _read(self, data: bytes, name: str) -> list[Chunk]:
        reader = PdfReader(io.BytesIO(data))
        out = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            for piece in self.splitter.split_text(text):
                out.append(Chunk(file=name, page=i + 1, text=piece))
        self.pages[name] = len(reader.pages)
        return out

    def reload(self) -> None:
        with self._lock:
            self.pages = {}
            chunks: list[Chunk] = []
            for path in sorted(self.folder.glob("*.pdf")):
                chunks += self._read(path.read_bytes(), path.name)
            self._set(chunks)

    def _set(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.index = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None

    def documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.file] = counts.get(c.file, 0) + 1
        return [{"file": f, "pages": n, "chunks": counts.get(f, 0)} for f, n in sorted(self.pages.items())]

    def add(self, filename: str, data: bytes) -> dict:
        name = safe_filename(filename)
        if len(data) > MAX_UPLOAD_BYTES:
            raise UploadError(413, f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        if not data.startswith(b"%PDF-"):
            raise UploadError(415, "file is not a PDF")
        try:
            new_chunks = self._read(data, name)
        except (PdfReadError, ValueError, KeyError) as e:
            self.pages.pop(name, None)
            raise UploadError(422, f"could not read PDF: {e}") from None
        if not new_chunks:
            self.pages.pop(name, None)
            raise UploadError(422, "PDF has no extractable text (scanned images are not supported)")
        with self._lock:
            target = self.folder / name
            if target.exists():
                raise UploadError(409, f"{name} is already in the library")
            target.write_bytes(data)
            self._set(self.chunks + new_chunks)
        return {"file": name, "pages": self.pages[name], "chunks": len(new_chunks)}

    def search(self, query: str, k: int = 4) -> list[dict]:
        if not self.index:
            return []
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [{"file": self.chunks[i].file, "page": self.chunks[i].page,
                 "score": round(float(scores[i]), 3), "text": self.chunks[i].text}
                for i in ranked if scores[i] > 0]
