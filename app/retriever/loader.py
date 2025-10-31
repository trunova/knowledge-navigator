# app/retriever/loader.py
from typing import List, Dict, Tuple
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import hashlib
import uuid

def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()

def _doc_id(path: Path) -> str:
    stat = path.stat()
    basis = f"{path.resolve()}::{stat.st_size}::{int(stat.st_mtime)}"
    return hashlib.sha1(basis.encode()).hexdigest()

def load_and_chunk(paths: List[str], chunk_size=1000, chunk_overlap=200) -> List[Tuple[str, Dict]]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    out: List[Tuple[str, Dict]] = []
    for p in paths:
        path = Path(p).expanduser().resolve()
        if not path.exists():
            continue

        docid = _doc_id(path)
        ext = path.suffix.lower()

        if ext == ".pdf":
            reader = PdfReader(str(path))
            for page_idx, page in enumerate(reader.pages, start=1):
                raw = page.extract_text() or ""
                if not raw.strip():
                    continue
                chunks = splitter.split_text(raw)
                for i, ch in enumerate(chunks):
                    meta = {
                        "doc_id": docid,
                        "source": str(path),
                        "page": page_idx,
                        "chunk": i,
                        "hash": _sha1(ch),
                    }
                    out.append((ch, meta))
        elif ext in [".md", ".markdown", ".txt"]:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            if not raw.strip():
                continue
            chunks = splitter.split_text(raw)
            for i, ch in enumerate(chunks):
                meta = {
                    "doc_id": docid,
                    "source": str(path),
                    "page": None,
                    "chunk": i,
                    "hash": _sha1(ch),
                }
                out.append((ch, meta))
        else:
            continue

    return out
