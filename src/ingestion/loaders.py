"""
Document loaders for the regulatory knowledge base.

Covers the four source categories from the data requirements:
regulatory circulars, internal policies, legal/audit records, and
data-protection rules. Each loader normalizes a raw file into a
`RawDocument` with the metadata the retriever and citation layer
depend on (source id, title, category, published date).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from pypdf import PdfReader


@dataclass
class RawDocument:
    doc_id: str
    text: str
    title: str
    category: str  # circular | policy | audit | data_protection
    source_path: str
    metadata: dict = field(default_factory=dict)


CATEGORY_BY_FOLDER = {
    "circulars": "circular",
    "policies": "policy",
    "audits": "audit",
    "data_protection": "data_protection",
}


def _doc_id_for(path: Path) -> str:
    """Stable id so re-ingesting the same file updates rather than duplicates it."""
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def _infer_category(path: Path, root: Path) -> str:
    try:
        top_level = path.relative_to(root).parts[0]
    except (ValueError, IndexError):
        top_level = ""
    return CATEGORY_BY_FOLDER.get(top_level, "policy")


def load_pdf(path: Path, root: Path) -> RawDocument:
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return RawDocument(
        doc_id=_doc_id_for(path),
        text=text,
        title=path.stem.replace("_", " "),
        category=_infer_category(path, root),
        source_path=str(path),
        metadata={"num_pages": len(reader.pages)},
    )


def load_text(path: Path, root: Path) -> RawDocument:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return RawDocument(
        doc_id=_doc_id_for(path),
        text=text,
        title=path.stem.replace("_", " "),
        category=_infer_category(path, root),
        source_path=str(path),
        metadata={},
    )


LOADERS = {
    ".pdf": load_pdf,
    ".txt": load_text,
    ".md": load_text,
}


def load_directory(source_dir: str) -> Iterator[RawDocument]:
    """Walk `source_dir` and yield a RawDocument per supported file.

    Expected layout (category inferred from top-level folder name):
        data/raw/circulars/...
        data/raw/policies/...
        data/raw/audits/...
        data/raw/data_protection/...
    Unrecognized top-level folders default to "policy".
    """
    root = Path(source_dir)
    if not root.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            path = Path(dirpath) / filename
            loader = LOADERS.get(path.suffix.lower())
            if loader is None:
                continue
            try:
                yield loader(path, root)
            except Exception as exc:  # noqa: BLE001 - surface but don't kill the run
                print(f"[loaders] failed to load {path}: {exc}")
