"""Chunking strategies. Compare them in the eval harness: this is a core design choice.

- fixed:      N tokens with overlap, ignores structure (baseline)
- recursive:  split on paragraphs > lines > sentences > words until under the size limit
- structure:  source-aware. A Slack thread stays whole (split only if huge, by message);
              a wiki page splits by heading section; a Jira ticket keeps summary + description
              together and comments as their own chunks.
"""
from __future__ import annotations

import re
from collections.abc import Callable

from entsearch.schema import Chunk, Document

_TOKEN = re.compile(r"\S+")


def n_tokens(text: str) -> int:
    """Whitespace token count. Cheap and good enough for sizing; swap for a real tokenizer."""
    return len(_TOKEN.findall(text))


def _make(doc: Document, pieces: list[str], extra_meta: list[dict] | None = None) -> list[Chunk]:
    chunks = []
    for i, p in enumerate(p for p in pieces if p.strip()):
        meta = dict(doc.metadata)
        if extra_meta and i < len(extra_meta):
            meta.update(extra_meta[i])
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::{i}",
                doc_id=doc.doc_id,
                source_type=doc.source_type,
                title=doc.title,
                text=p.strip(),
                metadata=meta,
            )
        )
    return chunks


def fixed_chunks(doc: Document, size: int = 256, overlap: int = 32) -> list[Chunk]:
    words = doc.text.split()
    step = max(1, size - overlap)
    pieces = [" ".join(words[i : i + size]) for i in range(0, max(len(words), 1), step)]
    return _make(doc, pieces)


_SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]


def _recursive_split(text: str, size: int, seps: list[str]) -> list[str]:
    if n_tokens(text) <= size or not seps:
        return [text]
    sep, rest = seps[0], seps[1:]
    parts = re.split(sep, text) if sep.startswith("(") else text.split(sep)
    joiner = " " if sep.startswith("(") else sep
    out, buf = [], ""
    for part in parts:
        cand = f"{buf}{joiner}{part}" if buf else part
        if n_tokens(cand) <= size:
            buf = cand
            continue
        if buf:
            out.append(buf)
        if n_tokens(part) > size:
            out.extend(_recursive_split(part, size, rest))
            buf = ""
        else:
            buf = part
    if buf:
        out.append(buf)
    return out


def recursive_chunks(doc: Document, size: int = 256, overlap: int = 0) -> list[Chunk]:
    return _make(doc, _recursive_split(doc.text, size, _SEPARATORS))


_HEADING = re.compile(r"^(#{1,6} .+|h[1-6]\. .+|[A-Z][^\n]{0,80}:)$", re.M)


def _split_sections(text: str) -> list[str]:
    idx = [m.start() for m in _HEADING.finditer(text)]
    if not idx:
        return [text]
    if idx[0] != 0:
        idx = [0] + idx
    return [text[a:b] for a, b in zip(idx, idx[1:] + [len(text)])]


def structure_chunks(doc: Document, size: int = 512, overlap: int = 0) -> list[Chunk]:
    src = doc.source_type
    if src in ("slack", "fireflies"):
        # Keep the conversation whole; if too long, group consecutive messages.
        if n_tokens(doc.text) <= size:
            return _make(doc, [doc.text])
        return _make(doc, _recursive_split(doc.text, size, ["\n", *_SEPARATORS[2:]]))
    if src in ("confluence", "google_drive", "github"):
        pieces: list[str] = []
        for sec in _split_sections(doc.text):
            pieces.extend(_recursive_split(sec, size, _SEPARATORS))
        return _make(doc, pieces)
    if src in ("jira", "linear"):
        head, _, comments = doc.text.partition("\nComments:")
        pieces = _recursive_split(head, size, _SEPARATORS)
        if comments.strip():
            pieces += _recursive_split(comments, size, ["\n\n", "\n", *_SEPARATORS[2:]])
        return _make(doc, pieces)
    return recursive_chunks(doc, size)


STRATEGIES: dict[str, Callable[..., list[Chunk]]] = {
    "fixed": fixed_chunks,
    "recursive": recursive_chunks,
    "structure": structure_chunks,
}


def chunk_corpus(docs: list[Document], strategy: str = "structure", **kw) -> list[Chunk]:
    fn = STRATEGIES[strategy]
    return [c for d in docs for c in fn(d, **kw)]
