"""Load Enterprise RAG Bench (or the tiny sample corpus) into Documents.

EnterpriseRAG-Bench (https://github.com/onyx-dot-app/EnterpriseRAG-Bench) ships documents as
flattened JSON key/value records inside per-source zips (``<source>_slice_<N>.zip``) and
questions as ``questions.jsonl`` with fields: question_id, question_type, source_types,
question, expected_doc_ids, gold_answer, answer_facts.

The exact document field names differ per source, so ``_normalize`` maps them with a list of
candidate keys. After you download the data, run ``python scripts/inspect_data.py`` once and
adjust the candidate lists below if a source puts its text somewhere else.
"""
from __future__ import annotations

import json
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from entsearch.schema import Document, Question

ID_KEYS = ["doc_id", "document_id", "id", "dsid"]
TITLE_KEYS = ["title", "subject", "name", "summary", "semantic_identifier"]
TEXT_KEYS = ["content", "text", "body", "message", "messages", "description", "sections"]
SOURCE_KEYS = ["source_type", "source", "type"]
META_KEYS = {
    "author": ["author", "reporter", "from", "creator", "owner"],
    "created_at": ["created_at", "date", "timestamp", "updated_at", "last_updated"],
    "channel": ["channel", "space", "project", "channel_name", "folder", "repo"],
    "url": ["url", "link", "permalink"],
}


def _first(record: dict[str, Any], keys: list[str]) -> Any:
    for k in keys:
        if k in record and record[k] not in (None, "", []):
            return record[k]
    return None


def _to_text(value: Any) -> str:
    """Flatten nested message lists / sections into readable text, keeping structure."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n\n".join(_to_text(v) for v in value)
    if isinstance(value, dict):
        # e.g. a Slack message {"user": "...", "text": "..."} or a section {"heading", "text"}
        who = value.get("user") or value.get("author") or value.get("heading") or ""
        body = _first(value, TEXT_KEYS) or ""
        return f"{who}: {_to_text(body)}" if who else _to_text(body)
    return str(value)


def _field_text(name: str, value: Any) -> str:
    body = _to_text(value)
    return f"{name.replace('_', ' ').capitalize()}:\n{body}" if body.strip() else ""


def _date_of(record: dict[str, Any]) -> str | None:
    d = _first(record, META_KEYS["created_at"] + ["first_message_ts"])
    if d is None:
        return None
    s = str(d)
    if s.isdigit() and len(s) >= 9:  # unix seconds (Slack thread_ts)
        from datetime import datetime, timedelta, timezone

        # epoch + timedelta instead of fromtimestamp: same result, but Windows' fromtimestamp
        # rejects timestamps past year 3000 (OSError 22), which some ERB records have.
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        return (epoch + timedelta(seconds=int(s))).strftime("%Y-%m-%d")
    return s[:10]


def _normalize(record: dict[str, Any], source_hint: str | None = None) -> Document | None:
    """EnterpriseRAG-Bench records say which fields hold the title and the content
    (``title_field_name``, ``content_field_names``) and carry the gold id in ``dataset_doc_uuid``.
    Fall back to guessing for other data."""
    if {"doc_id", "source_type", "text", "metadata"} <= record.keys():  # already normalized
        return Document(**{k: record[k] for k in ("doc_id", "source_type", "title", "text", "metadata")})
    doc_id = record.get("dataset_doc_uuid") or _first(record, ID_KEYS)
    if "content_field_names" in record:
        fields = [f for f in record["content_field_names"] if f in record]
        if len(fields) == 1:
            text = _to_text(record[fields[0]])
        else:
            text = "\n\n".join(t for t in (_field_text(f, record[f]) for f in fields) if t)
        title = record.get(record.get("title_field_name", ""), "")
    else:
        text = _to_text(_first(record, TEXT_KEYS))
        title = _first(record, TITLE_KEYS) or ""
    if not doc_id or not text.strip():
        return None
    source = (source_hint or _first(record, SOURCE_KEYS) or "unknown").lower()
    meta = {name: _first(record, keys) for name, keys in META_KEYS.items() if name != "created_at"}
    meta["created_at"] = _date_of(record)
    meta = {k: (v if isinstance(v, (str, int, float)) else str(v)) for k, v in meta.items() if v is not None}
    for k in ("acl", "dataset_noise_document"):
        if k in record:
            meta[k] = record[k]
    if record.get("key") and source in ("jira", "linear"):
        title = f"{record['key']}: {title}"
    if source == "slack" and meta.get("channel"):
        title = f"#{meta['channel']} thread"
    return Document(doc_id=str(doc_id), source_type=source, title=str(title), text=text, metadata=meta)


def _records_from_bytes(name: str, data: bytes) -> Iterator[dict[str, Any]]:
    if name.endswith(".jsonl"):
        for line in data.decode("utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
    elif name.endswith(".json"):
        obj = json.loads(data)
        if isinstance(obj, list):
            yield from obj
        elif isinstance(obj, dict):
            yield obj


KNOWN_SOURCES = {"slack", "confluence", "jira", "gmail", "linear", "github", "google_drive",
                 "hubspot", "fireflies"}


def _source_from_name(name: str) -> str | None:
    base = Path(name).name.lower()
    if "_slice_" in base:
        return base.split("_slice_")[0]
    for part in Path(name).parts:
        if part.lower() in KNOWN_SOURCES:
            return part.lower()
    return None


def iter_documents(path: str | Path) -> Iterator[Document]:
    """Yield Documents from a directory of .json/.jsonl files and/or source zip slices."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.rglob("*"))
    for f in files:
        if f.suffix == ".zip":
            hint = _source_from_name(f.name)
            with zipfile.ZipFile(f) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    for rec in _records_from_bytes(info.filename, zf.read(info)):
                        doc = _normalize(rec, hint or _source_from_name(info.filename))
                        if doc:
                            yield doc
        elif f.suffix in (".json", ".jsonl"):
            if f.name in ("questions.jsonl", "extra_questions.jsonl") or f.name.startswith("eval_set"):
                continue
            for rec in _records_from_bytes(f.name, f.read_bytes()):
                doc = _normalize(rec, _source_from_name(str(f.relative_to(path.parent))))
                if doc:
                    yield doc


def load_corpus(
    path: str | Path,
    source_types: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[Document]:
    wanted = {s.lower() for s in source_types} if source_types else None
    docs: list[Document] = []
    for doc in iter_documents(path):
        if wanted and doc.source_type not in wanted:
            continue
        docs.append(doc)
        if limit and len(docs) >= limit:
            break
    return docs


def load_questions(
    path: str | Path,
    source_types: Iterable[str] | None = None,
    question_types: Iterable[str] | None = None,
    corpus_doc_ids: set[str] | None = None,
    limit: int | None = None,
) -> list[Question]:
    """Load questions, optionally keeping only ones answerable from the loaded corpus subset.

    ``corpus_doc_ids``: when you index only some sources, drop answerable questions whose gold
    docs are not all in the index, otherwise recall is unfairly capped.
    """
    wanted_src = {s.lower() for s in source_types} if source_types else None
    wanted_qt = set(question_types) if question_types else None
    out: list[Question] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        q = Question(
            question_id=r["question_id"],
            question=r["question"],
            question_type=r.get("question_type", "basic"),
            gold_answer=r.get("gold_answer", ""),
            expected_doc_ids=r.get("expected_doc_ids") or [],
            answer_facts=r.get("answer_facts") or [],
            source_types=[s.lower() for s in r.get("source_types") or []],
        )
        if wanted_qt and q.question_type not in wanted_qt:
            continue
        if wanted_src and q.answerable and q.source_types and not set(q.source_types) <= wanted_src:
            continue
        if corpus_doc_ids is not None and q.answerable and q.expected_doc_ids:
            if not set(q.expected_doc_ids) <= corpus_doc_ids:
                continue
        out.append(q)
        if limit and len(out) >= limit:
            break
    return out
