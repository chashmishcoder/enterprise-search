"""Core data types shared by every stage of the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """One source item: a Slack thread, a Confluence page, a Jira ticket, an email..."""

    doc_id: str
    source_type: str  # slack | confluence | jira | gmail | linear | github | ...
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)  # author, created_at, channel, url, acl...


@dataclass
class Chunk:
    chunk_id: str  # f"{doc_id}::{n}" so a citation always maps back to its document
    doc_id: str
    source_type: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        """Text used for embedding and keyword indexing (title gives useful context)."""
        return f"{self.title}\n{self.text}" if self.title else self.text


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    retriever: str = ""


@dataclass
class Question:
    question_id: str
    question: str
    question_type: str
    gold_answer: str
    expected_doc_ids: list[str]
    answer_facts: list[str] = field(default_factory=list)
    source_types: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.question_type != "info_not_found"


@dataclass
class Answer:
    text: str
    cited_chunk_ids: list[str]
    refused: bool
    invalid_citations: list[str] = field(default_factory=list)  # cited ids not in retrieved context
    raw: str = ""
