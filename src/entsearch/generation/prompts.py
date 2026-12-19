from entsearch.generation.citations import REFUSAL
from entsearch.schema import ScoredChunk

SYSTEM = f"""You answer questions for employees using only the company documents provided in <context>.

Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- After each sentence that uses a fact, cite the chunk it came from as [chunk_id], copying the id exactly as shown in the <chunk id="..."> tag. Cite several chunks if needed, like [a::0][b::2].
- If the documents disagree, say so, cite both, and prefer the newer one when dates are shown.
- If the context does not contain the answer, reply with exactly: "{REFUSAL}" and nothing else.
- Be concise: answer in a few sentences or a short list."""


def format_context(chunks: list[ScoredChunk]) -> str:
    parts = []
    for sc in chunks:
        c = sc.chunk
        meta = " ".join(f'{k}="{v}"' for k, v in c.metadata.items() if k in ("author", "created_at", "channel"))
        parts.append(f'<chunk id="{c.chunk_id}" source="{c.source_type}" title="{c.title}" {meta}>\n{c.text}\n</chunk>')
    return "<context>\n" + "\n\n".join(parts) + "\n</context>"


def user_prompt(question: str, chunks: list[ScoredChunk]) -> str:
    return f"{format_context(chunks)}\n\nQuestion: {question}"
