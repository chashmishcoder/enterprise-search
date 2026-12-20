from entsearch.generation.citations import REFUSAL
from entsearch.schema import ScoredChunk

SYSTEM = f"""You answer questions for employees using only the company documents provided in <context>.

Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- After each sentence that uses a fact, cite the chunk it came from as [chunk_id], copying the id exactly as shown in the <chunk id="..."> tag. Cite several chunks if needed, like [a::0][b::2].
- If the documents disagree, say so, cite both, and prefer the newer one when dates are shown.
- If the context does not contain the answer, reply with exactly: "{REFUSAL}" and nothing else.
- Be concise: answer in a few sentences or a short list."""


# v2 (run 27): the error analysis found 14 of 32 answer failures were refusals or "the documents do
# not specify" while a context chunk held the fact. Same rules as v1 except the refusal condition.
SYSTEM_V2 = SYSTEM.replace(
    f'- If the context does not contain the answer, reply with exactly: "{REFUSAL}" and nothing else.',
    "- If any chunk states the fact the question asks for, answer from it and cite it, even when the chunk "
    "words it differently from the question.\n"
    f'- Reply with exactly: "{REFUSAL}" and nothing else only when no chunk is relevant to the question.',
)
assert SYSTEM_V2 != SYSTEM

SYSTEM_PROMPTS = {"v1": SYSTEM, "v2": SYSTEM_V2}


def format_context(chunks: list[ScoredChunk]) -> str:
    parts = []
    for sc in chunks:
        c = sc.chunk
        meta = " ".join(f'{k}="{v}"' for k, v in c.metadata.items() if k in ("author", "created_at", "channel"))
        parts.append(f'<chunk id="{c.chunk_id}" source="{c.source_type}" title="{c.title}" {meta}>\n{c.text}\n</chunk>')
    return "<context>\n" + "\n\n".join(parts) + "\n</context>"


def user_prompt(question: str, chunks: list[ScoredChunk]) -> str:
    return f"{format_context(chunks)}\n\nQuestion: {question}"
