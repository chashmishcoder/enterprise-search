from entsearch.chunking import fixed_chunks, n_tokens, recursive_chunks, structure_chunks
from entsearch.schema import Document


def doc(src, text):
    return Document("d1", src, "T", text)


def test_chunk_ids_map_to_doc():
    cs = fixed_chunks(doc("confluence", "word " * 600), size=256, overlap=32)
    assert all(c.doc_id == "d1" and c.chunk_id.startswith("d1::") for c in cs)
    assert all(n_tokens(c.text) <= 256 for c in cs)


def test_recursive_respects_size():
    text = "\n\n".join(["sentence one. sentence two. " * 30] * 5)
    assert all(n_tokens(c.text) <= 128 for c in recursive_chunks(doc("x", text), size=128))


def test_slack_thread_stays_whole():
    text = "alice: hi\nbob: hello\nalice: question about leave"
    assert len(structure_chunks(doc("slack", text), size=512)) == 1


def test_wiki_splits_on_headings():
    text = "# A\nfirst section\n\n# B\nsecond section"
    cs = structure_chunks(doc("confluence", text), size=512)
    assert [c.text.splitlines()[0] for c in cs] == ["# A", "# B"]
