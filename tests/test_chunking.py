from app.chunking import Document, chunk_document, load_markdown_docs
from app.config import get_settings


def test_loads_sample_corpus():
    docs = load_markdown_docs(get_settings().data_dir)
    assert len(docs) >= 8
    assert all(d.title and d.text for d in docs)


def test_chunks_carry_title_and_section():
    doc = Document("d", "My Title", "# My Title\n\nIntro.\n\n## Fees\nIt costs £5.", "x")
    chunks = chunk_document(doc)
    assert [c.section for c in chunks] == ["Overview", "Fees"]
    assert chunks[1].text.startswith("My Title > Fees")


def test_long_sections_are_split_with_overlap():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    doc = Document("d", "T", f"# T\n\n## Long\n{body}", "x")
    chunks = chunk_document(doc, max_chars=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 + len("T > Long\n") for c in chunks)
