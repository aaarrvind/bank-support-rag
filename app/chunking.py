"""Load markdown help-centre articles and split them into retrievable chunks.

Strategy (deliberately simple, so you can improve it in Milestone 7):
1. Split each article on `## ` / `### ` headings, so a chunk stays on one topic.
2. Prefix every chunk with "Article title > Section heading" so the chunk still
   makes sense on its own once it is pulled out of the article.
3. If a section is longer than `max_chars`, split it on paragraph boundaries
   with a small character overlap between consecutive pieces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    doc_id: str  # file stem, e.g. "card-freeze-lost-card"
    title: str
    text: str
    source: str  # path or URL


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    source: str


_HEADING = re.compile(r"^(#{2,3})\s+(.*)$", re.MULTILINE)


def load_markdown_docs(data_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(Path(data_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title_match = re.search(r"^#\s+(.*)$", raw, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else path.stem
        source_match = re.search(r"^Source:\s*(\S+)", raw, re.MULTILINE)
        source = source_match.group(1) if source_match else str(path.name)
        docs.append(Document(doc_id=path.stem, title=title, text=raw, source=source))
    return docs


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading, body) pairs. Text before the first heading gets heading 'Overview'."""
    matches = list(_HEADING.finditer(text))
    sections = []
    preamble = text[: matches[0].start()] if matches else text
    # Drop the H1 title and Source: lines from the preamble; they are metadata.
    preamble = re.sub(r"^#\s+.*$|^Source:.*$", "", preamble, flags=re.MULTILINE).strip()
    if preamble:
        sections.append(("Overview", preamble))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            sections.append((m.group(2).strip(), body))
    return sections


def _split_long(body: str, max_chars: int, overlap: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    pieces, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > max_chars:
            pieces.append(current)
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    # A single giant paragraph can still exceed max_chars; hard-wrap it.
    out = []
    for p in pieces:
        while len(p) > max_chars:
            out.append(p[:max_chars])
            p = p[max_chars - overlap :]
        out.append(p)
    return out


def chunk_document(doc: Document, max_chars: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks = []
    for s_idx, (heading, body) in enumerate(_split_sections(doc.text)):
        for p_idx, piece in enumerate(_split_long(body, max_chars, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{s_idx}.{p_idx}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=heading,
                    text=f"{doc.title} > {heading}\n{piece}",
                    source=doc.source,
                )
            )
    return chunks
