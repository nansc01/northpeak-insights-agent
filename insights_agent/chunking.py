"""Split markdown documents into retrievable chunks.

Each chunk keeps its document title and section heading, so a chunk like
"Result: the orange button lifted conversion rate by 18%" still carries the
context "Creative test results > Test CT-07: CTA button color".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    source: str      # file name, used for citations
    title: str       # document title (the # heading)
    heading: str     # section heading (the ## heading)
    text: str        # the content the model reads

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def embed_text(self) -> str:
        """What gets embedded: title and heading add meaning a bare paragraph lacks."""
        return f"{self.title} > {self.heading}\n{self.text}"


def split_markdown(path: Path, max_chars: int = 900) -> list[Chunk]:
    text = path.read_text()
    title_match = re.search(r"^# (.+)$", text, flags=re.M)
    title = title_match.group(1).strip() if title_match else path.stem
    sections = re.split(r"^## ", text, flags=re.M)
    chunks: list[Chunk] = []

    intro = re.sub(r"^# .+$", "", sections[0], flags=re.M).strip()
    parts = [("Overview", intro)] if intro else []
    for sec in sections[1:]:
        heading, _, body = sec.partition("\n")
        parts.append((heading.strip(), body.strip()))

    for heading, body in parts:
        if not body:
            continue
        # Pack paragraphs into chunks up to max_chars; a long section becomes several chunks.
        buf = ""
        for para in re.split(r"\n\s*\n", body):
            para = _unwrap(para)
            if buf and len(buf) + len(para) > max_chars:
                chunks.append(_make(path, title, heading, buf, len(chunks)))
                buf = ""
            buf = f"{buf}\n\n{para}".strip()
        if buf:
            chunks.append(_make(path, title, heading, buf, len(chunks)))
    return chunks


def _unwrap(para: str) -> str:
    """Join hard-wrapped lines into one line, but keep lists and tables line by line."""
    lines = para.splitlines()
    if any(l.lstrip().startswith(("-", "|", "*")) or re.match(r"\s*\d+\.", l) for l in lines):
        return para
    return " ".join(l.strip() for l in lines)


def _make(path: Path, title: str, heading: str, text: str, n: int) -> Chunk:
    return Chunk(chunk_id=f"{path.stem}#{n}", source=path.name, title=title, heading=heading, text=text)


def load_corpus(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(split_markdown(path))
    return chunks
