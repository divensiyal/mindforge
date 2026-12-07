import re

from app.eval.schemas import Document, Passage


def split_passages(doc: Document, max_chars: int = 800) -> list[Passage]:
    """Split on blank lines, then pack paragraphs into passages up to max_chars."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
    passages: list[Passage] = []
    buf = ""
    for para in paragraphs:
        if buf and len(buf) + len(para) + 1 > max_chars:
            passages.append(Passage(doc_id=doc.id, index=len(passages), text=buf))
            buf = para
        else:
            buf = f"{buf}\n{para}".strip()
    if buf:
        passages.append(Passage(doc_id=doc.id, index=len(passages), text=buf))
    return passages
