from app.eval.schemas import Document
from app.rag.types import Chunk


def chunk_document(doc: Document, size: int = 120, overlap: int = 20) -> list[Chunk]:
    """Sliding word window. Overlap keeps facts that straddle a boundary retrievable."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    words = doc.text.split()
    chunks: list[Chunk] = []
    step = size - overlap
    for start in range(0, max(len(words), 1), step):
        piece = words[start : start + size]
        if not piece:
            break
        chunks.append(Chunk(id=f"{doc.id}:{len(chunks)}", doc_id=doc.id, text=" ".join(piece)))
        if start + size >= len(words):
            break
    return chunks


def chunk_documents(docs: list[Document], size: int = 120, overlap: int = 20) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, size, overlap)]
