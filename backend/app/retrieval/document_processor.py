"""
Document Processor — RAG Knowledge Base Pipeline
Handles: PDF/text ingestion, extraction, cleaning, chunking, metadata extraction.
Produces structured EvidenceChunk records ready for embedding and vector indexing.
"""

import re
import io
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Supported file types
# ---------------------------------------------------------------------------
SUPPORTED_TYPES = {
    "application/pdf": "pdf",
    "text/plain": "txt",
    "text/markdown": "txt",
}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------
def clean_text(raw: str) -> str:
    """Remove excessive whitespace, control characters, and repeated punctuation."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw)   # control chars
    text = re.sub(r"\r\n|\r", "\n", text)                              # normalize line endings
    text = re.sub(r"\n{3,}", "\n\n", text)                             # collapse blank lines
    text = re.sub(r"[ \t]{2,}", " ", text)                             # collapse spaces
    text = re.sub(r"\.{4,}", "...", text)                              # collapse ellipsis runs
    return text.strip()


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------
def extract_pdf_pages(file_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Extract text from each PDF page using pypdf.
    Returns list of { page_number, text, word_count }.
    Never raises — returns empty list on failure with error note.
    """
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = clean_text(raw)
            pages.append({
                "page_number": i,
                "text": cleaned,
                "word_count": len(cleaned.split()),
            })
        return pages
    except Exception as exc:
        return [{"page_number": 1, "text": f"[PDF extraction failed: {exc}]", "word_count": 0}]


def extract_text_file(file_bytes: bytes) -> List[Dict[str, Any]]:
    """Handle plain-text files as a single 'page'."""
    try:
        raw = file_bytes.decode("utf-8", errors="replace")
        cleaned = clean_text(raw)
        return [{"page_number": 1, "text": cleaned, "word_count": len(cleaned.split())}]
    except Exception as exc:
        return [{"page_number": 1, "text": f"[Text extraction failed: {exc}]", "word_count": 0}]


# ---------------------------------------------------------------------------
# Chunking with overlap
# ---------------------------------------------------------------------------
def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> List[str]:
    """
    Word-level sliding-window chunking.
    chunk_size: number of words per chunk
    overlap:    number of words shared between consecutive chunks
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if len(chunk_words) < 20:          # skip tiny trailing fragments
            break
        chunks.append(" ".join(chunk_words))
    return chunks


def recursive_character_chunking(
    text: str,
    max_chars: int = 1200,
    overlap_chars: int = 180,
) -> List[str]:
    """
    Hierarchical separator-aware chunking (\n\n -> \n -> '. ' -> ' ')
    to preserve clinical paragraph and sentence boundaries.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    separators = ["\n\n", "\n", ". ", " "]
    def _split(segment: str, sep_idx: int) -> List[str]:
        if len(segment) <= max_chars or sep_idx >= len(separators):
            return [segment]
        sep = separators[sep_idx]
        parts = segment.split(sep)
        if len(parts) == 1:
            return _split(segment, sep_idx + 1)
        out: List[str] = []
        buf = ""
        for part in parts:
            candidate = f"{buf}{sep}{part}" if buf else part
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    out.append(buf.strip())
                if len(part) > max_chars:
                    out.extend(_split(part, sep_idx + 1))
                    buf = ""
                else:
                    buf = part
        if buf:
            out.append(buf.strip())
        return out

    raw_chunks = _split(text, 0)
    if overlap_chars <= 0 or len(raw_chunks) <= 1:
        return raw_chunks
    overlapped = [raw_chunks[0]]
    for i in range(1, len(raw_chunks)):
        tail = raw_chunks[i - 1][-overlap_chars:].strip()
        overlapped.append(f"{tail} {raw_chunks[i]}".strip())
    return overlapped


def semantic_chunking(
    text: str,
    similarity_threshold: float = 0.15,
    max_sentences_per_chunk: int = 6,
) -> List[str]:
    """
    Sentence-level semantic breakpoint chunking using TF-IDF cosine similarity
    between consecutive sentences.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) <= 2:
        return [text.strip()] if text.strip() else []

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(stop_words="english")
    try:
        mat = vec.fit_transform(sentences)
    except ValueError:
        return [text.strip()]

    chunks: List[str] = []
    current: List[str] = [sentences[0]]
    for i in range(1, len(sentences)):
        sim = float(cosine_similarity(mat[i - 1], mat[i])[0, 0])
        if (sim < similarity_threshold and len(current) >= 2) or len(current) >= max_sentences_per_chunk:
            chunks.append(" ".join(current))
            current = [sentences[i]]
        else:
            current.append(sentences[i])
    if current:
        chunks.append(" ".join(current))
    return chunks


def extract_section_heading(text: str, fallback: str = "") -> str:
    """Detect markdown or capitalized section heading from chunk start."""
    for line in text.splitlines()[:3]:
        s = line.strip()
        if s.startswith("#"):
            return s.lstrip("#").strip()[:120]
        if 4 <= len(s) <= 80 and s.isupper():
            return s.title()
    return fallback


def compute_document_sha256(file_bytes: bytes) -> str:
    """SHA-256 fingerprint for exact duplicate detection."""
    return hashlib.sha256(file_bytes).hexdigest()


# ---------------------------------------------------------------------------
# Metadata extraction heuristics
# ---------------------------------------------------------------------------
def extract_metadata_heuristics(all_text: str, filename: str) -> Dict[str, Any]:
    """
    Lightweight heuristic pass to infer title, publisher, year from text.
    All results are clearly marked as inferred — never fabricated.
    """
    meta: Dict[str, Any] = {
        "inferred_title": None,
        "inferred_year": None,
        "inferred_publisher": None,
    }

    # Try to extract year (4-digit number between 1990-2030)
    year_match = re.search(r"\b(199[0-9]|200[0-9]|201[0-9]|202[0-9]|2030)\b", all_text[:2000])
    if year_match:
        meta["inferred_year"] = year_match.group(1)

    # Try to extract title from filename
    base = re.sub(r"\.[a-zA-Z]+$", "", filename)
    base = re.sub(r"[_\-]", " ", base).strip()
    if base:
        meta["inferred_title"] = base.title()

    # Well-known publisher pattern matching in first 500 chars
    publishers = {
        "WHO": "World Health Organization (WHO)",
        "World Health Organization": "World Health Organization (WHO)",
        "NIH": "National Institutes of Health (NIH)",
        "CDC": "Centers for Disease Control and Prevention (CDC)",
        "National Health Service": "National Health Service (NHS)",
        "NHS": "National Health Service (NHS)",
        "ICMR": "Indian Council of Medical Research (ICMR)",
        "Ministry of Health": "Ministry of Health and Family Welfare, India",
        "AHA": "American Heart Association (AHA)",
        "ACC": "American College of Cardiology (ACC)",
        "AHRQ": "Agency for Healthcare Research and Quality (AHRQ)",
    }
    snippet = all_text[:1000]
    for key, full_name in publishers.items():
        if key in snippet:
            meta["inferred_publisher"] = full_name
            break

    return meta


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------
def process_document(
    file_bytes: bytes,
    filename: str,
    content_type: str,
    document_title: str,
    publisher: str = "",
    publication_date: str = "",
    source_url: str = "",
    document_type: str = "UPLOADED",
    chunk_size: int = 400,
    overlap: int = 80,
    chunk_strategy: str = "recursive",
    doc_version: str = "1.0",
    existing_hashes: Optional[set] = None,
) -> Dict[str, Any]:
    """
    Full RAG ingestion pipeline for a single document.

    Returns:
        {
          "pages": [...],
          "chunks": [
            {
              "chunk_index": int,
              "page_number": int,
              "content": str,
              "word_count": int,
              "document_title": str,
              "source_identifier": str,
              "section": str,
              "publication_date": str,
              "publisher": str,
              "source_url": str,
              "document_type": str,
              "chunk_metadata": {...},
            }
          ],
          "metadata": {...},
          "status": "OK" | "ERROR",
          "error": str | None,
          "total_words": int,
          "total_chunks": int,
        }
    """
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        return {"status": "ERROR", "error": f"File exceeds maximum size ({MAX_FILE_SIZE_BYTES // 1024 // 1024} MB)."}

    # Normalise content type
    ct = content_type.split(";")[0].strip().lower()
    detected_type = SUPPORTED_TYPES.get(ct)
    if detected_type is None:
        # fallback: guess from extension
        if filename.lower().endswith(".pdf"):
            detected_type = "pdf"
        elif filename.lower().endswith((".txt", ".md")):
            detected_type = "txt"
        else:
            return {"status": "ERROR", "error": f"Unsupported file type '{content_type}'. Upload PDF or plain-text files."}

    # Extract pages
    if detected_type == "pdf":
        pages = extract_pdf_pages(file_bytes)
    else:
        pages = extract_text_file(file_bytes)

    all_text = "\n\n".join(p["text"] for p in pages if p["text"])
    total_words = sum(p["word_count"] for p in pages)

    # Metadata heuristics
    heuristics = extract_metadata_heuristics(all_text, filename)
    final_title = document_title.strip() or heuristics.get("inferred_title") or filename
    final_publisher = publisher.strip() or heuristics.get("inferred_publisher") or "Unknown Publisher"
    final_date = publication_date.strip() or heuristics.get("inferred_year") or ""

    # Duplicate detection via SHA-256
    sha256_hash = compute_document_sha256(file_bytes)
    if existing_hashes and sha256_hash in existing_hashes:
        return {"status": "DUPLICATE", "error": "Document already ingested (matching SHA-256).", "sha256": sha256_hash}

    # Stable source identifier from title + content hash
    content_hash = hashlib.md5(all_text.encode("utf-8", errors="replace")).hexdigest()[:8].upper()
    source_identifier = re.sub(r"[^A-Z0-9_]", "_", final_title.upper())[:30] + f"_{content_hash}"
    pub_year = (re.search(r"\b(19\d{2}|20\d{2})\b", final_date) or [None])[0] or ""

    # Build chunks per page for page-level attribution
    chunks = []
    chunk_index = 0
    for page in pages:
        page_text = page["text"]
        if not page_text.strip():
            continue
        if chunk_strategy == "semantic":
            page_chunks = semantic_chunking(page_text)
        elif chunk_strategy == "recursive":
            page_chunks = recursive_character_chunking(page_text, max_chars=max(400, chunk_size * 4), overlap_chars=max(60, overlap * 3))
        else:
            page_chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
        if not page_chunks:
            page_chunks = [page_text] if page_text.strip() else []

        for raw_chunk in page_chunks:
            sec_heading = extract_section_heading(raw_chunk, fallback=f"Page {page['page_number']}")
            cid = f"{source_identifier}_v{doc_version}_c{chunk_index}"
            chunks.append({
                "chunk_id": cid,
                "document_id": source_identifier,
                "chunk_index": chunk_index,
                "page_number": page["page_number"],
                "content": raw_chunk,
                "word_count": len(raw_chunk.split()),
                "document_title": final_title,
                "source_identifier": source_identifier,
                "section": sec_heading,
                "section_heading": sec_heading,
                "publication_date": final_date,
                "publication_year": pub_year,
                "publisher": final_publisher,
                "source_url": source_url.strip(),
                "document_type": document_type,
                "doc_version": doc_version,
                "chunk_metadata": {
                    "chunk_id": cid,
                    "document_id": source_identifier,
                    "chunk_index": chunk_index,
                    "page_number": page["page_number"],
                    "section_heading": sec_heading,
                    "publication_year": pub_year,
                    "doc_version": doc_version,
                    "chunk_strategy": chunk_strategy,
                    "sha256": sha256_hash,
                    "content_hash": content_hash,
                    "source_url": source_url.strip(),
                    "publisher": final_publisher,
                    "document_type": document_type,
                    "tags": ["uploaded", document_type.lower()],
                },
            })
            chunk_index += 1

    return {
        "pages": pages,
        "chunks": chunks,
        "metadata": {
            "document_title": final_title,
            "source_identifier": source_identifier,
            "publisher": final_publisher,
            "publication_date": final_date,
            "source_url": source_url.strip(),
            "document_type": document_type,
            "total_pages": len(pages),
            "total_words": total_words,
            "total_chunks": len(chunks),
            "content_hash": content_hash,
            "inferred_metadata": heuristics,
        },
        "status": "OK",
        "error": None,
        "total_words": total_words,
        "total_chunks": len(chunks),
    }
