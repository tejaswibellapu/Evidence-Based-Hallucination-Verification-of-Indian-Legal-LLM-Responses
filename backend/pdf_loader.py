# pdf_loader.py
"""Utilities for loading PDFs and splitting them into searchable chunks.

Each chunk retains:
- `pdf_path`: absolute path to the source PDF
- `page_number`: 1‑based page index
- `section`: optional heading (e.g., "Section 3"), detected via a simple regex
- `text`: the raw paragraph text (trimmed)
"""

import os
import re
from pathlib import Path
from typing import List, Dict
import PyPDF2
from tqdm import tqdm

# Robust regex to capture section or clause headings at the start of a paragraph.
# Matches patterns like "Section 3. Definition of domestic violence" or "Clause 18 – Protection orders"
_SECTION_HEADING_RE = re.compile(r"^\s*(?:Section|Clause)\s+(?P<num>\d+)[\s\.\-–:]*\s*(?P<title>.*)", re.IGNORECASE)

def _extract_text_from_page(reader: PyPDF2.PdfReader, page_idx: int) -> str:
    """Return the raw text of a single page.
    ``page_idx`` is 0‑based as used by PyPDF2.
    """
    page = reader.pages[page_idx]
    return page.extract_text() or ""

def _split_into_chunks(paragraph: str, max_words: int = 200, overlap: int = 45) -> List[str]:
    """Split a paragraph into overlapping word windows.
    Returns a list of strings, each ≤ max_words words, with `overlap` words shared.
    """
    words = paragraph.split()
    if len(words) <= max_words:
        return [paragraph]
    step = max_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        end = start + max_words
        window = words[start:end]
        chunks.append(" ".join(window))
    return chunks

def _detect_section(paragraph: str) -> str:
    """Detect a section heading at the beginning of a paragraph.
    Returns a formatted string "Section <num> – <title>" or empty string if not a heading.
    """
    first_line = paragraph.strip().split("\n")[0]
    match = _SECTION_HEADING_RE.match(first_line)
    if not match:
        return ""
    num = match.group("num")
    title = match.group("title").strip().strip("-–")
    # Basic sanity: ignore lines that look like TOC entries containing many sections.
    if title and len(re.findall(r"Section\\s*\\d+", title, flags=re.IGNORECASE)) <= 1:
        return f"Section {num} – {title}" if title else f"Section {num}"
    return ""


def load_pdfs(pdf_dir: str) -> List[Dict]:
    """Walk ``pdf_dir`` (non‑recursive) and return a list of chunk dictionaries.
    Each dict contains ``pdf_path``, ``page_number`` (1‑based), ``section`` (or empty string) and ``text``.
    """
    pdf_path = Path(pdf_dir).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF path not found: {pdf_path}")
    # Accept a single PDF file or a directory containing PDFs.
    if pdf_path.is_dir():
        pdfs = list(pdf_path.rglob("*.pdf"))
    else:
        pdfs = [pdf_path]

    all_chunks: List[Dict] = []
    for pdf in tqdm(pdfs, desc="Loading PDFs"):
        reader = PyPDF2.PdfReader(str(pdf))
        num_pages = len(reader.pages)
        for page_idx in range(num_pages):
            page_text = _extract_text_from_page(reader, page_idx)
            if not page_text.strip():
                continue
            # Split page into paragraphs (double newline)
            raw_paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
            for para in raw_paragraphs:
                lower_para = para.lower()
                # Skip obvious table of contents sections
                if "table of contents" in lower_para:
                    continue
                # Heuristic: skip paragraphs that list many section references (likely TOC)
                if len(re.findall(r"section\s*\d+", lower_para, flags=re.IGNORECASE)) > 5:
                    continue
                section = _detect_section(para)
                chunks = _split_into_chunks(para)
                for chunk in chunks:
                    # Prepend the section heading (if any) so the embedding retains context
                    chunk_text = f"{section}: {chunk}" if section else chunk
                    all_chunks.append(
                        {
                            "pdf_path": str(pdf),
                            "page_number": page_idx + 1,
                            "section": section,
                            "text": chunk_text,
                        }
                    )
    return all_chunks
