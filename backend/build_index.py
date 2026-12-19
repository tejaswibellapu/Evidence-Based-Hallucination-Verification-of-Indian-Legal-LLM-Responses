"""Rebuild the vector index after adding or changing legal PDFs."""
from pathlib import Path
from .embedding import build_index_from_pdfs

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "legal_documents"
INDEX_DIR = Path(__file__).resolve().parent / "data" / "index"

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the legal PDF search index")
    parser.add_argument("--pdf-dir", default=str(PDF_DIR), help="Directory containing source PDFs")
    args = parser.parse_args()
    build_index_from_pdfs(args.pdf_dir, INDEX_DIR)
