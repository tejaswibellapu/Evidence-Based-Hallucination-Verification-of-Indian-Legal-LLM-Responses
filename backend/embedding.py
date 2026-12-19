"""Sentence-Transformer + FAISS retrieval using cosine similarity."""
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_model():
    return SentenceTransformer(EMBEDDING_MODEL)

def _encode(texts, model):
    vectors = model.encode(texts, batch_size=32, show_progress_bar=False,
                           convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)

def embed_chunks(chunks: List[Dict], model) -> np.ndarray:
    if not chunks:
        raise ValueError("No text chunks were found in the supplied PDFs.")
    return _encode([c["text"] for c in chunks], model)

def build_faiss_index(embeddings: np.ndarray):
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")
    index = faiss.IndexFlatIP(int(embeddings.shape[1]))
    index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
    return index

def save_index(index, index_path):
    path = Path(index_path); path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))

def load_index(index_path):
    path = Path(index_path)
    if not path.is_file():
        raise FileNotFoundError(f"FAISS index not found: {path}. Rebuild it with build_index.py.")
    return faiss.read_index(str(path))

def save_metadata(chunks, meta_path):
    path = Path(meta_path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

def load_metadata(meta_path):
    with Path(meta_path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Metadata must be a JSON list.")
    return data

def retrieve(query: str, model, index, metadata: List[Dict], top_k: int = 5,
             min_similarity: float = 0.20) -> List[Tuple[Dict, float]]:
    if not query.strip() or index.ntotal == 0:
        return []
    vector = _encode([query], model)
    k = min(max(1, int(top_k)), index.ntotal)
    scores, ids = index.search(vector, k)
    results = []
    for idx, score in zip(ids[0], scores[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        score = float(score)  # cosine similarity because vectors are normalized
        if score >= min_similarity:
            results.append((metadata[int(idx)], score))
    return results

def build_index_from_pdfs(pdf_dir, index_dir):
    if __package__:
        from .pdf_loader import load_pdfs
    else:
        from pdf_loader import load_pdfs
    chunks = load_pdfs(str(pdf_dir))
    if not chunks:
        raise ValueError(f"No extractable text found in: {pdf_dir}")
    model = load_model()
    vectors = embed_chunks(chunks, model)
    index = build_faiss_index(vectors)
    out = Path(index_dir); out.mkdir(parents=True, exist_ok=True)
    save_index(index, out / "faiss_index.bin")
    save_metadata(chunks, out / "doc_map.json")
    print(f"Indexed {len(chunks)} chunks from PDFs into {out}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_path", help="PDF file or directory")
    parser.add_argument("--out", default=str(Path(__file__).parent / "data" / "index"))
    args = parser.parse_args()
    build_index_from_pdfs(args.pdf_path, args.out)
