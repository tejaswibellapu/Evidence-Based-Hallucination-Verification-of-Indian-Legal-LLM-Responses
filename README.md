# Evidence-Based Hallucination Verification of Indian Legal LLM Responses
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

This repaired version keeps the project's intended stack: Sentence Transformers, FAISS, NLI, Flask, and a Manifest V3 Chrome extension.

## Important behavior

- The index uses **normalized embeddings + FAISS inner product**, so retrieval scores are cosine similarities in `[-1, 1]`.
- Rebuild the index after replacing or adding PDFs. Do not reuse the old `IndexFlatL2` index with this code.
- `INSUFFICIENT_EVIDENCE` means the indexed collection did not establish the claim. It does **not** mean the claim is false.
- NLI scores are model confidence signals, not calibrated legal probabilities. The prototype is not legal advice.

## 1. Folder layout

```text
legal_rag_tejaswi/
  backend/
    api.py
    embedding.py
    pdf_loader.py
    build_index.py
    requirements.txt
    data/index/             # generated index and metadata
  frontend/extension/
    manifest.json
    popup.html
    popup.css
    popup.js
  legal_documents/
    rte_act.pdf
    domestic_violence_act.pdf
```

## 2. Setup (Windows PowerShell)

Use Python 3.11 64-bit. From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

PyTorch is a dependency of Sentence Transformers and Transformers. If pip does not install a compatible PyTorch build automatically, install the CPU build using the official PyTorch selector at https://pytorch.org/get-started/locally/.

The first model load requires internet and downloads model files. Later runs use the local Hugging Face cache. Allow sufficient disk space and RAM; model loading may be slow on an 8 GB RAM computer.

## 3. Build a fresh index (required)

```powershell
python -m backend.build_index
```

To use another folder of PDFs:

```powershell
python -m backend.build_index --pdf-dir "D:\path\to\your\pdfs"
```

The PDFs must contain selectable text. Scanned image-only PDFs need OCR before indexing.

## 4. Start the API

From the project root:

```powershell
python -m backend.api
```

Open `http://127.0.0.1:5000/health`. The first `/verify` request loads the embedding and NLI models if they are not already loaded.

Example request:

```powershell
$body = @{ claim = "The Right to Education Act provides free and compulsory education to children aged 6 to 14." } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:5000/verify -Method Post -ContentType "application/json" -Body $body
```

## 5. Load the Chrome extension

1. Open `chrome://extensions`.
2. Enable Developer mode.
3. Choose **Load unpacked**.
4. Select `frontend/extension`.
5. Keep the Flask API running at `http://127.0.0.1:5000`.
6. Select text on a webpage, open the extension, and click Verify. You can also paste a claim manually.

## 6. Smoke checks

```powershell
python -m compileall backend
```

Then test `/health` and `/verify` as above. A successful HTTP response is not by itself proof of research accuracy. Build a manually labelled test set and report precision, recall, F1, confusion matrix, and per-class results before making performance claims.

## Known research limitations to disclose

- Verification is limited to the PDFs currently indexed; it cannot establish the state of all Indian law.
- Legal amendments, rules, judgments, and jurisdictional context may be absent from the collection.
- A general-purpose NLI model is not a legal-domain expert and may misclassify negation, exceptions, dates, and cross-references.
- Multi-claim splitting currently separates sentence-level statements; it is not a full legal claim parser.
- Confidence thresholds are initial engineering defaults and must be tuned on a held-out, annotated dataset.
