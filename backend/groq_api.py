"""
Flask API for the Chrome extension.
Uses backend.groq_verifier.verify_claim as the ONLY claim-verification engine.
Run from the project root with: python -m backend.api
"""

from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from .groq_verifier import verify_claim as groq_verify_claim

ROOT_DIR = Path(__file__).resolve().parent.parent
LEGAL_DIR = ROOT_DIR / "legal_documents"
ENV_FILE = ROOT_DIR / ".env"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

CORS(
    app,
    resources={
        r"/*": {
            "origins": [
                "chrome-extension://*",
                "http://127.0.0.1:5000",
                "http://localhost:5000",
            ]
        }
    },
)


def _has_groq_key():
    if not ENV_FILE.is_file():
        return False
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("GROQ_API_KEY="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            return bool(value)
    return False


def _extension_result(claim, result):
    """Keep the Groq result intact and add fields expected by the extension UI."""
    verdict = result.get("verdict", "INSUFFICIENT_EVIDENCE")
    explanation = result.get("explanation", "")

    # Show Groq's source-validated quotations on the Evidence Details page.
    verified_evidence = result.get("evidence", [])
    evidence_cards = []
    if isinstance(verified_evidence, list):
        for item in verified_evidence:
            if not isinstance(item, dict):
                continue
            evidence_cards.append({
                "document": item.get("document", "Legal document"),
                "page_number": item.get("page"),
                "section": item.get("section", ""),
                "text": item.get("quotation", ""),
                "relevance": item.get("relevance", ""),
                "citation_status": item.get("citation_status", "not_checked"),
                "evidence_id": item.get("evidence_id", ""),
            })

    # If Groq has no validated quotation, retain the retrieved text for
    # transparency, but it is clearly shown as retrieved context, not a quote.
    if not evidence_cards:
        for item in result.get("retrieved_passages", []):
            if not isinstance(item, dict):
                continue
            evidence_cards.append({
                "document": item.get("document", "Legal document"),
                "page_number": item.get("page"),
                "text": item.get("text", ""),
                "relevance": "Retrieved passage; Groq did not return a validated quotation.",
                "citation_status": "retrieved_context",
            })

    atomic_item = {
        "claim": claim,
        "verdict": verdict,
        "explanation": explanation,
        "passages": evidence_cards,
        "supported_parts": result.get("supported_parts", []),
        "unsupported_or_contradicted_parts": result.get(
            "unsupported_or_contradicted_parts", []
        ),
        "limitations": result.get("limitations", []),
    }

    # Preserve all original Groq fields; aliases keep popup.js/details.js compatible.
    response = dict(result)
    response.update({
        "claim": claim,
        "overall_verdict": verdict,
        "overall_explanation": explanation,
        "atomic_claims": [claim],
        "atomic_results": [atomic_item],
        "passages": evidence_cards,
        "verification_engine": "Groq",
        "retrieval_method": "BM25",
    })
    return response


@app.get("/health")
def health():
    pdfs = sorted(LEGAL_DIR.glob("*.pdf")) if LEGAL_DIR.is_dir() else []
    key_ready = _has_groq_key()
    return jsonify({
        "status": "ok" if pdfs and key_ready else "not_ready",
        "verification_engine": "Groq",
        "model": "openai/gpt-oss-20b",
        "groq_key_configured": key_ready,
        "legal_pdf_count": len(pdfs),
        "legal_documents_present": bool(pdfs),
    })


@app.post("/verify")
def verify():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object containing a 'claim' string."}), 400

    claim = data.get("claim")
    if not isinstance(claim, str) or not claim.strip():
        return jsonify({"error": "The 'claim' field must be a non-empty string."}), 400

    claim = claim.strip()
    if len(claim) > 4000:
        return jsonify({"error": "Claim is too long. Maximum length is 4000 characters."}), 400

    try:
        result = groq_verify_claim(claim)
        return jsonify(_extension_result(claim, result))
    except FileNotFoundError as exc:
        app.logger.exception("Groq verifier could not find a required file")
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        app.logger.exception("Groq verification failed")
        return jsonify({
            "error": "Groq verification failed. Check the backend terminal for details.",
            "detail": str(exc),
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
