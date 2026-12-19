
"""
Flask API for evidence-based, claim-level verification
of Indian legal text.

Run from the project root:
    python -m backend.api
"""

from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, jsonify, request
from flask_cors import CORS

from .embedding import load_model, load_index, load_metadata, retrieve


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "data" / "index"
INDEX_PATH = INDEX_DIR / "faiss_index.bin"
META_PATH = INDEX_DIR / "doc_map.json"

NLI_MODEL_NAME = "cross-encoder/nli-roberta-base"

RELEVANCE_THRESHOLD = 0.60
SECTION_FALLBACK_THRESHOLD = 0.70
SECTION_HEADING_THRESHOLD = 0.50
NLI_VERDICT_THRESHOLD = 0.70

app = Flask(__name__)

CORS(
    app,
    resources={
        r"/*": {
            "origins": [
                "chrome-extension://*",
                "http://127.0.0.1:5000",
                "http://localhost:5000"
            ]
        }
    }
)

app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

_RESOURCES = {
    "embedding": None,
    "index": None,
    "metadata": None,
    "nli_tokenizer": None,
    "nli_model": None,
    "torch": None
}

_LOCK = threading.Lock()


# --------------------------------------------------
# NUMBER WORDS
# --------------------------------------------------

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-one": 21
}

_NUMBER_PATTERN = (
    r"(?:\d{1,2}|"
    + "|".join(
        sorted(
            map(re.escape, _NUMBER_WORDS),
            key=len,
            reverse=True
        )
    )
    + r")"
)


def _to_number(value: str) -> Optional[int]:
    value = value.lower().strip()

    if value.isdigit():
        return int(value)

    return _NUMBER_WORDS.get(value)


# --------------------------------------------------
# LOAD MODELS AND INDEX
# --------------------------------------------------

def _resources(load_nli: bool = True):

    with _LOCK:

        if _RESOURCES["embedding"] is None:
            _RESOURCES["embedding"] = load_model()

        if _RESOURCES["index"] is None:
            _RESOURCES["index"] = load_index(INDEX_PATH)

        if _RESOURCES["metadata"] is None:
            _RESOURCES["metadata"] = load_metadata(META_PATH)

        if load_nli and _RESOURCES["nli_model"] is None:

            import torch

            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer
            )

            # Slow tokenizer avoids tokenizer.json parsing errors.
            tokenizer = AutoTokenizer.from_pretrained(
                NLI_MODEL_NAME,
                use_fast=False
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                NLI_MODEL_NAME
            )

            model.eval()

            _RESOURCES.update(
                nli_tokenizer=tokenizer,
                nli_model=model,
                torch=torch
            )

    return _RESOURCES


# --------------------------------------------------
# AGE AND POPULATION SCOPE
# --------------------------------------------------

def _scope(text: str) -> Dict[str, Any]:

    t = (
        text.lower()
        .replace("–", "-")
        .replace("—", "-")
    )

    population = (
        "children"
        if re.search(
            r"\b(child|children|minor|minors)\b",
            t
        )
        else (
            "adults"
            if re.search(r"\badults?\b", t)
            else None
        )
    )

    age = None

    # Recognize numeric and written ranges.
    # Examples: 6 to 14, six to fourteen, 18-21.
    #
    # Deliberately do not use "and" as a range separator.
    # This prevents phrases such as "Sections 29 and 30"
    # from being interpreted as an age range.

    range_pattern = re.compile(
        rf"(?<![\w])({_NUMBER_PATTERN})"
        rf"\s*(?:to|-)\s*"
        rf"({_NUMBER_PATTERN})"
        rf"\s*(?:years?(?:\s+of\s+age)?)?",
        re.I
    )

    match = range_pattern.search(t)

    if match:

        low = _to_number(match.group(1))
        high = _to_number(match.group(2))

        if low is not None and high is not None:
            age = [min(low, high), max(low, high)]

    else:

        # Recognize a single age, such as "aged 18".

        single = re.search(
            rf"\b(?:aged|age\s+of)\s+({_NUMBER_PATTERN})\b",
            t,
            re.I
        )

        if single:

            value = _to_number(single.group(1))

            if value is not None:
                age = [value, value]

    return {
        "population": population,
        "age_range": age
    }


def _scope_conflict(claim: str, evidence: str) -> bool:

    claim_scope = _scope(claim)

    claim_age = claim_scope["age_range"]
    claim_population = claim_scope["population"]

    if not claim_age:
        return False

    # Examine individual sentences so an unrelated
    # age reference elsewhere in a passage is ignored.

    sentences = re.split(
        r"(?<=[.!?])\s+|;\s+",
        evidence
    )

    for sentence in sentences:

        evidence_scope = _scope(sentence)

        evidence_age = evidence_scope["age_range"]
        evidence_population = evidence_scope["population"]

        if not evidence_age:
            continue

        if (
            claim_population
            and evidence_population
            and claim_population != evidence_population
        ):
            continue

        # The age range must appear in a sentence
        # discussing the same type of legal entitlement.

        entitlement_context = re.search(
            r"\b(free and compulsory|compulsory education|"
            r"right to.{0,80}education)\b",
            sentence,
            re.IGNORECASE
        )

        if not entitlement_context:
            continue

        # Only a non-overlapping age range is a conflict.

        if (
            claim_age[1] < evidence_age[0]
            or evidence_age[1] < claim_age[0]
        ):
            return True

    return False


# --------------------------------------------------
# ACT IDENTIFICATION
# --------------------------------------------------

def _canonical_act(text: str) -> Optional[str]:

    t = re.sub(
        r"[^a-z0-9 ]",
        " ",
        text.lower()
    )

    if (
        "right of children to free and compulsory education" in t
        or re.search(r"\brte\b", t)
        or "education act" in t
    ):
        return "rte"

    if "domestic violence" in t:
        return "domestic_violence"

    return None


def _source_matches_act(
    act: str,
    passage: Dict[str, Any]
) -> bool:

    source = (
        Path(passage.get("pdf_path", "")).stem
        + " "
        + passage.get("text", "")
    ).lower()

    compact = re.sub(
        r"[^a-z0-9]+",
        " ",
        source
    )

    if act == "rte":

        return (
            "rte" in compact
            or "right of children to free and compulsory education" in compact
            or "right of child to free and compulsory education" in compact
            or "education act" in compact
        )

    if act == "domestic_violence":

        return "domestic violence" in compact

    return True


# --------------------------------------------------
# SECTION NUMBER EXTRACTION
# --------------------------------------------------

def _section_numbers(text: str) -> set:

    found = set(
        re.findall(
            r"\b(?:section|sec\.?|s\.)\s*(\d+[a-z]?)\b",
            text,
            re.I
        )
    )

    # Recognize Act headings such as:
    # "3. Right of child to free and compulsory education"
    # "18. Protection orders"

    heading_pattern = re.compile(
        r"(?<!\d)\b(\d{1,2}[a-z]?)\s*\.\s+[A-Z]",
        re.MULTILINE
    )

    found.update(
        match.group(1).lower()
        for match in heading_pattern.finditer(text)
    )

    return found


# --------------------------------------------------
# FOCUSED SECTION EXTRACTION
# --------------------------------------------------

def _focus_section_evidence(
    claim: str,
    evidence: str
) -> str:

    """
    Extract the requested legal section before NLI classification.

    The original retrieved passage is retained separately
    in the API response.

    If a reliable section extract cannot be identified,
    the original evidence is returned.
    """

    claim_sections = _section_numbers(claim)

    # Only focus evidence when exactly one section is requested.
    if len(claim_sections) != 1:
        return evidence

    section_number = next(iter(claim_sections))

    heading_pattern = re.compile(
        rf"(?<!\d)\b{re.escape(section_number)}\s*\.\s+[A-Z]",
        re.IGNORECASE
    )

    matches = list(heading_pattern.finditer(evidence))

    if not matches:
        return evidence

    candidates = []

    for heading in matches:

        start = heading.start()

        next_heading = re.search(
            r"(?<!\d)\b\d{1,2}[a-z]?\s*\.\s+[A-Z]",
            evidence[heading.end():]
        )

        end = (
            heading.end() + next_heading.start()
            if next_heading
            else len(evidence)
        )

        focused = evidence[start:end].strip()

        if len(focused) < 80:
            continue

        candidates.append(focused)

    if not candidates:
        return evidence

    # Section 18 of the Domestic Violence Act concerns
    # protection orders. Prefer the actual provision,
    # not a table-of-contents entry.

    if section_number == "18":

        for candidate in candidates:

            has_magistrate = bool(
                re.search(
                    r"\bMagistrate\b",
                    candidate,
                    re.IGNORECASE
                )
            )

            has_protection_order = bool(
                re.search(
                    r"protection\s+order",
                    candidate,
                    re.IGNORECASE
                )
            )

            if has_magistrate and has_protection_order:
                return candidate

    # For other sections, use the first sufficiently
    # substantial section extract.

    return candidates[0]


# --------------------------------------------------
# NON-SUBSTANTIVE PAGE FILTERING
# --------------------------------------------------

def _is_index_or_cover_page(evidence: str) -> bool:
    """Identify table-of-contents and bare cover/title-page chunks.

    These pages can identify an Act or list a section number, but they
    do not contain the operative legal provision needed to support or
    contradict a claim. They remain visible in retrieved passages for
    transparency, but are excluded from relevance-based verdicts.
    """
    text = re.sub(r"\s+", " ", evidence or "").strip()
    upper = text.upper()

    if not text:
        return True

    # Explicit contents/index labels are the most reliable signal.
    if (
        "ARRANGEMENT OF SECTIONS" in upper
        or "TABLE OF CONTENTS" in upper
        or "CONTENTS" == upper.strip(" .:-")
    ):
        return True

    # A short title/cover extract is not an operative provision.
    title_markers = (
        "ACT NO.",
        "[AS ON THE",
        "AS ON THE",
    )
    has_title_marker = any(marker in upper for marker in title_markers)
    has_act_title = (
        "RIGHT OF CHILDREN TO FREE AND COMPULSORY EDUCATION" in upper
        or "PROTECTION OF WOMEN FROM DOMESTIC VIOLENCE ACT" in upper
    )
    has_operational_language = bool(re.search(
        r"\b(shall|must|may|is entitled to|has the right to|means|"
        r"shall be liable|is prohibited|is punishable)\b",
        text,
        re.IGNORECASE
    ))

    if len(text) <= 600 and has_title_marker and has_act_title and not has_operational_language:
        return True

    return False


# --------------------------------------------------
# EVIDENCE RELEVANCE
# --------------------------------------------------

def _relevance(
    claim: str,
    passage: Dict[str, Any],
    similarity: float
) -> Dict[str, Any]:

    evidence = passage.get("text", "")
    index_or_cover_page = _is_index_or_cover_page(evidence)

    claim_act = _canonical_act(claim)

    act_match = (
        _source_matches_act(claim_act, passage)
        if claim_act
        else True
    )

    claim_sections = _section_numbers(claim)

    evidence_sections = (
        _section_numbers(evidence)
        | _section_numbers(
            str(passage.get("section", ""))
        )
    )

    raw_section_match = bool(
        claim_sections
        and claim_sections.intersection(evidence_sections)
    )
    section_match = raw_section_match and not index_or_cover_page

    # Also check whether the requested section appears
    # as a numbered legal heading in the passage.

    section_heading_match = (
        not index_or_cover_page
        and any(
            re.search(
                rf"(?<!\d)\b{re.escape(section)}\s*\.\s+[A-Z]",
                evidence,
                re.IGNORECASE
            )
            for section in claim_sections
        )
    )

    section_mismatch = bool(
        claim_sections
        and evidence_sections
        and not section_match
    )

    if claim_sections:

        section_relevant = (
            section_heading_match
            or section_match
            or similarity >= SECTION_FALLBACK_THRESHOLD
        )

        topical_match = (
            not index_or_cover_page
            and act_match
            and (
                similarity >= RELEVANCE_THRESHOLD
                or (
                    section_heading_match
                    and similarity >= SECTION_HEADING_THRESHOLD
                )
            )
            and section_relevant
            and not section_mismatch
        )

    else:

        topical_match = (
            not index_or_cover_page
            and act_match
            and similarity >= RELEVANCE_THRESHOLD
        )

    # Do not discard conflicting age ranges as irrelevant.

    scope_conflict = (
        topical_match
        and _scope_conflict(claim, evidence)
    )

    return {
        "relevant": topical_match,
        "act_match": act_match,
        "section_match": section_match,
        "section_heading_match": section_heading_match,
        "index_or_cover_page": index_or_cover_page,
        "scope_conflict": scope_conflict,

        "scope_note": (
            "Evidence states a non-overlapping age range "
            "for the same population."
            if scope_conflict
            else None
        )
    }


# --------------------------------------------------
# NLI HYPOTHESIS NORMALIZATION
# --------------------------------------------------

def _nli_hypothesis(claim: str) -> str:
    """Create a concise hypothesis for NLI without changing the
    original claim used for display, retrieval, or section checks.

    Act titles and section references are checked separately by the
    retrieval/relevance layer. Removing those identifiers here avoids
    asking the NLI model to infer legal-section metadata as part of
    the semantic entailment task.
    """
    hypothesis = re.sub(r"\s+", " ", claim).strip()

    # Remove common Indian Act titles when they occur as a prefix.
    hypothesis = re.sub(
        r"^the\s+protection\s+of\s+women\s+from\s+domestic\s+violence\s+act"
        r"(?:\s*,?\s*2005)?\s*",
        "",
        hypothesis,
        flags=re.IGNORECASE
    )
    hypothesis = re.sub(
        r"^the\s+right\s+of\s+children\s+to\s+free\s+and\s+compulsory\s+education\s+act"
        r"(?:\s*,?\s*2009)?\s*",
        "",
        hypothesis,
        flags=re.IGNORECASE
    )

    # Section identity is evaluated independently by _relevance().
    hypothesis = re.sub(
        r"\s+(?:under|pursuant\s+to|in)\s+(?:section|sec\.?)\s+\d+[a-z]?\b",
        "",
        hypothesis,
        flags=re.IGNORECASE
    )

    # Normalize common legal-authority phrasing into a direct
    # proposition that this NLI model handles more reliably.
    hypothesis = re.sub(
        r"\bempowers\s+(?:a|an|the)\s+([a-z][a-z -]{0,35}?)\s+to\s+(issue|pass|grant|make)\b",
        lambda m: f"The {m.group(1).strip()} is allowed to {m.group(2)}",
        hypothesis,
        flags=re.IGNORECASE
    )
    hypothesis = re.sub(r"\s+", " ", hypothesis).strip(" ,;.")

    if hypothesis:
        hypothesis = hypothesis[0].upper() + hypothesis[1:]
        if hypothesis[-1] not in ".!?":
            hypothesis += "."
        return hypothesis

    return claim


# --------------------------------------------------
# NATURAL LANGUAGE INFERENCE
# --------------------------------------------------

def _classify(
    hypothesis: str,
    evidence: str,
    resources
) -> Tuple[Dict[str, float], str, float]:

    tokenizer = resources["nli_tokenizer"]
    model = resources["nli_model"]
    torch = resources["torch"]

    # NLI pair order: premise (evidence), then hypothesis (claim).
    encoded = tokenizer(
        evidence,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.inference_mode():

        logits = model(**encoded).logits[0]

        probabilities = torch.softmax(
            logits,
            dim=-1
        ).cpu().tolist()

    id2label = getattr(
        model.config,
        "id2label",
        {}
    ) or {}

    labels = {}

    # Fallback order for this model:
    # 0 = CONTRADICTION
    # 1 = ENTAILMENT
    # 2 = NEUTRAL

    fallback = [
        "CONTRADICTION",
        "ENTAILMENT",
        "NEUTRAL"
    ]

    for i, probability in enumerate(probabilities):

        raw = str(
            id2label.get(
                i,
                id2label.get(str(i), "")
            )
        ).upper()

        if "ENTAIL" in raw:
            label = "ENTAILMENT"

        elif "CONTRAD" in raw:
            label = "CONTRADICTION"

        elif "NEUTRAL" in raw:
            label = "NEUTRAL"

        elif i < len(fallback):
            label = fallback[i]

        else:
            raise ValueError(
                f"Unrecognized NLI label: {raw!r}"
            )

        labels[label] = float(probability)

    labels = {
        key: labels.get(key, 0.0)
        for key in (
            "CONTRADICTION",
            "NEUTRAL",
            "ENTAILMENT"
        )
    }

    predicted = max(
        labels,
        key=labels.get
    )

    return (
        labels,
        predicted,
        labels[predicted]
    )


# --------------------------------------------------
# ATOMIC CLAIM SPLITTING
# --------------------------------------------------

def _split_claim(text: str) -> List[str]:

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Split clear multi-sentence input.
    # Avoid splitting every occurrence of "and".

    parts = [
        part.strip()
        for part in re.split(
            r"(?<=[.!?;])\s+",
            text
        )
        if part.strip()
    ]

    return [
        part if part[-1] in ".!?" else part + "."
        for part in parts
    ] or [text]


# --------------------------------------------------
# FINAL VERDICT
# --------------------------------------------------

def _verdict(
    results: List[Dict[str, Any]]
) -> Tuple[str, str]:

    relevant = [
        result
        for result in results
        if result["relevant"]
    ]

    if not relevant:

        return (
            "INSUFFICIENT_EVIDENCE",
            "No sufficiently relevant passage was found "
            "in the indexed documents. This is not proof "
            "that the claim is false."
        )

    scope_conflict = any(
        result.get("scope_conflict", False)
        for result in relevant
    )

    entail = any(
        result["label"] == "ENTAILMENT"
        and result["confidence"] >= NLI_VERDICT_THRESHOLD
        for result in relevant
    )

    contra = any(
        result["label"] == "CONTRADICTION"
        and result["confidence"] >= NLI_VERDICT_THRESHOLD
        for result in relevant
    )

    if scope_conflict and not entail:

        return (
            "CONTRADICTED",
            "A relevant legal passage specifies a "
            "non-overlapping age range for the same "
            "population. Review the cited provision; "
            "this rule-based scope conflict should be "
            "checked against the full Act."
        )

    if entail and (contra or scope_conflict):

        return (
            "PARTIALLY_SUPPORTED",
            "Relevant passages contain both supporting "
            "and conflicting signals; review the cited "
            "provisions."
        )

    if contra:

        return (
            "CONTRADICTED",
            "At least one relevant passage strongly "
            "contradicts the claim."
        )

    if entail:

        return (
            "SUPPORTED",
            "At least one relevant passage strongly "
            "entails the claim."
        )

    return (
        "INSUFFICIENT_EVIDENCE",
        "Retrieved relevant passages did not provide "
        "sufficiently strong entailment or contradiction."
    )


# --------------------------------------------------
# VERIFY ONE CLAIM
# --------------------------------------------------

def _verify_one(
    claim: str,
    resources,
    top_k: int
) -> Dict[str, Any]:

    hits = retrieve(
        claim,
        resources["embedding"],
        resources["index"],
        resources["metadata"],
        top_k=top_k,
        min_similarity=0.20
    )

    results = []
    passages = []

    for meta, score in hits:

        relevance = _relevance(
            claim,
            meta,
            score
        )

        original_evidence = meta.get("text", "")

        # Focus the evidence on the requested legal section
        # before passing it to the NLI model.

        nli_evidence = _focus_section_evidence(
            claim,
            original_evidence
        )

        # Keep the original claim for retrieval and section checks,
        # but use a concise normalized hypothesis for NLI semantics.
        nli_hypothesis = _nli_hypothesis(claim)

        probs, label, confidence = _classify(
            nli_hypothesis,
            nli_evidence,
            resources
        )

        result = {
            "label": label,
            "confidence": confidence,
            **relevance
        }

        results.append(result)

        passages.append({

            "document": Path(
                meta.get(
                    "pdf_path",
                    "legal_document.pdf"
                )
            ).name,

            "page_number": meta.get("page_number"),

            "section": meta.get("section", ""),

            # Preserve the complete retrieved passage.
            "text": original_evidence,

            # Indicate whether focused evidence was used.
            "nli_focused": (
                nli_evidence != original_evidence
            ),

            "nli_hypothesis": nli_hypothesis,

            "similarity": round(score, 4),

            "nli_label": label,

            "nli_confidence": round(
                confidence,
                4
            ),

            "nli_probabilities": {
                key: round(value, 4)
                for key, value in probs.items()
            },

            **relevance
        })

    verdict, explanation = _verdict(results)

    return {
        "claim": claim,
        "verdict": verdict,
        "explanation": explanation,
        "passages": passages,
        "scope": _scope(claim)
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    ready = (
        INDEX_PATH.is_file()
        and META_PATH.is_file()
    )

    return jsonify({

        "status": (
            "ok"
            if ready
            else "not_ready"
        ),

        "index_files_present": ready,

        "models_loaded": (
            _RESOURCES["embedding"] is not None
            and _RESOURCES["nli_model"] is not None
        )

    })


# --------------------------------------------------
# MAIN VERIFICATION API
# --------------------------------------------------

@app.post("/verify")
def verify():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "error": (
                "Send a JSON object containing "
                "a 'claim' string."
            )
        }), 400

    claim = data.get("claim")

    if not isinstance(claim, str) or not claim.strip():

        return jsonify({
            "error": (
                "The 'claim' field must be "
                "a non-empty string."
            )
        }), 400

    if len(claim) > 6000:

        return jsonify({
            "error": (
                "Claim is too long. "
                "Maximum length is 6000 characters."
            )
        }), 400

    try:

        top_k = max(
            1,
            min(
                10,
                int(data.get("top_k", 5))
            )
        )

    except (TypeError, ValueError):

        top_k = 5

    try:

        resources = _resources(
            load_nli=True
        )

        claims = _split_claim(claim)

        atomic_results = [
            _verify_one(
                part,
                resources,
                top_k
            )
            for part in claims
        ]

        verdicts = [
            result["verdict"]
            for result in atomic_results
        ]

        # Aggregate claim-level verdicts.

        if all(
            verdict == "SUPPORTED"
            for verdict in verdicts
        ):

            overall = "SUPPORTED"

        elif all(
            verdict == "CONTRADICTED"
            for verdict in verdicts
        ):

            overall = "CONTRADICTED"

        elif any(
            verdict in (
                "SUPPORTED",
                "CONTRADICTED",
                "PARTIALLY_SUPPORTED"
            )
            for verdict in verdicts
        ):

            overall = "PARTIALLY_SUPPORTED"

        else:

            overall = "INSUFFICIENT_EVIDENCE"

        explanations = {

            "SUPPORTED":
                "All submitted claim segments received supporting evidence.",

            "CONTRADICTED":
                "All submitted claim segments received contradictory evidence.",

            "PARTIALLY_SUPPORTED":
                "The response contains a mixture of supported, "
                "contradicted, or unresolved claim segments.",

            "INSUFFICIENT_EVIDENCE":
                "The indexed legal documents did not provide "
                "enough relevant evidence. This does not establish "
                "that the claim is false."

        }

        passages = [
            passage
            for item in atomic_results
            for passage in item["passages"]
        ]

        return jsonify({

            "claim": claim,

            "top_k": top_k,

            "overall_verdict": overall,

            "overall_explanation": explanations[overall],

            "atomic_claims": claims,

            "atomic_results": atomic_results,

            "passages": passages,

            "knowledge_base": (
                "Only the legal documents indexed "
                "by this installation were checked."
            )

        })

    except FileNotFoundError as exc:

        return jsonify({

            "error": str(exc),

            "hint": (
                "Build the FAISS index using "
                "backend/build_index.py."
            )

        }), 503

    except Exception as exc:

        app.logger.exception(
            "Verification failed"
        )

        return jsonify({

            "error": (
                "Verification failed. "
                "Check backend logs for details."
            ),

            "detail": str(exc)

        }), 500


# --------------------------------------------------
# RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
