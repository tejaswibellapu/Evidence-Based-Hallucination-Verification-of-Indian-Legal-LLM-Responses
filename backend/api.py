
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

    # Some PDF chunkers split the table of contents across chunks, so a
    # later chunk may list numbered headings without retaining the words
    # "ARRANGEMENT OF SECTIONS". Treat a dense list of three or more
    # numbered headings as an index chunk when it has no subsection
    # clauses. Operative provisions commonly contain markers such as (1),
    # (2), (a), etc., and are therefore not excluded by this rule.
    numbered_headings = re.findall(
        r"(?<!\d)\b\d{1,2}[a-z]?\s*\.\s+[A-Z]",
        text,
        re.IGNORECASE
    )
    has_subsection_clause = bool(re.search(r"\(\s*\d+\s*\)", text))
    if len(numbered_headings) >= 3 and not has_subsection_clause:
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

def _claim_matches_section_heading(claim: str, evidence: str) -> bool:
    """Match claim wording against a substantive numbered legal heading.

    This supplements embedding similarity for claims that do not explicitly
    name a section number. It is deliberately conservative and is only used
    after the passage has been checked against the requested Act.
    """
    stopwords = {
        "the", "and", "for", "from", "under", "that", "this",
        "with", "of", "to", "a", "an", "is", "are", "be",
        "act", "shall", "may"
    }

    def terms(value: str) -> set:
        words = re.findall(r"[a-z]+", (value or "").lower())
        normalized = []

        for word in words:
            if word in ("prohibits", "prohibited"):
                word = "prohibition"
            elif word == "children":
                word = "child"

            if word not in stopwords and len(word) > 2:
                normalized.append(word)

        return set(normalized)

    claim_terms = terms(claim)
    if not claim_terms:
        return False

    # Match actual numbered provision headings, not arbitrary sentences.
    heading_pattern = re.compile(
        r"(?<!\d)\b\d{1,2}[a-z]?\s*\.\s+"
        r"([A-Z][^.\n]{5,160}?)\s*(?:\.|[—–-])",
        re.IGNORECASE
    )

    for match in heading_pattern.finditer(evidence or ""):
        heading_terms = terms(match.group(1))

        if len(heading_terms) < 3:
            continue

        overlap = claim_terms.intersection(heading_terms)
        coverage = len(overlap) / len(heading_terms)

        if len(overlap) >= 3 and coverage >= 0.60:
            return True

    return False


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

        topic_heading_match = (
            not index_or_cover_page
            and _claim_matches_section_heading(claim, evidence)
        )

        topical_match = (
            not index_or_cover_page
            and act_match
            and (
                similarity >= RELEVANCE_THRESHOLD
                or topic_heading_match
            )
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


def _evidence_type(
    relevance: Dict[str, Any],
    evidence: str,
    nli_label: str,
    nli_confidence: float
) -> Tuple[str, str]:
    """Classify retrieved passages by evidentiary strength.

    DIRECT requires both a substantive numbered legal provision and
    a confident NLI entailment/contradiction. Contextual passages remain
    visible but are not treated as decisive evidence. This field is
    descriptive only; the existing verdict logic continues to use
    `relevant` and is intentionally unchanged.
    """
    if not relevance.get("relevant", False):
        return (
            "IRRELEVANT",
            "The passage did not pass the existing relevance checks."
        )

    upper = (evidence or "").upper()
    # Background sections can be split across PDF chunks. Therefore,
    # do not rely only on the literal heading being present in this chunk.
    # These phrases are characteristic of the Statement of Objects and
    # Reasons and explanatory legislative history in the indexed Acts.
    non_operative_context = (
        "STATEMENT OF OBJECTS AND REASONS" in upper
        or "STATEMENT OF OBJECTS" in upper
        or "ARRANGEMENT OF SECTIONS" in upper
        or "TABLE OF CONTENTS" in upper
        or "IS PROPOSED TO BE ENACTED" in upper
        or bool(re.search(
            r"\b(?:RIGHT OF CHILDREN TO FREE AND COMPULSORY EDUCATION|"
            r"PROTECTION OF WOMEN FROM DOMESTIC VIOLENCE) BILL,?\s*20\d{2}\b",
            upper
        ))
    )

    if non_operative_context:
        return (
            "CONTEXTUAL",
            "This is explanatory or index material, not the operative provision itself."
        )

    # A numbered section heading is a practical signal that the chunk
    # contains operative statutory text rather than only Act-level context.
    has_provision_heading = bool(re.search(
        r"(?<!\d)\b\d{1,2}[a-z]?\s*\.\s+[A-Z]",
        evidence or "",
        re.IGNORECASE
    ))

    decisive_nli = (
        nli_label in ("ENTAILMENT", "CONTRADICTION")
        and nli_confidence >= NLI_VERDICT_THRESHOLD
    )

    if has_provision_heading and decisive_nli:
        return (
            "DIRECT",
            "A numbered legal provision has a confident NLI relationship to the claim."
        )

    return (
        "CONTEXTUAL",
        "The passage is related, but it does not meet both the operative-provision and confident-NLI criteria for direct evidence."
    )


# --------------------------------------------------
# NLI HYPOTHESIS NORMALIZATION
# --------------------------------------------------

def _nli_hypothesis(claim: str) -> str:
    """Normalize claim wording into a concise proposition for NLI.

    The original claim remains unchanged for retrieval, display, and
    legal-scope checks. This function only rewrites common paraphrases
    into a proposition closer to statutory wording.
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
    hypothesis = re.sub(
        r"^the\s+rte\s+act(?:\s*,?\s*2009)?\s*",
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

    # Align common RTE paraphrases with the wording of Section 3.
    rte_paraphrase = re.fullmatch(
        r"\s*(?:the\s+)?(?:act\s+)?provides\s+free\s+and\s+compulsory\s+"
        r"education\s+to\s+children\s+aged\s+"
        r"(\d{1,2}|[a-z]+(?:-[a-z]+)?)\s+to\s+"
        r"(\d{1,2}|[a-z]+(?:-[a-z]+)?)\s+years?"
        r"(?:\s+of\s+age)?\s*[.!?]?\s*",
        hypothesis,
        flags=re.IGNORECASE
    )
    if rte_paraphrase:
        low, high = rte_paraphrase.groups()
        hypothesis = (
            f"Children aged {low} to {high} years have the right "
            "to free and compulsory education."
        )

    # Normalize the Section 18 protection-order paraphrase to the
    # operative proposition used in the Domestic Violence Act.
    # This narrowly scoped rewrite does not alter retrieval, relevance,
    # or verdict thresholds.
    dv_protection_order = re.fullmatch(
        r"\s*the\s+magistrate\s+may\s+pass\s+a\s+protection\s+order"
        r"(?:\s+of\s+the\s+domestic\s+violence\s+act)?\s*[.!?]?\s*",
        hypothesis,
        flags=re.IGNORECASE
    )
    if dv_protection_order:
        hypothesis = (
            "The Magistrate may pass a protection order in favour "
            "of the aggrieved person."
        )

    # Normalize common legal-authority phrasing into a direct proposition.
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

def _contradiction_is_grounded(
    claim: str,
    evidence: str
) -> bool:
    """Reject NLI contradictions caused only by a passage omitting the claim topic.

    A contradiction should be based on evidence that actually discusses
    the proposition, not merely on an unrelated passage from the same Act.
    """
    stopwords = {
        "the", "and", "for", "from", "under", "that", "this", "with",
        "into", "may", "must", "shall", "can", "could", "would", "should",
        "act", "2005", "2009", "provides", "provide", "provided",
        "every", "any", "all", "such", "there", "their", "them",
        "does", "not", "without", "being", "have", "has", "had",
        "aged", "years", "year", "children", "child", "women",
        "protection", "domestic", "violence", "right", "rights"
    }

    claim_terms = {
        token.lower()
        for token in re.findall(r"[a-zA-Z]{3,}|\d+", claim)
        if token.lower() not in stopwords
    }

    evidence_lower = (evidence or "").lower()
    matched_terms = {
        term for term in claim_terms
        if re.search(rf"\b{re.escape(term)}\b", evidence_lower)
    }

    # At least two claim-specific terms must occur in the passage.
    return len(matched_terms) >= 2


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
        and _contradiction_is_grounded(
            result.get("claim", ""),
            result.get("evidence_text", "")
        )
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

        evidence_type, evidence_type_reason = _evidence_type(
            relevance,
            original_evidence,
            label,
            confidence
        )

        result = {
            "label": label,
            "confidence": confidence,
            "evidence_type": evidence_type,
            "claim": claim,
            "evidence_text": original_evidence,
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

            # Evidence strength is reported separately from relevance.
            "evidence_type": evidence_type,
            "evidence_type_reason": evidence_type_reason,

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
# NARROW RTE CROSS-SECTION CHECK
# --------------------------------------------------

def _rte_combined_scope_claim(claim: str) -> bool:
    """Recognize only the combined RTE age + elementary-class claim."""
    t = re.sub(r"\s+", " ", (claim or "").lower())
    has_rte_context = bool(re.search(
        r"right of children to free and compulsory education|"
        r"right to education act|\brte\b", t
    ))
    has_free_compulsory = "free" in t and "compulsory" in t
    has_elementary = "elementary education" in t
    has_age_scope = bool(re.search(
        r"\b(?:6|six)\s*(?:to|-|–|—)\s*(?:14|fourteen)\b|"
        r"\b(?:aged|age of)\s+(?:6|six)\s*(?:to|-|–|—)\s*(?:14|fourteen)\b",
        t
    ))
    has_class_scope = bool(re.search(
        r"class(?:es)?\s*(?:i\s*(?:to|-|–)\s*viii|1\s*(?:to|-|–)\s*8|"
        r"first\s*(?:to|-|–)\s*eighth)", t
    )) or "elementary education" in t
    return all((has_rte_context, has_free_compulsory, has_elementary,
                has_age_scope, has_class_scope))


def _rte_combined_scope_result(claim: str, resources) -> Optional[Dict[str, Any]]:
    """Verify the two linked RTE propositions against their exact indexed text.

    This is deliberately limited to the combined age/class scope claim. It does
    not alter NLI thresholds or verdicts for other legal questions.
    """
    if not _rte_combined_scope_claim(claim):
        return None

    metadata = resources.get("metadata") or []
    rte_chunks = []
    for item in metadata:
        path_name = re.split(r"[\\/]", str(item.get("pdf_path", "")))[-1]
        path = Path(path_name).stem.lower()
        if path != "rte_act":
            continue
        body = re.sub(r"\s+", " ", item.get("text", ""))
        low = body.lower()
        if not body:
            continue
        rte_chunks.append((item, body, low))

    definition = next((entry for entry in rte_chunks if
        re.search(r"elementary education.{0,35}means.{0,20}the education from first class to eighth class", entry[2])
    ), None)
    entitlement = next((entry for entry in rte_chunks if
        "every child of the age of six to fourteen years" in entry[2]
        and "right to free and compulsory education" in entry[2]
    ), None)

    def make_passage(entry, provision_name):
        item, body, _ = entry
        return {
            "document": re.split(r"[\\/]", str(item.get("pdf_path", "rte_act.pdf")))[-1],
            "page_number": item.get("page_number"),
            "section": item.get("section", ""),
            "text": body,
            "nli_focused": False,
            "nli_hypothesis": claim,
            "evidence_type": "DIRECT",
            "evidence_type_reason": (
                "Exact operative wording from the indexed Right to Education Act; "
                "matched to the specific statutory proposition."
            ),
            "similarity": None,
            "nli_label": "NOT_RUN",
            "nli_confidence": None,
            "nli_probabilities": {},
            "relevant": True,
            "act_match": True,
            "section_match": False,
            "section_heading_match": True,
            "index_or_cover_page": False,
            "scope_conflict": False,
            "scope_note": None,
            "verification_method": "EXACT_STATUTORY_TEXT",
            "provision_checked": provision_name
        }

    atomic = []
    passages = []
    checks = [
        (
            "The Act grants every child aged six to fourteen the right to free and compulsory education.",
            entitlement,
            "Section 3(1) — age eligibility and right to free and compulsory education"
        ),
        (
            "The Act defines elementary education as education from Class I to Class VIII.",
            definition,
            "Section 2(f) — definition of elementary education"
        )
    ]

    for atomic_claim, entry, provision_name in checks:
        if entry is None:
            atomic.append({
                "claim": atomic_claim,
                "verdict": "INSUFFICIENT_EVIDENCE",
                "explanation": f"The indexed RTE text did not contain the required wording for {provision_name}.",
                "passages": [],
                "scope": _scope(atomic_claim),
                "verification_method": "EXACT_STATUTORY_TEXT"
            })
        else:
            passage = make_passage(entry, provision_name)
            passages.append(passage)
            atomic.append({
                "claim": atomic_claim,
                "verdict": "SUPPORTED",
                "explanation": f"Supported by {provision_name} in the indexed RTE Act.",
                "passages": [passage],
                "scope": _scope(atomic_claim),
                "verification_method": "EXACT_STATUTORY_TEXT"
            })

    overall = "SUPPORTED" if all(x["verdict"] == "SUPPORTED" for x in atomic) else "INSUFFICIENT_EVIDENCE"
    explanation = (
        "Both statutory elements were found: Section 3(1) provides the age-based right, "
        "and Section 2(f) defines elementary education as Class I to Class VIII."
        if overall == "SUPPORTED" else
        "At least one required RTE statutory provision was not found in the indexed text; the combined claim is not marked supported."
    )

    return {
        "atomic_claims": [x["claim"] for x in atomic],
        "atomic_results": atomic,
        "passages": passages,
        "overall_verdict": overall,
        "overall_explanation": explanation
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
                int(data.get("top_k", 10))
            )
        )

    except (TypeError, ValueError):

        top_k = 5

    try:

        resources = _resources(
            load_nli=True
        )

        # The RTE age entitlement and the statutory definition of
        # elementary education are in separate indexed chunks. Check both
        # exact provisions together for this narrowly defined claim type.
        rte_scope_result = _rte_combined_scope_result(claim, resources)
        if rte_scope_result is not None:
            return jsonify({
                "claim": claim,
                "top_k": top_k,
                "overall_verdict": rte_scope_result["overall_verdict"],
                "overall_explanation": rte_scope_result["overall_explanation"],
                "atomic_claims": rte_scope_result["atomic_claims"],
                "atomic_results": rte_scope_result["atomic_results"],
                "passages": rte_scope_result["passages"],
                "knowledge_base": (
                    "Only the legal documents indexed by this installation were checked."
                )
            })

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
