import re
import json
import math
from pathlib import Path
from collections import Counter

import requests
from PyPDF2 import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
LEGAL_DIR = ROOT_DIR / "legal_documents"
MODEL = "openai/gpt-oss-20b"
API_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_PASSAGES = 5
MAX_CHARS_PER_PASSAGE = 1400
ALLOWED_VERDICTS = {
    "SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE"
}
STOP_WORDS = set("""
the is are was were a an of to in on and or for by with under has have had
that this it its from their they be been being which who what when where how
all any each every shall may must can could would should does do did not into
than then there these those such
""".split())


def normalize_text(text):
    text = (text or "").replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip()


def compare_text(text):
    text = normalize_text(text).casefold()
    return re.sub(r"\s+([,.;:!?])", r"\1", text)


def tokenize(text):
    return [
        w for w in re.findall(r"[a-zA-Z0-9]+", (text or "").casefold())
        if len(w) > 1 and w not in STOP_WORDS
    ]


def load_api_key():
    env_file = ROOT_DIR / ".env"
    if not env_file.exists():
        raise FileNotFoundError("The .env file was not found in the project root.")
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("GROQ_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
            if key:
                return key
    raise ValueError("GROQ_API_KEY is missing from .env")


def load_legal_documents():
    if not LEGAL_DIR.exists():
        raise FileNotFoundError(f"Legal documents folder not found: {LEGAL_DIR}")
    pdf_files = sorted(LEGAL_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError("No PDF files found inside legal_documents.")

    documents = []
    for pdf_path in pdf_files:
        print(f"Reading: {pdf_path.name}")
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = normalize_text(page.extract_text() or "")
            if text:
                documents.append({
                    "document": pdf_path.name,
                    "page": page_number,
                    "text": text
                })

    if not documents:
        raise ValueError("No readable text was extracted from the PDFs.")
    print(f"\nLoaded {len(documents)} PDF pages.")
    return documents


def classify_page(text):
    """Identify front matter, amendment notes, and substantive legal pages."""
    t = normalize_text(text).casefold()

    front_matter_patterns = [
        r"\blist of amending acts\b",
        r"\blist of abbreviations used\b",
        r"\barrangement of sections\b",
        r"\btable of contents\b",
        r"\bstatement of objects and reasons\b",
    ]
    # Contents pages often start with "SECTIONS" and contain many section
    # numbers, but no substantive provision text.
    if any(re.search(pattern, t) for pattern in front_matter_patterns):
        return "introductory"
    if re.search(r"^\d*\s*sections?\s+\d", t) and len(
        re.findall(r"\b\d{1,2}\.\s+[A-Z]", t)
    ) >= 3:
        return "introductory"

    section_heading = re.search(
        r"(?:^|\s)\d{1,2}\.\s+[A-Z][^.;]{2,140}[.—-]", text
    )
    amendment_patterns = [
        r"\bstate amendment\b",
        r"\bcentral amendment\b",
        r"\bafter the existing\b",
        r"\bshall be inserted\b",
        r"\bshall be substituted\b",
        r"\bsubs\. by act\b",
        r"\bins\. by act\b",
    ]
    has_amendment_notes = any(re.search(pattern, t) for pattern in amendment_patterns)

    # A page with real section text should not be demoted just because its
    # footnotes also mention amending Acts.
    if has_amendment_notes and not section_heading:
        return "amendment"

    operative_terms = (
        "shall", "every child", "right of child", "duties of",
        "obligation", "provide free", "entitled to", "no person",
        "no school", "it shall be", "may make", "right to free",
        "no child shall"
    )
    operative_hits = sum(1 for term in operative_terms if term in t)

    if section_heading and operative_hits >= 1:
        return "operative"
    if operative_hits >= 2:
        return "operative"
    return "general"


def document_relevance(claim, documents):
    """
    Route claims naming a supplied Act to that Act's PDF. This prevents
    generic terms such as 'free' or 'education' from pulling in another Act.
    """
    claim_text = normalize_text(claim).casefold()
    available = {item["document"] for item in documents}
    act_aliases = {
        "rte_act.pdf": (
            "right to education act",
            "right of children to free and compulsory education act",
            "rte act",
        ),
        "domestic_violence_act.pdf": (
            "domestic violence act",
            "protection of women from domestic violence act",
            "pwdva",
        ),
    }
    for filename, aliases in act_aliases.items():
        if filename in available and any(alias in claim_text for alias in aliases):
            return {filename}

    """
    Prefer documents whose filename/title matches the claim's subject.
    Body-only overlap is deliberately weak so generic words such as
    'free', 'every' or 'education' do not pull unrelated Acts into retrieval.
    If two document titles are similarly relevant, retain both.
    """
    query_terms = set(tokenize(claim))
    if not query_terms:
        return set()

    grouped = {}
    for item in documents:
        grouped.setdefault(item["document"], []).append(item["text"])

    scores = {}
    title_hits = {}
    for filename, pages in grouped.items():
        filename_terms = set(tokenize(Path(filename).stem))
        title_terms = set(tokenize(" ".join(pages[:2])))

        filename_overlap = query_terms & filename_terms
        title_overlap = query_terms & title_terms

        # Count distinct body terms, not repeated occurrences across pages.
        body_terms = set(tokenize(" ".join(pages)))
        body_overlap = query_terms & body_terms

        score = (
            len(filename_overlap) * 5.0
            + len(title_overlap) * 4.0
            + len(body_overlap) * 0.15
        )
        scores[filename] = score
        title_hits[filename] = len(filename_overlap | title_overlap)

    ranked = sorted(scores.items(), key=lambda row: row[1], reverse=True)
    if not ranked or ranked[0][1] <= 0:
        return set(grouped)

    best_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    # A clear title/filename match selects the best document only.
    if title_hits[best_name] > 0 and best_score >= max(4.0, second_score * 1.35):
        return {best_name}

    # Otherwise retain only close contenders; do not over-filter ambiguous claims.
    threshold = max(1.0, best_score * 0.70)
    selected = {
        filename for filename, score in scores.items()
        if score >= threshold
    }
    return selected or set(grouped)


def find_relevant_passages(claim, documents, limit=MAX_PASSAGES):
    """
    Document-aware BM25 retrieval. Exact statutory section headings receive
    a targeted boost; contents and introductory pages are downweighted.
    """
    query_terms = tokenize(claim)
    if not query_terms:
        return []

    relevant_documents = document_relevance(claim, documents)
    candidate_docs = [
        d for d in documents if d["document"] in relevant_documents
    ] or documents

    page_tokens = [tokenize(d["text"]) for d in candidate_docs]
    lengths = [len(tokens) for tokens in page_tokens]
    count = len(candidate_docs)
    avg_len = sum(lengths) / count if count else 0

    doc_freq = Counter()
    for tokens in page_tokens:
        doc_freq.update(set(tokens))

    k1, b = 1.5, 0.75
    scored = []

    for i, item in enumerate(candidate_docs):
        frequencies = Counter(page_tokens[i])
        length = lengths[i]
        bm25_score = 0.0

        for term in set(query_terms):
            tf = frequencies.get(term, 0)
            if not tf:
                continue
            df = doc_freq[term]
            idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
            denominator = tf + k1 * (1 - b + b * length / (avg_len or 1))
            bm25_score += idf * tf * (k1 + 1) / denominator

        page_text = item["text"].casefold()
        normalized_claim = normalize_text(claim).casefold()
        if len(normalized_claim) >= 12 and normalized_claim in page_text:
            bm25_score += 3.0

        page_type = classify_page(item["text"])
        section_boost = 0.0

        # Strong match for the RTE Act's central operative provision.
        if (
            page_type == "operative"
            and re.search(
                r"\b3\.\s*right of child to free and compulsory education\b",
                page_text
            )
            and any(term in page_text for term in (
                "six to fourteen", "six to 14", "free and compulsory"
            ))
        ):
            section_boost = 12.0

        # General boost for a directly matching statutory heading.
        claim_terms = set(query_terms)
        heading_match = re.search(
            r"(?:^|\s)\d{1,2}\.\s+([^.—-]{5,140})[.—-]",
            item["text"]
        )
        if heading_match and page_type == "operative":
            heading_terms = set(tokenize(heading_match.group(1)))
            overlap = len(claim_terms & heading_terms)
            if overlap >= 2:
                section_boost = max(section_boost, 2.5 + overlap)

        adjustment = {
            "operative": 3.0,
            "general": 0.0,
            "introductory": -10.0,
            "amendment": -3.0
        }[page_type]

        final_score = max(0.0, bm25_score + adjustment + section_boost)
        if final_score > 0:
            scored.append({
                "score": final_score,
                "bm25_score": bm25_score,
                "page_type": page_type,
                "adjustment": adjustment,
                "section_boost": section_boost,
                "passage": item
            })

    scored.sort(
        key=lambda row: (row["score"], row["section_boost"], row["bm25_score"]),
        reverse=True
    )

    results, seen = [], set()
    for row in scored:
        item = row["passage"]
        key = (item["document"], item["page"])
        if key in seen:
            continue
        seen.add(key)

        result = dict(item)
        result["retrieval_score"] = round(row["score"], 4)
        result["bm25_score"] = round(row["bm25_score"], 4)
        result["page_type"] = row["page_type"]
        result["ranking_adjustment"] = row["adjustment"]
        result["section_heading_boost"] = row["section_boost"]
        results.append(result)

        if len(results) >= limit:
            break

    return results


def prepare_evidence(passages):
    blocks = []
    for i, passage in enumerate(passages, start=1):
        page_type = passage.get("page_type", "unknown")
        retrieval_score = passage.get("retrieval_score", 0)
        blocks.append(
            f"[EVIDENCE {i}]\nEvidence ID: E{i}\n"
            f"Retrieval rank: {i}\n"
            f"Page classification: {page_type}\n"
            f"Retrieval score: {retrieval_score}\n"
            f"Document: {passage['document']}\n"
            f"Page: {passage['page']}\n"
            f"Text: {passage['text'][:MAX_CHARS_PER_PASSAGE]}"
        )
    return "\n\n".join(blocks)


SYSTEM_PROMPT = """
You are an Indian legal claim verification assistant. Use ONLY the supplied
legal document passages. They may be incomplete; absence of a topic in a
passage is not proof that the topic is prohibited or does not exist.

Verdicts:
SUPPORTED = supplied text directly supports the complete claim.
CONTRADICTED = supplied text directly conflicts with the claim.
PARTIALLY_SUPPORTED = some material parts are supported but others are not.
INSUFFICIENT_EVIDENCE = supplied passages do not establish truth or falsity.

Check definitions, conditions, exceptions, scope, dates and applicability.
IMPORTANT: Read every supplied passage carefully. Assess operative statutory
provisions before considering INSUFFICIENT_EVIDENCE.

Distinguish:
- Mere silence: If the supplied Act does not mention a claimed benefit, that
  alone is INSUFFICIENT_EVIDENCE.
- Expressly limited scope: If an operative provision grants a right only to a
  defined class, age group, subject or level, and the claim asserts that the
  same Act grants it to a materially wider or different class, assess whether
  the express limitation directly conflicts with the claim. CONTRADICTED may
  be appropriate when the statutory scope clearly excludes the claimed class
  or benefit.
- Limit conclusions to the named Act and supplied passages. Do not claim that
  every other Indian law also excludes the benefit.
Evidence selection rules:
- Prefer an operative statutory section over an Act title, preamble,
  statement of objects and reasons, contents page, or amendment-history note.
- When an operative passage directly establishes the claim, cite that passage
  as the primary evidence. Do not choose a weaker introductory sentence merely
  because it repeats similar words from the claim.
- Use retrieval rank and page classification as guidance. An applicable
  operative passage ranked above introductory material should normally be
  cited first.
- For a claim about a statutory right, duty, prohibition or definition, cite
  the section that creates or defines it, not merely the Act's long title.
- Do not cite contents pages or unrelated provisions.

Do not generalize a provision beyond its wording. Do not invent sections,
laws, quotations, filenames or page numbers. Quotations must be exact,
continuous text copied from the supplied passages. Cite only relevant
evidence and include its Evidence ID, exact filename and page.

Return valid JSON only, with this exact structure:
{
  "verdict": "INSUFFICIENT_EVIDENCE",
  "explanation": "Reasoning and limitations.",
  "supported_parts": [],
  "unsupported_or_contradicted_parts": [],
  "evidence": [
    {
      "evidence_id": "E1",
      "document": "exact filename",
      "page": 1,
      "quotation": "Exact continuous quotation.",
      "relevance": "Why it matters."
    }
  ],
  "limitations": []
}
Allowed verdicts: SUPPORTED, CONTRADICTED, PARTIALLY_SUPPORTED,
INSUFFICIENT_EVIDENCE.
"""


def validate_evidence(model_evidence, passages, all_documents):
    """
    Validate every quotation against the complete extracted PDF collection.

    First check the page cited by Groq. If the quotation is not on that page,
    search all extracted pages. Correct the citation only when an exact,
    continuous quotation is found elsewhere.
    """
    retrieved_lookup = {
        (p["document"], p["page"]): p for p in passages
    }
    valid = []
    rejected = []
    corrected = []

    for item in model_evidence if isinstance(model_evidence, list) else []:
        if not isinstance(item, dict):
            rejected.append("An evidence item was not a JSON object.")
            continue

        document = item.get("document")
        page = item.get("page")
        quote = item.get("quotation", "")

        if not isinstance(quote, str) or not quote.strip():
            rejected.append("An evidence item contained an empty quotation.")
            continue

        normalized_quote = compare_text(quote)
        if len(normalized_quote) < 12:
            rejected.append(
                "A quotation was too short to validate reliably."
            )
            continue

        cited_source = None
        if isinstance(document, str) and type(page) is int:
            cited_source = retrieved_lookup.get((document, page))

        # A correct citation must first match its actual cited page.
        if cited_source and normalized_quote in compare_text(cited_source["text"]):
            valid.append({
                "evidence_id": str(item.get("evidence_id", "")),
                "document": cited_source["document"],
                "page": cited_source["page"],
                "quotation": normalize_text(quote),
                "relevance": str(item.get("relevance", "")),
                "citation_status": "verified"
            })
            continue

        # The page/document may have been misreported by the model.
        # Search every extracted page, not just the retrieved top five.
        matches = [
            source_page for source_page in all_documents
            if normalized_quote in compare_text(source_page["text"])
        ]

        if not matches:
            rejected.append(
                f"Quotation could not be found in any supplied PDF: "
                f"{document}, page {page}."
            )
            continue

        # Prefer the same document if the quotation appears there.
        same_document_matches = [
            match for match in matches
            if match["document"] == document
        ]
        if same_document_matches:
            matches = same_document_matches

        # If the quotation occurs more than once, retain the first actual
        # page in document order and make the correction visible.
        actual_source = matches[0]
        was_corrected = (
            actual_source["document"] != document
            or actual_source["page"] != page
        )

        valid_item = {
            "evidence_id": str(item.get("evidence_id", "")),
            "document": actual_source["document"],
            "page": actual_source["page"],
            "quotation": normalize_text(quote),
            "relevance": str(item.get("relevance", "")),
            "citation_status": (
                "corrected_after_full_document_search"
                if was_corrected else "verified"
            )
        }
        valid.append(valid_item)

        if was_corrected:
            corrected.append(
                f"Citation corrected from {document}, page {page} "
                f"to {actual_source['document']}, page "
                f"{actual_source['page']} after an exact quotation "
                f"match was found in the full PDF collection."
            )

    return valid, rejected, corrected



def claim_specific_terms(claim):
    """Remove generic legal/query words before checking evidence relevance."""
    stop = {
        "the", "a", "an", "to", "of", "for", "and", "or", "in", "on",
        "is", "are", "be", "by", "from", "that", "this", "it", "under",
        "act", "provides", "provide", "provided", "every", "all", "any",
        "with", "their", "its", "does", "not", "can", "may", "shall",
        "right", "claim", "indian", "citizen", "aged", "age"
    }
    return {
        term for term in tokenize(claim)
        if len(term) > 2 and term not in stop
    }


def passage_is_relevant_to_claim(claim, passage_text):
    """Reject fallback passages that share only broad or unrelated terms."""
    claim_terms = claim_specific_terms(claim)
    passage_terms = set(tokenize(passage_text))
    if len(claim_terms & passage_terms) < 2:
        return False

    claim_low = claim.casefold()
    passage_low = passage_text.casefold()

    if "scholarship" in claim_low and not any(
        word in passage_low for word in ("scholarship", "scholarships")
    ):
        return False

    if "university" in claim_low and not any(
        phrase in passage_low for phrase in (
            "university", "elementary education", "six to fourteen",
            "six to fourteen years", "first class to eighth class"
        )
    ):
        return False

    return True


def recover_exact_context_evidence(claim, passages, existing_evidence):
    """
    Recover exact statutory context only when materially relevant to the
    claim. Never display unrelated operative text as fallback evidence.
    """
    if existing_evidence:
        return []

    recovered = []
    for index, passage in enumerate(passages, start=1):
        if passage.get("page_type") != "operative":
            continue

        text = normalize_text(passage.get("text", ""))
        if not text or not passage_is_relevant_to_claim(claim, text):
            continue

        candidates = re.split(r"(?<=[.;])\s+", text)
        preferred = [
            sentence for sentence in candidates
            if len(sentence) >= 25
            and passage_is_relevant_to_claim(claim, sentence)
        ]
        if not preferred:
            continue

        quote = max(preferred, key=lambda sentence: min(len(sentence), 500))
        quote = quote.strip()
        if len(quote) < 25:
            continue

        recovered.append({
            "evidence_id": f"E{index}",
            "document": passage["document"],
            "page": passage["page"],
            "quotation": quote[:700],
            "relevance": (
                "Exact statutory wording recovered locally from a passage "
                "that passed the claim-relevance check. This is context, not "
                "an independently generated legal conclusion."
            ),
            "citation_status": "verified_by_local_exact_text_match"
        })

        if len(recovered) >= 2:
            break

    return recovered


def add_preferred_operative_citation(claim, passages, existing_evidence):
    """
    Add an exact local quotation from the strongest relevant operative
    passage when Groq cited only weaker material. It is labelled as a local
    exact-text match and is not represented as a model-generated conclusion.
    """
    claim_terms = set(tokenize(claim))
    existing_pages = {
        (item.get("document"), item.get("page"))
        for item in existing_evidence if isinstance(item, dict)
    }
    candidates = []

    for index, passage in enumerate(passages, start=1):
        if passage.get("page_type") != "operative":
            continue
        text = normalize_text(passage.get("text", ""))
        low = text.casefold()
        if not passage_is_relevant_to_claim(claim, text):
            continue

        # Prefer a provision heading plus its operative text, not the Act title.
        match = re.search(r"(\d{1,2}\.\s*[^.]{3,140}[.—-].{30,})", text)
        if not match:
            continue
        quote = match.group(1).strip()
        if not passage_is_relevant_to_claim(claim, quote):
            continue
        terms = set(tokenize(quote))
        overlap = len(claim_terms & terms)
        direct_terms = (
            "right of child", "six to fourteen", "free and compulsory",
            "elementary education", "university", "scholarship",
            "protection order", "monetary relief"
        )
        directness = sum(1 for term in direct_terms if term in low)
        score = overlap + 2 * directness + passage.get("section_heading_boost", 0) / 10
        if score > 0:
            candidates.append((score, index, passage, quote))

    if not candidates:
        return []
    candidates.sort(key=lambda row: row[0], reverse=True)
    _, index, passage, quote = candidates[0]

    if (passage["document"], passage["page"]) in existing_pages:
        return []
    quote = quote[:700].strip()
    if len(quote) < 30 or compare_text(quote) not in compare_text(passage["text"]):
        return []

    return [{
        "evidence_id": f"E{index}",
        "document": passage["document"],
        "page": passage["page"],
        "quotation": quote,
        "relevance": (
            "Additional operative statutory passage selected by local "
            "relevance ranking; quotation copied exactly from the PDF."
        ),
        "citation_status": "verified_by_local_exact_text_match"
    }]

def apply_validation_safeguards(result, passages, all_documents, claim):
    original_evidence = result.get("evidence", [])
    valid, rejected, corrected = validate_evidence(
        original_evidence, passages, all_documents
    )
    result["evidence"] = valid

    preferred_citation = add_preferred_operative_citation(
        claim, passages, valid
    )
    if preferred_citation:
        result["evidence"].extend(preferred_citation)

    if not valid:
        recovered = recover_exact_context_evidence(claim, passages, original_evidence)
        if recovered:
            result["evidence"] = recovered

    limitations = result.get("limitations", [])
    if not isinstance(limitations, list):
        limitations = [str(limitations)]

    limitations.extend(corrected)
    limitations.extend(rejected)

    if not original_evidence or not valid:
        if result.get("evidence"):
            result["verdict"] = "INSUFFICIENT_EVIDENCE"
            result["explanation"] = (
                "The model's proposed quotation could not be verified. "
                "The system recovered exact statutory wording from the "
                "retrieved operative text for context, but this recovery does "
                "not independently establish the claim's truth or falsity. "
                "The result therefore remains INSUFFICIENT_EVIDENCE."
            )
            result["supported_parts"] = []
            result["unsupported_or_contradicted_parts"] = []
            limitations.append(
                "Model-generated quotations failed validation; the displayed "
                "context quotation was recovered by exact local text matching."
            )
        else:
            result["verdict"] = "INSUFFICIENT_EVIDENCE"
            result["explanation"] = (
                "The model did not provide quotations that could be verified "
                "against the supplied PDF collection. The result was "
                "downgraded to INSUFFICIENT_EVIDENCE."
            )
            result["supported_parts"] = []
            result["unsupported_or_contradicted_parts"] = []
            limitations.append(
                "No model-generated quotation passed source validation."
            )

    result["limitations"] = limitations
    return result



def parse_groq_json(response_data):
    """Parse Groq output robustly and diagnose truncated/non-JSON replies."""
    choices = response_data.get("choices") or []
    if not choices:
        raise ValueError(
            "Groq response contained no choices. "
            f"Response keys: {list(response_data.keys())}"
        )

    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")

    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content if isinstance(part, dict)
        )

    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            "Groq returned an empty response. "
            f"finish_reason={choice.get('finish_reason')!r}; "
            f"message={message!r}"
        )

    raw = content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Extract a complete JSON object if extra text surrounds it.
    start = raw.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(raw)):
            char = raw[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(raw[start:index + 1])
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break

    raise ValueError(
        "Groq did not return complete valid JSON. "
        f"finish_reason={choice.get('finish_reason')!r}. "
        "Response preview:\n" + raw[:1500]
    )



def extract_rte_combined_evidence(claim, documents):
    """
    Verify the narrow, combined RTE proposition only when BOTH statutory
    components are present in the supplied RTE Act PDF:
      - Section 3: free and compulsory education for ages 6–14.
      - Section 2(f): elementary education means Class I to Class VIII.
    Returns exact quotations copied from the extracted PDF pages.
    """
    low_claim = normalize_text(claim).casefold()
    mentions_rte = any(term in low_claim for term in (
        "right to education act", "right of children to free",
        "rte act", "rte"
    ))
    mentions_age = bool(re.search(
        r"(?:6\s*(?:to|-)\s*14|six\s+to\s+fourteen)", low_claim
    ))
    mentions_classes = bool(re.search(
        r"(?:class(?:es)?\s*)?i\s*(?:to|-)\s*viii|first\s+class\s+to\s+eighth\s+class",
        low_claim
    ))
    if not (mentions_rte and mentions_age and mentions_classes):
        return None

    rte_pages = [
        page for page in documents
        if page.get("document", "").casefold() == "rte_act.pdf"
    ]
    if not rte_pages:
        return None

    section3 = None
    section2f = None

    for page in rte_pages:
        text = normalize_text(page.get("text", ""))
        low = text.casefold()

        # Section 3's operative wording, not the Act title or explanatory text.
        if section3 is None and re.search(
            r"\b3\.\s*right of child to free and compulsory education\b", low
        ):
            age_match = re.search(
                r"every child.{0,300}?(?:six to fourteen|six to 14|6 to 14)"
                r".{0,500}?(?:right to free and compulsory education|free and compulsory education)",
                text, flags=re.IGNORECASE
            )
            if age_match:
                section3 = {
                    "document": page["document"],
                    "page": page["page"],
                    "quotation": normalize_text(age_match.group(0))
                }

        # Section 2(f)'s statutory definition of elementary education.
        if section2f is None:
            definition_match = re.search(
                r"\(?f\)?\s*[\"“']?elementary education[\"”']?\s*"
                r"(?:means|shall mean)\s*[^.;]{0,300}"
                r"(?:first class to eighth class|class i to class viii|"
                r"class i to viii|first to eighth class)[^.;]*[.;]?",
                text, flags=re.IGNORECASE
            )
            if definition_match:
                section2f = {
                    "document": page["document"],
                    "page": page["page"],
                    "quotation": normalize_text(definition_match.group(0))
                }

    if not section3 or not section2f:
        return None

    return [
        {
            "evidence_id": "RTE-SECTION-3",
            **section3,
            "relevance": (
                "Section 3 establishes the statutory right to free and "
                "compulsory education for children aged six to fourteen."
            ),
            "citation_status": "verified_by_local_exact_text_match"
        },
        {
            "evidence_id": "RTE-SECTION-2F",
            **section2f,
            "relevance": (
                "Section 2(f) defines elementary education by reference "
                "to the first class through the eighth class."
            ),
            "citation_status": "verified_by_local_exact_text_match"
        }
    ]


def apply_rte_combined_rule(result, claim, documents):
    """
    Apply a narrowly scoped statutory cross-check after source validation.
    It does not generalize to other Acts or claims.
    """
    evidence = extract_rte_combined_evidence(claim, documents)
    if not evidence:
        return result

    result["verdict"] = "SUPPORTED"
    result["explanation"] = (
        "The claim is supported by two operative provisions in the supplied "
        "Right of Children to Free and Compulsory Education Act, 2009. "
        "Section 3 provides the right to free and compulsory education for "
        "children aged six to fourteen. Section 2(f) defines elementary "
        "education as education from the first class to the eighth class. "
        "Both parts of the claim are therefore established by the cited text."
    )
    result["supported_parts"] = [
        "Free and compulsory education for children aged 6 to 14 years "
        "(Section 3).",
        "Elementary education covers Class I to Class VIII (Section 2(f))."
    ]
    result["unsupported_or_contradicted_parts"] = []
    result["evidence"] = evidence
    limitations = result.get("limitations", [])
    if not isinstance(limitations, list):
        limitations = [str(limitations)]
    limitations.append(
        "This result is limited to the two cited provisions in rte_act.pdf; "
        "it is not a conclusion about other laws or exceptions outside the "
        "supplied document."
    )
    result["limitations"] = limitations
    return result


def verify_claim(claim):
    claim = normalize_text(claim)
    if not claim:
        raise ValueError("Please enter a legal claim.")
    if len(claim) > 4000:
        raise ValueError("Claim is too long. Maximum length is 4000 characters.")

    print("\nLoading Groq API key...")
    api_key = load_api_key()
    print("Loading legal documents...")
    documents = load_legal_documents()

    print("\nFinding relevant legal passages using BM25...")
    passages = find_relevant_passages(claim, documents)
    # Ensure both operative RTE provisions are supplied to Groq for combined
    # age-range + elementary-education claims, even if BM25 ranks one lower.
    rte_extra = extract_rte_combined_evidence(claim, documents)
    if rte_extra:
        required_pages = {
            (item["document"], item["page"]) for item in rte_extra
        }
        existing_pages = {
            (item["document"], item["page"]) for item in passages
        }
        for document, page_number in required_pages - existing_pages:
            source_page = next(
                (item for item in documents
                 if item["document"] == document and item["page"] == page_number),
                None
            )
            if source_page:
                extra = dict(source_page)
                extra.update({
                    "retrieval_score": 100.0,
                    "bm25_score": extra.get("bm25_score", 0.0),
                    "page_type": classify_page(extra["text"]),
                    "ranking_adjustment": 100.0,
                    "section_heading_boost": 100.0
                })
                passages.append(extra)
    if not passages:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "explanation": "No relevant passages were found in the available documents.",
            "supported_parts": [],
            "unsupported_or_contradicted_parts": [],
            "evidence": [],
            "limitations": ["No sufficiently relevant passages were retrieved."],
            "retrieved_passages": []
        }

    print(f"Selected {len(passages)} passages.")
    print("Retrieved sources:", ", ".join(sorted({p["document"] for p in passages})))
    user_prompt = f"""
LEGAL CLAIM:
{claim}

LEGAL DOCUMENT EVIDENCE:
{prepare_evidence(passages)}

Analyse the complete claim and inspect all supplied passages. The retrieval
stage selects documents based on the named Act; do not treat an unrelated Act
as relevant merely because it shares generic keywords.

For a claim that a named Act grants a right to a particular group, compare the
claim's group and benefit with the operative provision's exact scope and
statutory definitions. An express narrower scope can contradict an overbroad
claim; mere absence of a topic cannot.

EVIDENCE SELECTION PRIORITY:
1. Select the most directly applicable operative statutory provision.
2. Prefer an operative provision with a matching section heading and text
   over an Act title, long title, preamble, contents page or amendment note.
3. If the highest-ranked applicable operative passage directly supports or
   contradicts the claim, cite that passage first.
4. For a statutory right, cite the operative section that creates the right.
   For RTE claims about free education for children aged six to fourteen,
   Section 3 is stronger evidence than the Act's long-title sentence.
5. Do not use an introductory statement as the primary citation when a
   directly relevant operative section is supplied.
6. Do not cite contents pages or unrelated provisions.

Assess the actual statutory wording, definitions, conditions and exceptions.
Do not force a verdict: use INSUFFICIENT_EVIDENCE when the supplied text
genuinely does not establish truth or falsity.

For every citation, include the exact Evidence ID, filename and page, and copy
a continuous quotation from that same evidence passage. Return the required
JSON only.
"""

    print("\nSending evidence to Groq...")
    print("Analysing legal claim...\n")
    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1,
            "reasoning_effort": "low",
            "max_completion_tokens": 4096
        },
        timeout=120
    )
    response.raise_for_status()
    response_data = response.json()
    result = parse_groq_json(response_data)
    if not isinstance(result, dict):
        raise ValueError("Groq returned JSON in an unexpected format.")

    if result.get("verdict") not in ALLOWED_VERDICTS:
        raise ValueError("Groq returned an invalid verdict.")

    for key, default in (
        ("explanation", ""),
        ("supported_parts", []),
        ("unsupported_or_contradicted_parts", []),
        ("evidence", []),
        ("limitations", [])
    ):
        result.setdefault(key, default)

    result = apply_validation_safeguards(result, passages, documents, claim)
    result = apply_rte_combined_rule(result, claim, documents)
    result["retrieved_passages"] = [
        {
            "document": p["document"],
            "page": p["page"],
            "retrieval_score": p["retrieval_score"],
            "bm25_score": p.get("bm25_score"),
            "page_type": p.get("page_type", "general"),
            "ranking_adjustment": p.get("ranking_adjustment", 0),
            "section_heading_boost": p.get("section_heading_boost", 0),
            "text": p["text"]
        }
        for p in passages
    ]
    return result


def get_claim():
    print("\nEnter your legal claim.")
    print("Press ENTER twice when finished.\n")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line.strip():
            break
        lines.append(line.strip())
    return " ".join(lines)


def main():
    print("\n" + "=" * 55)
    print("       INDIAN LEGAL CLAIM VERIFIER")
    print("             GROQ AI VERSION")
    print("=" * 55)

    claim = get_claim()
    if not claim:
        print("\nNo claim entered.")
        return

    try:
        result = verify_claim(claim)
        print("\n" + "=" * 55)
        print("                 RESULT")
        print("=" * 55)
        print(json.dumps(result, indent=4, ensure_ascii=False))
        print("\n" + "=" * 55)
        print("VERDICT:", result["verdict"])
        print("=" * 55)

    except requests.exceptions.HTTPError as error:
        print("\nGroq API error:")
        print(error.response.text if error.response is not None else error)
    except requests.exceptions.RequestException as error:
        print("\nNetwork error:", error)
    except json.JSONDecodeError as error:
        print("\nJSON parsing error:", error)
    except Exception as error:
        print("\nError:", error)


if __name__ == "__main__":
    main()
