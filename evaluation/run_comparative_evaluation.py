import csv
import json
import re
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import requests

# ---------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "evaluation" / "legal_claim_evaluation_dataset.csv"
OUTPUT_DIR = ROOT_DIR / "evaluation" / "results"
PROGRESS_PATH = OUTPUT_DIR / "comparative_predictions.json"
RESULTS_CSV = OUTPUT_DIR / "comparative_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "evaluation_metrics.json"
CONFUSION_PATH = OUTPUT_DIR / "confusion_matrices.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_VERDICTS = {
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
}
APPROACHES = ("LLM_ONLY", "LLM_RAG", "PROPOSED")

# Conservative spacing between API calls. Increase this if your
# Groq account continues returning rate-limit responses.
MIN_SECONDS_BETWEEN_REQUESTS = 8
MAX_429_RETRIES = 5
DEFAULT_429_WAIT = 30

sys.path.insert(0, str(ROOT_DIR))
import backend.groq_verifier as verifier


# ---------------------------------------------------------
# RATE-LIMIT HANDLING
# ---------------------------------------------------------

_original_post = requests.post
_last_request_time = 0.0


def parse_wait_seconds(value):
    """Parse Retry-After values such as '12' or reset values such as '1m2.5s'."""
    if not value:
        return None

    value = str(value).strip()

    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    total = 0.0
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", value, re.I)
    if not matches:
        return None

    for amount, unit in matches:
        number = float(amount)
        unit = unit.lower()
        total += number / 1000 if unit == "ms" else (
            number * 3600 if unit == "h" else
            number * 60 if unit == "m" else number
        )

    return total


def suggested_wait(response, retry_number):
    headers = response.headers if response is not None else {}

    candidates = [
        parse_wait_seconds(headers.get("Retry-After")),
        parse_wait_seconds(headers.get("x-ratelimit-reset-requests")),
        parse_wait_seconds(headers.get("x-ratelimit-reset-tokens")),
    ]
    valid = [value for value in candidates if value is not None]

    # Never retry immediately. If Groq gives a reset time, honour it.
    exponential = min(DEFAULT_429_WAIT * (2 ** (retry_number - 1)), 180)
    return max([exponential, 5.0] + valid)


def rate_limited_post(*args, **kwargs):
    """Shared requests.post wrapper used by both this runner and the verifier."""
    global _last_request_time

    elapsed = time.monotonic() - _last_request_time
    if elapsed < MIN_SECONDS_BETWEEN_REQUESTS:
        time.sleep(MIN_SECONDS_BETWEEN_REQUESTS - elapsed)

    for attempt in range(1, MAX_429_RETRIES + 2):
        response = _original_post(*args, **kwargs)
        _last_request_time = time.monotonic()

        if response.status_code != 429:
            return response

        if attempt > MAX_429_RETRIES:
            return response

        wait = suggested_wait(response, attempt)
        print(
            f"\nGroq rate limit (429). Waiting {wait:.0f} seconds "
            f"before retry {attempt}/{MAX_429_RETRIES}..."
        )
        time.sleep(wait)

    return response


# Patch the shared requests module. verify_claim() uses requests.post too.
requests.post = rate_limited_post


# ---------------------------------------------------------
# DATASET AND PROGRESS
# ---------------------------------------------------------

def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    with open(DATASET_PATH, "r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The evaluation dataset is empty.")

    required = {"claim_id", "claim", "document", "expected_verdict"}
    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

    for row in rows:
        row["expected_verdict"] = row["expected_verdict"].strip().upper()
        if row["expected_verdict"] not in ALLOWED_VERDICTS:
            raise ValueError(
                f"Invalid expected verdict for {row['claim_id']}: "
                f"{row['expected_verdict']}"
            )

    return rows


def load_progress():
    if not PROGRESS_PATH.exists():
        return {}

    try:
        with open(PROGRESS_PATH, "r", encoding="utf-8") as file:
            saved = json.load(file)
        if isinstance(saved, list):
            return {
                row["claim_id"]: row
                for row in saved
                if isinstance(row, dict) and row.get("claim_id")
            }
    except (json.JSONDecodeError, OSError) as error:
        print(f"Could not read old progress file: {error}")

    return {}


def save_progress(progress):
    ordered = list(progress.values())

    temp_path = PROGRESS_PATH.with_suffix(".tmp")
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(ordered, file, indent=4, ensure_ascii=False)
    temp_path.replace(PROGRESS_PATH)


def is_successful(row, approach):
    verdict = row.get(f"{approach}_verdict")
    return verdict in ALLOWED_VERDICTS


def record_error(row, approach, error):
    row[f"{approach}_verdict"] = "ERROR"
    row[f"{approach}_error"] = str(error)
    row[f"{approach}_explanation"] = ""


# ---------------------------------------------------------
# GROQ CALL AND BASELINES
# ---------------------------------------------------------

def call_groq(system_prompt, user_prompt):
    api_key = verifier.load_api_key()

    response = requests.post(
        verifier.API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": verifier.MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "reasoning_effort": "low",
            "max_completion_tokens": 4096,
        },
        timeout=120,
    )
    response.raise_for_status()

    result = verifier.parse_groq_json(response.json())
    verdict = str(result.get("verdict", "")).upper().strip()

    if verdict not in ALLOWED_VERDICTS:
        raise ValueError(f"Invalid verdict returned by Groq: {verdict}")

    result["verdict"] = verdict
    return result


def run_llm_only(claim, document_name):
    system_prompt = """
You are evaluating a claim about a named Indian legal Act.
Use pretrained knowledge only. Do not retrieve or consult supplied documents.
Classify whether the named Act supports the claim.

Verdicts:
SUPPORTED = the Act supports the complete claim.
CONTRADICTED = the claim conflicts with the Act's provisions or scope.
PARTIALLY_SUPPORTED = only some material parts are supported.
INSUFFICIENT_EVIDENCE = you cannot determine the answer reliably.

Limit your conclusion to the named Act. Do not assume a benefit is absent
from every other Indian law merely because you are uncertain.

Return valid JSON only:
{
  "verdict": "INSUFFICIENT_EVIDENCE",
  "explanation": "Brief explanation.",
  "evidence": []
}
"""
    user_prompt = f"""
NAMED LEGAL DOCUMENT: {document_name}

CLAIM: {claim}

Classify using pretrained knowledge only. Return JSON only.
"""
    return call_groq(system_prompt, user_prompt)


def run_llm_rag(claim, documents):
    passages = verifier.find_relevant_passages(claim, documents)

    if not passages:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "explanation": "No relevant passages were retrieved.",
            "evidence": [],
            "retrieved_passages": [],
        }

    user_prompt = f"""
LEGAL CLAIM:
{claim}

RETRIEVED LEGAL DOCUMENT PASSAGES:
{verifier.prepare_evidence(passages)}

Evaluate the claim using only the supplied passages.

Use these verdicts:
SUPPORTED, CONTRADICTED, PARTIALLY_SUPPORTED, INSUFFICIENT_EVIDENCE.

Do not treat the absence of a topic in retrieved passages as proof that
the topic is prohibited or does not exist.

Return JSON only, with verdict, explanation and evidence.
"""
    result = call_groq(verifier.SYSTEM_PROMPT, user_prompt)
    result["retrieved_passages"] = [
        {
            "document": passage["document"],
            "page": passage["page"],
            "text": passage["text"],
        }
        for passage in passages
    ]
    return result


def run_proposed(claim, documents):
    # Reuse the already-loaded PDF pages. verify_claim() calls this
    # module-level function, so it does not reread the PDFs for each claim.
    return verifier.verify_claim(claim)


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def calculate_metrics(rows):
    labels = sorted(ALLOWED_VERDICTS)
    metrics = {}
    all_confusions = {}

    for approach in APPROACHES:
        valid_rows = [
            row for row in rows
            if row.get(f"{approach}_verdict") in ALLOWED_VERDICTS
        ]

        confusion = {
            actual: {predicted: 0 for predicted in labels}
            for actual in labels
        }

        total = len(valid_rows)
        correct = 0
        per_class = []

        for row in valid_rows:
            actual = row["expected_verdict"]
            predicted = row[f"{approach}_verdict"]
            confusion[actual][predicted] += 1
            correct += int(actual == predicted)

        for label in labels:
            tp = confusion[label][label]
            fp = sum(confusion[actual][label] for actual in labels if actual != label)
            fn = sum(confusion[label][predicted] for predicted in labels if predicted != label)

            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )
            per_class.append((precision, recall, f1))

        metrics[approach] = {
            "evaluated_claims": total,
            "failed_or_pending_claims": len(rows) - total,
            "accuracy": round(correct / total, 4) if total else None,
            "macro_precision": round(
                sum(item[0] for item in per_class) / len(labels), 4
            ) if total else None,
            "macro_recall": round(
                sum(item[1] for item in per_class) / len(labels), 4
            ) if total else None,
            "macro_f1": round(
                sum(item[2] for item in per_class) / len(labels), 4
            ) if total else None,
        }
        all_confusions[approach] = confusion

    return metrics, all_confusions


def export_results(rows):
    # Use the union of keys because some rows may contain error fields.
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    with open(RESULTS_CSV, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    metrics, confusion = calculate_metrics(rows)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    with open(CONFUSION_PATH, "w", encoding="utf-8") as file:
        json.dump(confusion, file, indent=4)

    return metrics


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("=" * 68)
    print("       RESUMABLE COMPARATIVE LEGAL CLAIM EVALUATION")
    print("=" * 68)

    dataset = load_dataset()
    progress = load_progress()

    print(f"\nLoaded {len(dataset)} claims.")
    print(f"Existing progress entries: {len(progress)}")

    print("\nLoading legal PDFs once for retrieval and verification...")
    documents = verifier.load_legal_documents()

    # Cache the extracted pages for calls made inside verify_claim().
    verifier.load_legal_documents = lambda: documents

    for index, item in enumerate(dataset, start=1):
        claim_id = item["claim_id"]
        claim = item["claim"]
        document_name = item["document"]

        row = progress.get(claim_id, {
            "claim_id": claim_id,
            "claim": claim,
            "document": document_name,
            "expected_verdict": item["expected_verdict"],
        })

        # Keep the dataset's current reference fields authoritative.
        row.update({
            "claim_id": claim_id,
            "claim": claim,
            "document": document_name,
            "expected_verdict": item["expected_verdict"],
        })

        print("\n" + "-" * 68)
        print(f"Claim {index}/{len(dataset)}: {claim_id}")
        print(claim)
        print("Expected:", item["expected_verdict"])

        # Baseline 1
        if is_successful(row, "LLM_ONLY"):
            print("Baseline 1 already completed - skipping.")
        else:
            try:
                print("\nRunning Baseline 1: LLM-only...")
                result = run_llm_only(claim, document_name)
                row["LLM_ONLY_verdict"] = result["verdict"]
                row["LLM_ONLY_explanation"] = result.get("explanation", "")
                row["LLM_ONLY_error"] = ""
                print("LLM-only verdict:", result["verdict"])
            except Exception as error:
                record_error(row, "LLM_ONLY", error)
                print("LLM-only error:", error)

            progress[claim_id] = row
            save_progress(progress)

        # Baseline 2
        if is_successful(row, "LLM_RAG"):
            print("Baseline 2 already completed - skipping.")
        else:
            try:
                print("\nRunning Baseline 2: LLM + RAG...")
                result = run_llm_rag(claim, documents)
                row["LLM_RAG_verdict"] = result["verdict"]
                row["LLM_RAG_explanation"] = result.get("explanation", "")
                row["LLM_RAG_evidence"] = json.dumps(
                    result.get("evidence", []), ensure_ascii=False
                )
                row["LLM_RAG_retrieved_passages"] = json.dumps(
                    result.get("retrieved_passages", []), ensure_ascii=False
                )
                row["LLM_RAG_error"] = ""
                print("LLM + RAG verdict:", result["verdict"])
            except Exception as error:
                record_error(row, "LLM_RAG", error)
                row["LLM_RAG_evidence"] = "[]"
                print("LLM + RAG error:", error)

            progress[claim_id] = row
            save_progress(progress)

        # Proposed approach
        if is_successful(row, "PROPOSED"):
            print("Proposed approach already completed - skipping.")
        else:
            try:
                print("\nRunning Proposed Approach...")
                result = run_proposed(claim, documents)
                row["PROPOSED_verdict"] = result["verdict"]
                row["PROPOSED_explanation"] = result.get("explanation", "")
                row["PROPOSED_evidence"] = json.dumps(
                    result.get("evidence", []), ensure_ascii=False
                )
                row["PROPOSED_error"] = ""
                print("Proposed verdict:", result["verdict"])
            except Exception as error:
                record_error(row, "PROPOSED", error)
                row["PROPOSED_evidence"] = "[]"
                print("Proposed approach error:", error)

            progress[claim_id] = row
            save_progress(progress)

        # Persist after each claim as an additional safety checkpoint.
        progress[claim_id] = row
        save_progress(progress)

    final_rows = [progress[item["claim_id"]] for item in dataset]
    metrics = export_results(final_rows)

    print("\n" + "=" * 68)
    print("                 EVALUATION SUMMARY")
    print("=" * 68)

    for approach, values in metrics.items():
        print(f"\n{approach}")
        for name, value in values.items():
            print(f"{name}: {value}")

    print("\nFiles saved:")
    print(PROGRESS_PATH)
    print(RESULTS_CSV)
    print(METRICS_PATH)
    print(CONFUSION_PATH)

    incomplete = [
        row["claim_id"]
        for row in final_rows
        if any(not is_successful(row, approach) for approach in APPROACHES)
    ]

    if incomplete:
        print("\nSome predictions are still pending/failed:")
        print(", ".join(incomplete))
        print("Run this same script again later; successful predictions will be skipped.")
    else:
        print("\nAll claims have predictions for all three approaches.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nEvaluation stopped by user.")
        print("Completed predictions have been saved.")
        print("Run the same script again to resume.")
