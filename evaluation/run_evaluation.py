
import csv
import json
import urllib.request
import urllib.error
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "evaluation_dataset.csv"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_FILE = RESULTS_DIR / "evaluation_results.csv"

API_URL = "http://127.0.0.1:5000/verify"


def verify_claim(claim):
    """Send one claim to the existing Flask verification API."""

    payload = json.dumps({
        "claim": claim
    }).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))

        return data.get("overall_verdict", "MISSING_VERDICT"), ""

    except urllib.error.HTTPError as error:
        return "API_ERROR", f"HTTP {error.code}: {error.read().decode('utf-8', errors='replace')}"

    except Exception as error:
        return "API_ERROR", str(error)


def main():
    if not DATASET_FILE.exists():
        print("ERROR: evaluation_dataset.csv was not found.")
        return

    RESULTS_DIR.mkdir(exist_ok=True)

    with open(DATASET_FILE, "r", encoding="utf-8-sig", newline="") as file:
        tests = list(csv.DictReader(file))

    if not tests:
        print("ERROR: The evaluation dataset is empty.")
        return

    results = []

    print("\nLEGAL VERIFICATION EVALUATION")
    print("=" * 45)

    for index, test in enumerate(tests, start=1):
        claim = test["claim"].strip()
        expected = test["expected_verdict"].strip().upper()

        print(f"\nRunning {index}/{len(tests)}: {test['id']}")

        actual, error = verify_claim(claim)

        passed = actual == expected

        result = {
            "id": test["id"],
            "claim": claim,
            "legal_act": test["legal_act"],
            "expected_verdict": expected,
            "actual_verdict": actual,
            "result": "PASS" if passed else "FAIL",
            "error": error
        }

        results.append(result)

        print(f"Expected: {expected}")
        print(f"Actual:   {actual}")
        print(f"Result:   {'PASS' if passed else 'FAIL'}")

    # Save detailed results
    fieldnames = [
        "id",
        "claim",
        "legal_act",
        "expected_verdict",
        "actual_verdict",
        "result",
        "error"
    ]

    with open(RESULTS_FILE, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    passed_count = sum(r["result"] == "PASS" for r in results)
    failed_count = len(results) - passed_count

    print("\n" + "=" * 45)
    print("EVALUATION SUMMARY")
    print("=" * 45)
    print(f"Total claims: {len(results)}")
    print(f"Passed:       {passed_count}")
    print(f"Failed:       {failed_count}")
    print(f"Accuracy:     {passed_count / len(results) * 100:.2f}%")
    print(f"\nDetailed results saved to:\n{RESULTS_FILE}")


if __name__ == "__main__":
    main()
