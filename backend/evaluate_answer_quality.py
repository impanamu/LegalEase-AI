
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from app.db.session import SessionLocal
from app.services.evaluation_service import evaluate_answer_quality
from app.services.rag_service import answer_document_question

BASE_DIR = Path(__file__).resolve().parent
CASES_FILE = BASE_DIR / "answer_quality_cases.json"
REPORT_FILE = BASE_DIR / "answer_quality_results.json"

METRICS = [
    "correctness",
    "completeness",
    "groundedness",
    "abstention"
]

# Increment these when the corresponding logic changes.
EVALUATION_VERSION = "2"
RAG_VERSION = "1"

MAX_ATTEMPTS = 3
INITIAL_RETRY_DELAY = 2
MIN_SECONDS_BETWEEN_API_CALLS = 5

_last_api_call_time = None


# --------------------------------------------------
# RETRY AND RATE-LIMIT HANDLING
# --------------------------------------------------

def is_transient_error(error):
    status_code = getattr(error, "code", None)

    if status_code is None:
        status_code = getattr(error, "status_code", None)

    if status_code in [408, 429, 500, 502, 503, 504]:
        return True

    message = str(error).lower()

    indicators = [
        "408", "429", "500", "502", "503", "504",
        "unavailable",
        "resource_exhausted",
        "deadline exceeded",
        "timed out",
        "timeout",
        "connection reset",
        "connection error"
    ]

    return any(item in message for item in indicators)


def get_retry_after_seconds(error):
    message = str(error)

    patterns = [
        r"retry in\s+(\d+(?:\.\d+)?)\s*s",
        r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]"
    ]

    for pattern in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE)

        if match:
            return float(match.group(1))

    return None


def wait_for_api_slot():
    global _last_api_call_time

    if _last_api_call_time is None:
        return

    elapsed = time.monotonic() - _last_api_call_time
    remaining = MIN_SECONDS_BETWEEN_API_CALLS - elapsed

    if remaining > 0:
        print(
            f"Rate-limit pacing: waiting {remaining:.1f} seconds..."
        )
        time.sleep(remaining)


def call_with_retry(function, *args, **kwargs):
    """Pace Gemini calls and retry transient failures."""

    global _last_api_call_time

    for attempt in range(1, MAX_ATTEMPTS + 1):

        wait_for_api_slot()
        _last_api_call_time = time.monotonic()

        try:
            return function(*args, **kwargs)

        except Exception as error:

            if not is_transient_error(error):
                raise

            if attempt == MAX_ATTEMPTS:
                print(
                    f"All {MAX_ATTEMPTS} attempts failed. "
                    f"Last error: {error}"
                )
                raise

            backoff = INITIAL_RETRY_DELAY * (2 ** (attempt - 1))
            server_delay = get_retry_after_seconds(error)
            delay = max(backoff, server_delay or 0)

            print(
                f"Temporary error on attempt "
                f"{attempt}/{MAX_ATTEMPTS}: {error}"
            )
            print(f"Retrying in {delay:.1f} seconds...")

            time.sleep(delay)


# --------------------------------------------------
# LOAD EVALUATION CASES AND EXISTING RESULTS
# --------------------------------------------------

def load_evaluation_cases():
    with open(CASES_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_existing_results():
    """Load the previous report to preserve completed evaluations."""

    if not REPORT_FILE.exists():
        return {}

    try:
        with open(REPORT_FILE, "r", encoding="utf-8") as file:
            report = json.load(file)

        return {
            item["id"]: item
            for item in report.get("results", [])
            if item.get("id")
        }

    except (json.JSONDecodeError, OSError) as error:
        print(f"Could not read the previous report: {error}")
        print("A new report will be created.")

        return {}


# --------------------------------------------------
# CASE FINGERPRINT
# --------------------------------------------------

def get_case_fingerprint(case):
    """
    Generate a fingerprint from all inputs that affect
    the evaluation or retrieval coverage.
    """

    evaluation_data = {
        "evaluation_version": EVALUATION_VERSION,
        "rag_version": RAG_VERSION,
        "document_id": case["document_id"],
        "question": case["question"],
        "answerable": case["answerable"],
        "expected_clauses": case["expected_clauses"],
        "required_points": case["required_points"],
        "unsupported_claims": case["unsupported_claims"],
        "evaluation_notes": case.get("evaluation_notes", [])
    }

    serialized = json.dumps(
        evaluation_data,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# EVALUATE ONE CASE
# --------------------------------------------------

def evaluate_case(db, case):

    print(f"\nEvaluating: {case['id']}")
    print(f"Question: {case['question']}")

    # Step 1: Generate the answer using the RAG pipeline.
    rag_result = call_with_retry(
        answer_document_question,
        db=db,
        document_id=case["document_id"],
        question=case["question"]
    )

    # Step 2: Collect retrieved clause references.
    retrieved_clauses = sorted({
        clause
        for source in rag_result["sources"]
        for clause in source.get("clause_references", [])
    })

    expected_clauses = case["expected_clauses"]

    matched_clauses = [
        clause
        for clause in expected_clauses
        if clause in retrieved_clauses
    ]

    # Step 3: Calculate expected-clause coverage.
    clause_coverage = (
        len(matched_clauses) / len(expected_clauses)
        if expected_clauses
        else None
    )

    # Step 4: Evaluate the generated answer.
    evaluation = call_with_retry(
        evaluate_answer_quality,
        question=case["question"],
        context=rag_result["context"],
        generated_answer=rag_result["answer"],
        answerable=case["answerable"],
        required_points=case["required_points"],
        unsupported_claims=case["unsupported_claims"],
        evaluation_notes=case.get("evaluation_notes", [])
    )

    # Step 5: Store the complete result.
    result = {
        "id": case["id"],
        "document_id": case["document_id"],
        "category": case.get("category", "uncategorized"),
        "question": case["question"],
        "answerable": case["answerable"],
        "expected_clauses": expected_clauses,
        "retrieved_clauses": retrieved_clauses,
        "matched_clauses": matched_clauses,
        "clause_coverage": clause_coverage,
        "generated_answer": rag_result["answer"],
        "evaluation": evaluation,
        "evaluation_fingerprint": get_case_fingerprint(case),
        "sources": rag_result["sources"]
    }

    # Step 6: Display evaluation results.
    print(f"Expected clauses: {expected_clauses}")
    print(f"Retrieved clauses: {retrieved_clauses}")

    if clause_coverage is not None:
        print(
            f"Clause coverage: {clause_coverage * 100:.2f}%"
        )

    for metric in METRICS:
        print(
            f"{metric.capitalize()}: "
            f"{evaluation[metric]['score']}/5"
        )

    print(
        "Unsupported claims detected:",
        len(evaluation["unsupported_claims_found"])
    )

    print(
        f"Assessment: {evaluation['overall_assessment']}"
    )

    return result


# --------------------------------------------------
# REPORT CALCULATIONS
# --------------------------------------------------

def calculate_average(results, metric):

    scores = [
        item["evaluation"][metric]["score"]
        for item in results
        if "evaluation" in item
    ]

    return (
        round(sum(scores) / len(scores), 2)
        if scores
        else None
    )


def calculate_clause_coverage(results):

    values = [
        item["clause_coverage"]
        for item in results
        if item.get("clause_coverage") is not None
    ]

    return (
        round(sum(values) / len(values) * 100, 2)
        if values
        else None
    )


def calculate_unsupported_claims(results):

    return sum(
        len(item["evaluation"]["unsupported_claims_found"])
        for item in results
        if "evaluation" in item
    )


def build_group_summary(results, group_key):

    groups = defaultdict(list)

    for item in results:
        groups[item[group_key]].append(item)

    return {
        str(group_name): {
            "total_cases": len(group_results),

            "average_quality_scores": {
                metric: calculate_average(group_results, metric)
                for metric in METRICS
            },

            "expected_clause_coverage": calculate_clause_coverage(
                group_results
            ),

            "unsupported_claims_detected": calculate_unsupported_claims(
                group_results
            )
        }

        for group_name, group_results in groups.items()
    }


# --------------------------------------------------
# BUILD FINAL REPORT
# --------------------------------------------------

def build_report(cases, results):

    successful = [
        item for item in results
        if "evaluation" in item
    ]

    failed = [
        item for item in results
        if "error" in item
    ]

    answerable = [
        item for item in successful
        if item["answerable"]
    ]

    unanswerable = [
        item for item in successful
        if not item["answerable"]
    ]

    return {
        "total_cases": len(cases),
        "successful_cases": len(successful),
        "failed_cases": len(failed),

        "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),

        "evaluation_version": EVALUATION_VERSION,
        "rag_version": RAG_VERSION,

        "average_expected_clause_coverage": calculate_clause_coverage(
            successful
        ),

        "average_quality_scores": {
            metric: calculate_average(successful, metric)
            for metric in METRICS
        },

        "answerable_question_abstention_score": calculate_average(
            answerable,
            "abstention"
        ),

        "unanswerable_question_abstention_score": calculate_average(
            unanswerable,
            "abstention"
        ),

        "unsupported_claims_detected": calculate_unsupported_claims(
            successful
        ),

        "document_wise_summary": build_group_summary(
            successful,
            "document_id"
        ),

        "category_wise_summary": build_group_summary(
            successful,
            "category"
        ),

        "results": results
    }


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

def save_report(cases, results):
    """Save progress after each test so completed work is not lost."""

    report = build_report(cases, results)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    return report


# --------------------------------------------------
# RESULT METADATA AND RERUN DETECTION
# --------------------------------------------------

def sync_result_metadata(result, case):

    result["document_id"] = case["document_id"]
    result["category"] = case.get("category", "uncategorized")
    result["question"] = case["question"]
    result["answerable"] = case["answerable"]
    result["expected_clauses"] = case["expected_clauses"]

    return result


def should_rerun(previous, case):

    # No previous result.
    if previous is None:
        return True

    # Previous evaluation failed.
    if "error" in previous or "evaluation" not in previous:
        return True

    current_fingerprint = get_case_fingerprint(case)

    previous_fingerprint = previous.get(
        "evaluation_fingerprint"
    )

    # Old results without fingerprints must be rerun.
    if previous_fingerprint is None:
        return True

    # Rerun if any relevant input or version changed.
    return previous_fingerprint != current_fingerprint


# --------------------------------------------------
# PRINT FINAL SUMMARY
# --------------------------------------------------

def print_final_summary(report):

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Total cases: {report['total_cases']}")
    print(f"Successful cases: {report['successful_cases']}")
    print(f"Failed cases: {report['failed_cases']}")

    print(f"Answerable cases: {report['answerable_cases']}")
    print(f"Unanswerable cases: {report['unanswerable_cases']}")

    print(
        "Expected-clause coverage: "
        f"{report['average_expected_clause_coverage']}%"
    )

    print("\nAverage quality scores:")

    for metric, score in report["average_quality_scores"].items():
        print(f"{metric.capitalize()}: {score}/5")

    print(
        "\nAnswerable question abstention score: "
        f"{report['answerable_question_abstention_score']}/5"
    )

    print(
        "Unanswerable question abstention score: "
        f"{report['unanswerable_question_abstention_score']}/5"
    )

    print(
        "Unsupported claims detected: "
        f"{report['unsupported_claims_detected']}"
    )

    print("\nDocument-wise results:")

    for document_id, summary in report["document_wise_summary"].items():

        print(f"\nDocument {document_id}")
        print(f"Cases: {summary['total_cases']}")

        print(
            f"Clause coverage: "
            f"{summary['expected_clause_coverage']}%"
        )

        for metric, score in summary["average_quality_scores"].items():
            print(f"{metric.capitalize()}: {score}/5")

    print("\nCategory-wise results:")

    for category, summary in report["category_wise_summary"].items():

        print(f"\n{category}")
        print(f"Cases: {summary['total_cases']}")

        for metric, score in summary["average_quality_scores"].items():
            print(f"{metric.capitalize()}: {score}/5")

    print(f"\nDetailed report saved to: {REPORT_FILE}")


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    cases = load_evaluation_cases()
    existing = load_existing_results()

    results_by_id = {}

    # Load previous results and synchronize metadata.
    for case in cases:

        previous = existing.get(case["id"])

        if previous is not None:

            previous = sync_result_metadata(
                previous,
                case
            )

            results_by_id[case["id"]] = previous

    # Identify cases that need fresh evaluation.
    pending = [
        case
        for case in cases
        if should_rerun(
            results_by_id.get(case["id"]),
            case
        )
    ]

    print("=" * 65)
    print("LEGAL EASE AI - ANSWER QUALITY EVALUATION")
    print("=" * 65)

    print(f"Total evaluation cases: {len(cases)}")
    print(f"Cases to run: {len(pending)}")
    print(f"Cases preserved: {len(cases) - len(pending)}")

    print(f"Evaluation version: {EVALUATION_VERSION}")
    print(f"RAG version: {RAG_VERSION}")

    print(f"Maximum attempts per operation: {MAX_ATTEMPTS}")

    print(
        "Minimum spacing between Gemini calls: "
        f"{MIN_SECONDS_BETWEEN_API_CALLS} seconds"
    )

    # Nothing needs to be rerun.
    if not pending:

        ordered = [
            results_by_id[case["id"]]
            for case in cases
        ]

        report = save_report(cases, ordered)

        print("\nNo cases need to be rerun.")
        print_final_summary(report)

        return

    db = SessionLocal()

    try:

        for case in pending:

            try:

                results_by_id[case["id"]] = evaluate_case(
                    db,
                    case
                )

            except (KeyError, RuntimeError, ValueError) as error:

                print(f"Failed: {case['id']}: {error}")

                results_by_id[case["id"]] = {
                    "id": case["id"],
                    "document_id": case["document_id"],
                    "category": case.get(
                        "category",
                        "uncategorized"
                    ),
                    "question": case["question"],
                    "answerable": case["answerable"],
                    "expected_clauses": case["expected_clauses"],
                    "error": str(error)
                }

            # Preserve the order of the original test cases.
            ordered = [
                results_by_id[item["id"]]
                for item in cases
                if item["id"] in results_by_id
            ]

            # Save after every case.
            save_report(cases, ordered)

    finally:
        db.close()

    final_results = [
        results_by_id[case["id"]]
        for case in cases
        if case["id"] in results_by_id
    ]

    report = save_report(cases, final_results)

    print_final_summary(report)


if __name__ == "__main__":
    main()
