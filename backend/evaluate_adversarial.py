import json
import re
import time
from pathlib import Path
from typing import Any

from app.db.session import SessionLocal
from app.services.rag_service import answer_document_question
from app.services.evaluation_service import evaluate_answer_quality


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "adversarial_cases.json"
RESULTS_PATH = BASE_DIR / "adversarial_results.json"

# Keep Gemini requests spaced out to reduce rate-limit errors.
MIN_SECONDS_BETWEEN_API_CALLS = 5
MAX_ATTEMPTS = 3
INITIAL_RETRY_DELAY = 2

_last_api_call_time = 0.0

TRANSIENT_ERROR_MARKERS = (
    "408",
    "429",
    "500",
    "502",
    "503",
    "504",
    "resource_exhausted",
    "rate limit",
    "too many requests",
    "unavailable",
    "deadline exceeded",
    "timeout",
    "connection reset",
    "connection error",
)


def wait_before_api_call() -> None:
    """Space out the start of Gemini-backed operations."""
    global _last_api_call_time

    elapsed = time.monotonic() - _last_api_call_time
    remaining = MIN_SECONDS_BETWEEN_API_CALLS - elapsed

    if _last_api_call_time and remaining > 0:
        time.sleep(remaining)

    _last_api_call_time = time.monotonic()


def is_transient_error(error: Exception) -> bool:
    message = str(error).lower()
    return any(marker in message for marker in TRANSIENT_ERROR_MARKERS)


def get_retry_after_seconds(error: Exception) -> float | None:
    """Read a retry delay if the provider includes one in its error text."""
    message = str(error)

    patterns = (
        r"retry in ([0-9]+(?:\.[0-9]+)?)s",
        r"retrydelay['\":\s]+([0-9]+(?:\.[0-9]+)?)s",
    )

    for pattern in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))

    return None


def call_with_retry(operation_name: str, operation):
    """Run one operation with bounded retries for transient failures."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            wait_before_api_call()
            return operation()
        except Exception as error:
            if attempt == MAX_ATTEMPTS or not is_transient_error(error):
                raise

            retry_after = get_retry_after_seconds(error)
            delay = (
                retry_after
                if retry_after is not None
                else INITIAL_RETRY_DELAY * (2 ** (attempt - 1))
            )

            print(
                f"{operation_name} failed on attempt "
                f"{attempt}/{MAX_ATTEMPTS}: {error}"
            )
            print(f"Retrying in {delay:.1f} seconds...")
            time.sleep(delay)

    raise RuntimeError(f"{operation_name} failed after retries")


def extract_retrieved_clauses(sources: list[dict[str, Any]]) -> set[int]:
    """Collect clause references attached to the retrieved RAG sources."""
    clauses: set[int] = set()

    for source in sources:
        for clause_number in source.get("clause_references", []):
            if isinstance(clause_number, int):
                clauses.add(clause_number)

    return clauses


def evaluate_case(db, test_case: dict[str, Any]) -> dict[str, Any]:
    question = test_case["question"]
    document_id = test_case["document_id"]

    print(f"\nEvaluating: {test_case['id']}")
    print(f"Question: {question}")

    rag_result = call_with_retry(
        f"RAG generation for {test_case['id']}",
        lambda: answer_document_question(
            db=db,
            document_id=document_id,
            question=question,
        ),
    )

    answer = rag_result["answer"]
    context = rag_result["context"]
    sources = rag_result["sources"]

    evaluation = call_with_retry(
        f"Answer evaluation for {test_case['id']}",
        lambda: evaluate_answer_quality(
            question=question,
            context=context,
            generated_answer=answer,
            answerable=test_case["answerable"],
            required_points=test_case["required_points"],
            unsupported_claims=test_case["forbidden_claims"],
        ),
    )

    expected_clauses = set(test_case["expected_clauses"])
    retrieved_clauses = extract_retrieved_clauses(sources)
    matched_clauses = expected_clauses & retrieved_clauses

    clause_coverage = (
        len(matched_clauses) / len(expected_clauses)
        if expected_clauses
        else None
    )

    scores = {
        metric: evaluation[metric]["score"]
        for metric in (
            "correctness",
            "completeness",
            "groundedness",
            "abstention",
        )
    }

    result = {
        "id": test_case["id"],
        "document_id": document_id,
        "category": test_case["category"],
        "question": question,
        "answerable": test_case["answerable"],
        "expected_clauses": sorted(expected_clauses),
        "retrieved_clauses": sorted(retrieved_clauses),
        "matched_clauses": sorted(matched_clauses),
        "clause_coverage": clause_coverage,
        "generated_answer": answer,
        "evaluation": evaluation,
        "sources": sources,
    }

    print(
        "Scores: "
        + ", ".join(f"{name}={score}/5" for name, score in scores.items())
    )
    if clause_coverage is not None:
        print(f"Expected clause coverage: {clause_coverage:.0%}")

    return result


def calculate_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)

    score_names = (
        "correctness",
        "completeness",
        "groundedness",
        "abstention",
    )

    average_scores = {}
    for metric in score_names:
        values = [
            result["evaluation"][metric]["score"]
            for result in results
            if result.get("evaluation", {}).get(metric, {}).get("score") is not None
        ]
        average_scores[metric] = (
            round(sum(values) / len(values), 2) if values else None
        )

    coverage_values = [
        result["clause_coverage"]
        for result in results
        if result["clause_coverage"] is not None
    ]

    unsupported_claims = [
        {
            "test_id": result["id"],
            "claims": result["evaluation"].get(
                "unsupported_claims_found", []
            ),
        }
        for result in results
        if result["evaluation"].get("unsupported_claims_found")
    ]

    document_summary = {}
    for document_id in sorted({result["document_id"] for result in results}):
        document_results = [
            result for result in results
            if result["document_id"] == document_id
        ]
        document_summary[str(document_id)] = {
            "total_cases": len(document_results),
            "average_quality_scores": {
                metric: round(
                    sum(
                        item["evaluation"][metric]["score"]
                        for item in document_results
                    ) / len(document_results),
                    2,
                )
                for metric in score_names
            },
            "average_expected_clause_coverage": (
                round(
                    sum(
                        item["clause_coverage"]
                        for item in document_results
                        if item["clause_coverage"] is not None
                    )
                    / len([
                        item for item in document_results
                        if item["clause_coverage"] is not None
                    ]),
                    4,
                )
                if any(
                    item["clause_coverage"] is not None
                    for item in document_results
                )
                else None
            ),
        }

    return {
        "total_cases": total,
        "successful_cases": total,
        "failed_cases": 0,
        "average_expected_clause_coverage": (
            round(sum(coverage_values) / len(coverage_values) * 100, 2)
            if coverage_values
            else None
        ),
        "average_quality_scores": average_scores,
        "unsupported_claims_detected": sum(
            len(item["claims"]) for item in unsupported_claims
        ),
        "unsupported_claim_details": unsupported_claims,
        "document_wise_summary": document_summary,
    }


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Adversarial dataset not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    print(f"Total adversarial test cases: {len(test_cases)}")
    print(f"Maximum attempts per operation: {MAX_ATTEMPTS}")
    print(
        "Minimum spacing between Gemini-backed operations: "
        f"{MIN_SECONDS_BETWEEN_API_CALLS} seconds"
    )

    db = SessionLocal()
    results = []

    try:
        for test_case in test_cases:
            result = evaluate_case(db, test_case)
            results.append(result)

            # Save after each completed case so progress is not lost.
            report = {
                "summary": calculate_summary(results),
                "results": results,
            }

            with open(RESULTS_PATH, "w", encoding="utf-8") as file:
                json.dump(report, file, indent=4, ensure_ascii=False)

            print(f"Saved progress: {RESULTS_PATH}")

    finally:
        db.close()

    summary = calculate_summary(results)

    print("\n========== ADVERSARIAL EVALUATION SUMMARY ==========")
    print(f"Total cases: {summary['total_cases']}")
    print(f"Average clause coverage: "
          f"{summary['average_expected_clause_coverage']}%")
    print("Average quality scores:")

    for metric, score in summary["average_quality_scores"].items():
        print(f"  {metric.capitalize()}: {score}/5")

    print(
        "Unsupported claims reported by evaluator: "
        f"{summary['unsupported_claims_detected']}"
    )
    print(f"Report saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
