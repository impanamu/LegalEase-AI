
import json
import re
import time
from pathlib import Path

from app.db.session import SessionLocal
from app.services.search_service import search_document


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"

DATASETS = [
    "rental_agreement.json",
    "rental_agreement_completed.json"
]


def extract_clause_numbers(text: str) -> set[int]:
    """
    Extract numbered clauses from retrieved text.

    Example:
    '17. That in case...' -> {17}
    """
    pattern = r"(?<!\d)(\d{1,2})\.\s+(?=[A-Z])"
    matches = re.findall(pattern, text)

    return {int(number) for number in matches}


def evaluate_dataset(dataset_file: str) -> dict:
    dataset_path = DATASET_DIR / dataset_file

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    document_id = dataset["document_id"]
    test_cases = dataset["test_cases"]

    db = SessionLocal()

    results = []
    total_relevant = 0
    total_retrieved_relevant = 0
    latencies = []

    try:
        for test_case in test_cases:
            question = test_case["question"]

            expected_clauses = set(
                test_case["expected_clause_numbers"]
            )

            # Skip questions without expected clause numbers.
            if not expected_clauses:
                continue

            # Measure retrieval latency.
            start_time = time.perf_counter()

            retrieved_chunks = search_document(
                db=db,
                document_id=document_id,
                query=question,
                top_k=3
            )

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            latencies.append(latency_ms)

            # Collect clause numbers and details for each chunk.
            retrieved_clauses = set()
            chunk_details = []

            for chunk in retrieved_chunks:
                chunk_clauses = extract_clause_numbers(
                    chunk["content"]
                )

                retrieved_clauses.update(chunk_clauses)

                chunk_details.append({
                    "chunk_id": chunk["chunk_id"],
                    "similarity_score": round(
                        chunk["score"], 4
                    ),
                    "clauses_found": sorted(chunk_clauses)
                })

            # Compare expected and retrieved clauses.
            matched_clauses = (
                expected_clauses & retrieved_clauses
            )

            recall = (
                len(matched_clauses) / len(expected_clauses)
            )

            total_relevant += len(expected_clauses)
            total_retrieved_relevant += len(matched_clauses)

            results.append({
                "test_id": test_case["id"],
                "question": question,
                "expected_clauses": sorted(expected_clauses),
                "retrieved_clauses": sorted(retrieved_clauses),
                "matched_clauses": sorted(matched_clauses),
                "retrieved_chunks": chunk_details,
                "recall_at_3": round(recall, 4),
                "latency_ms": round(latency_ms, 2)
            })

    finally:
        db.close()

    # Calculate overall clause recall.
    overall_recall = (
        total_retrieved_relevant / total_relevant
        if total_relevant
        else 0
    )

    # Calculate average retrieval latency.
    average_latency = (
        sum(latencies) / len(latencies)
        if latencies
        else 0
    )

    return {
        "dataset": dataset_file,
        "document_id": document_id,
        "total_evaluated_questions": len(results),
        "total_expected_clauses": total_relevant,
        "total_retrieved_relevant_clauses": total_retrieved_relevant,
        "recall_at_3": round(overall_recall, 4),
        "average_retrieval_latency_ms": round(
            average_latency, 2
        ),
        "results": results
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for dataset_file in DATASETS:
        report = evaluate_dataset(dataset_file)

        output_file = (
            RESULTS_DIR
            / f"{Path(dataset_file).stem}_results.json"
        )

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        print("\n------------------------------")
        print(f"Dataset: {report['dataset']}")
        print(f"Document ID: {report['document_id']}")
        print(
            f"Evaluated questions: "
            f"{report['total_evaluated_questions']}"
        )
        print(
            f"Expected clauses: "
            f"{report['total_expected_clauses']}"
        )
        print(
            f"Matched clauses: "
            f"{report['total_retrieved_relevant_clauses']}"
        )
        print(f"Recall@3: {report['recall_at_3']:.2%}")
        print(
            "Average retrieval latency:",
            f"{report['average_retrieval_latency_ms']} ms"
        )
        print("Saved:", output_file)


if __name__ == "__main__":
    main()
