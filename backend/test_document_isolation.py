
from app.db.session import SessionLocal
from app.services.rag_service import extract_clause_references
from app.services.search_service import search_document

TEST_CASES = [
    {
        "id": "ISO-01",
        "document_id": 2,
        "question": "When is the monthly rent due?",
        "expected_clause": 2,
        "expected_term": "7th day",
        "wrong_term": "5th day",
    },
    {
        "id": "ISO-02",
        "document_id": 3,
        "question": "When is the monthly rent due?",
        "expected_clause": 1,
        "expected_term": "5th of every month",
        "wrong_term": "7th day",
    },
    {
        "id": "ISO-03",
        "document_id": 2,
        "question": "How much notice is required for early termination?",
        "expected_clause": 15,
        "expected_term": "One month",
        "wrong_term": "three months",
    },
    {
        "id": "ISO-04",
        "document_id": 3,
        "question": "How much notice is required for termination?",
        "expected_clause": 4,
        "expected_term": "three months",
        "wrong_term": "One month",
    },
]


def run_test(db, test_case):
    results = search_document(
        db=db,
        document_id=test_case["document_id"],
        query=test_case["question"],
        top_k=5,
    )

    retrieved_clauses = []
    retrieved_content = []

    for result in results:
        retrieved_clauses.extend(
            extract_clause_references(result["content"])
        )
        retrieved_content.append(result["content"])

    retrieved_clauses = list(dict.fromkeys(retrieved_clauses))
    combined_content = " ".join(retrieved_content).lower()

    expected_clause_found = (
        test_case["expected_clause"] in retrieved_clauses
    )

    expected_term_found = (
        test_case["expected_term"].lower() in combined_content
    )

    wrong_term_found = (
        test_case["wrong_term"].lower() in combined_content
    )

    passed = (
        expected_clause_found
        and expected_term_found
        and not wrong_term_found
    )

    print(f"\n{test_case['id']}: {'PASS' if passed else 'FAIL'}")
    print(f"Document ID: {test_case['document_id']}")
    print(f"Question: {test_case['question']}")
    print(f"Retrieved clauses: {retrieved_clauses}")
    print(f"Expected clause: {test_case['expected_clause']}")
    print(f"Expected term found: {expected_term_found}")
    print(f"Conflicting term found: {wrong_term_found}")

    return passed


def main():
    db = SessionLocal()

    try:
        passed_count = 0

        print("Starting multi-document isolation tests...")
        print(f"Total test cases: {len(TEST_CASES)}")

        for test_case in TEST_CASES:
            if run_test(db, test_case):
                passed_count += 1

        failed_count = len(TEST_CASES) - passed_count

        print("\n========== FINAL RESULTS ==========")
        print(f"Total tests: {len(TEST_CASES)}")
        print(f"Passed: {passed_count}")
        print(f"Failed: {failed_count}")
        print(
            f"Pass rate: "
            f"{(passed_count / len(TEST_CASES)) * 100:.2f}%"
        )

    finally:
        db.close()


if __name__ == "__main__":
    main()
