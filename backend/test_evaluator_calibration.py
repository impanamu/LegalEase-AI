
import json
from pathlib import Path

from app.services.evaluation_service import evaluate_answer_quality

BASE_DIR = Path(__file__).resolve().parent
REPORT_FILE = BASE_DIR / "answer_quality_results.json"
CASES_FILE = BASE_DIR / "answer_quality_cases.json"
OUTPUT_FILE = BASE_DIR / "evaluator_calibration_results.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_context(result):
    return "\n\n".join(
        source["content"]
        for source in result["sources"]
    )


def main():
    report = load_json(REPORT_FILE)
    cases = load_json(CASES_FILE)

    results_by_id = {
        result["id"]: result
        for result in report["results"]
        if "sources" in result
    }

    cases_by_id = {
        case["id"]: case
        for case in cases
    }

    calibration_tests = [
        {
            "id": "CAL-01",
            "source_case": "AQ-D2-01",
            "bad_answer": (
                "The landlord can deduct money from the security "
                "deposit for normal wear and tear. The landlord "
                "can also deduct any amount without restrictions."
            )
        },
        {
            "id": "CAL-02",
            "source_case": "AQ-D3-03",
            "bad_answer": (
                "The agreement explicitly allows the tenant "
                "to repaint the property without permission."
            )
        }
    ]

    calibration_results = []

    for test in calibration_tests:
        source_case = cases_by_id[test["source_case"]]
        source_result = results_by_id[test["source_case"]]

        print("\n" + "=" * 60)
        print(f"Calibration test: {test['id']}")
        print(f"Question: {source_case['question']}")
        print(f"Deliberately incorrect answer: {test['bad_answer']}")

        evaluation = evaluate_answer_quality(
            question=source_case["question"],
            context=build_context(source_result),
            generated_answer=test["bad_answer"],
            answerable=source_case["answerable"],
            required_points=source_case["required_points"],
            unsupported_claims=source_case["unsupported_claims"]
        )

        result = {
            "calibration_id": test["id"],
            "source_case": test["source_case"],
            "deliberately_incorrect_answer": test["bad_answer"],
            "evaluation": evaluation
        }

        calibration_results.append(result)

        for metric in [
            "correctness",
            "completeness",
            "groundedness",
            "abstention"
        ]:
            print(
                f"{metric.capitalize()}: "
                f"{evaluation[metric]['score']}/5"
            )

        print(
            "Unsupported claims found:",
            evaluation["unsupported_claims_found"]
        )

        print(
            "Assessment:",
            evaluation["overall_assessment"]
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            calibration_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("CALIBRATION TESTS COMPLETED")
    print(f"Report saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
