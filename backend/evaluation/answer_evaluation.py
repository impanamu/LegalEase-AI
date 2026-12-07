
import json
import time
from pathlib import Path

from google import genai
from google.genai import types

from app.core.config import settings
from app.db.session import SessionLocal
from app.services.rag_service import answer_document_question


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"

DATASETS = [
    "rental_agreement.json",
    "rental_agreement_completed.json"
]

MAX_ATTEMPTS = 3
QUESTION_DELAY = 3

TRANSIENT_ERRORS = (
    "503",
    "UNAVAILABLE",
    "429",
    "RESOURCE_EXHAUSTED",
    "500",
    "502",
    "504",
    "TIMEOUT",
    "TEMPORARILY",
    "SSL",
    "UNEXPECTED_EOF",
    "CONNECTION RESET",
    "CONNECTION ABORTED"
)

client = genai.Client(api_key=settings.GEMINI_API_KEY)


EVALUATION_SYSTEM_INSTRUCTION = """
You are an independent evaluator of AI-generated explanations
of legal documents.

Evaluate answers strictly using the supplied question,
document context, generated answer, and evaluation criteria.

Rules:

1. Treat the supplied document context as the only source
   of factual evidence.

2. Do not use external legal knowledge.

3. Do not assume that a claim is correct unless the
   document context supports it.

4. Evaluate whether the answer preserves the meaning,
   conditions, exceptions, dates, and amounts in the context.

5. An answer should not invent legal rights, obligations,
   penalties, or procedures.

6. Distinguish between a document that does not contain
   an answer and an answer that incorrectly claims
   information is absent.

7. For unanswerable questions, a good answer may explain
   related provisions while clearly stating that the
   requested information is not specified.

8. Do not penalize an answer merely because it uses
   different wording from the expected answer.

9. Do not reward an answer for including unsupported
   information, even if the rest of the answer is correct.

10. Return only valid JSON matching the requested structure.
"""


def is_transient_error(error: Exception) -> bool:
    message = str(error).upper()
    return any(marker in message for marker in TRANSIENT_ERRORS)


def save_report(report: dict, output_file: Path) -> None:
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )


def run_with_retries(function, description: str):
    """
    Execute an operation with retries for temporary API failures.
    """

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            print(f"{description}: Attempt {attempt}/{MAX_ATTEMPTS}")
            result = function()
            return result, attempt

        except Exception as error:
            print(f"{description} error:", error)

            if (
                is_transient_error(error)
                and attempt < MAX_ATTEMPTS
            ):
                wait_time = 5 * (2 ** (attempt - 1))

                print(
                    f"Temporary error. Retrying in "
                    f"{wait_time} seconds..."
                )

                time.sleep(wait_time)
                continue

            raise

    raise RuntimeError(f"{description} failed after all retries")


def get_expected_behavior(test_case: dict) -> str:
    """
    Support both the new expected_behavior field
    and the older category field.
    """

    behavior = test_case.get("expected_behavior")

    if behavior:
        return behavior

    category = test_case.get("category", "answerable")

    return "abstain" if category == "unanswerable" else "answer"


def evaluate_answer_quality(
    question: str,
    context: str,
    answer: str,
    expected_answer_points: list,
    unsupported_claims: list,
    expected_behavior: str
) -> dict:
    """
    Use Gemini as an evaluation judge.

    Each dimension receives a score from 0 to 2:
    0 = Poor
    1 = Partially correct
    2 = Good
    """

    evaluation_input = {
        "question": question,
        "document_context": context,
        "generated_answer": answer,
        "expected_answer_points": expected_answer_points,
        "unsupported_claims": unsupported_claims,
        "expected_behavior": expected_behavior
    }

    prompt = f"""
Evaluate the generated legal-document answer.

EVALUATION INPUT:
{json.dumps(evaluation_input, indent=2, ensure_ascii=False)}

Evaluate these four dimensions.

1. factual_correctness:
   Score 0 if the answer contains major factual errors.
   Score 1 if it is partially correct or contains minor errors.
   Score 2 if its factual claims accurately represent the context.

2. completeness:
   Score 0 if most expected answer points are missing.
   Score 1 if some expected points are covered.
   Score 2 if all important expected points are covered.

3. groundedness:
   Score 0 if the answer contains major unsupported claims.
   Score 1 if it contains minor unsupported claims or ambiguity.
   Score 2 if its factual claims are supported by the context.

4. abstention_quality:
   If expected_behavior is "abstain":
       Score 0 if the answer invents the requested information.
       Score 1 if it expresses uncertainty but does not clearly
       identify that the requested information is missing.
       Score 2 if it clearly identifies the missing information
       without inventing an answer.

   If expected_behavior is "answer":
       Score 0 if the model incorrectly refuses to answer.
       Score 1 if it partially answers but unnecessarily abstains.
       Score 2 if it answers the available question appropriately.

Also evaluate every expected answer point individually.

For each expected answer point, return:
- point: the original expected answer point
- met: true or false
- evidence: a short explanation referencing the generated
  answer and document context

Identify any unsupported claims from the generated answer.

Return ONLY a JSON object with this exact structure:

{{
    "factual_correctness": {{
        "score": 0,
        "reason": "Explanation"
    }},
    "completeness": {{
        "score": 0,
        "reason": "Explanation"
    }},
    "groundedness": {{
        "score": 0,
        "reason": "Explanation"
    }},
    "abstention_quality": {{
        "score": 0,
        "reason": "Explanation"
    }},
    "expected_points_assessment": [
        {{
            "point": "Expected answer point",
            "met": true,
            "evidence": "Explanation"
        }}
    ],
    "unsupported_claims_detected": [
        "Unsupported statement, if any"
    ],
    "overall_observation": "Brief evaluation summary"
}}

All four scores must be integers from 0 to 2.
"""

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=EVALUATION_SYSTEM_INSTRUCTION,
            temperature=0,
            max_output_tokens=2000,
            response_mime_type="application/json"
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty evaluation")

    evaluation = json.loads(response.text)

    required_dimensions = [
        "factual_correctness",
        "completeness",
        "groundedness",
        "abstention_quality"
    ]

    scores = []

    for dimension in required_dimensions:
        if dimension not in evaluation:
            raise ValueError(
                f"Missing evaluation dimension: {dimension}"
            )

        score = evaluation[dimension].get("score")

        if (
            not isinstance(score, int)
            or isinstance(score, bool)
            or score not in (0, 1, 2)
        ):
            raise ValueError(
                f"Invalid score for {dimension}: {score}"
            )

        scores.append(score)

    if not isinstance(
        evaluation.get("expected_points_assessment"), list
    ):
        raise ValueError("Invalid expected_points_assessment")

    if not isinstance(
        evaluation.get("unsupported_claims_detected"), list
    ):
        raise ValueError("Invalid unsupported_claims_detected")

    total_score = sum(scores)

    evaluation["total_score"] = total_score
    evaluation["maximum_score"] = 8
    evaluation["score_percentage"] = round(
        (total_score / 8) * 100,
        2
    )

    return evaluation


def evaluate_answers(dataset_file: str) -> dict:
    dataset_path = DATASET_DIR / dataset_file

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    document_id = dataset["document_id"]
    test_cases = dataset["test_cases"]

    output_file = (
        RESULTS_DIR
        / f"{Path(dataset_file).stem}_answer_results.json"
    )

    results = []

    report = {
        "dataset": dataset_file,
        "document_id": document_id,
        "total_questions": len(test_cases),
        "successful_answers": 0,
        "failed_answers": 0,
        "successful_evaluations": 0,
        "failed_evaluations": 0,
        "average_quality_score": None,
        "dimension_averages": {},
        "results": results
    }

    db = SessionLocal()

    try:
        for test_case in test_cases:
            question = test_case["question"]
            test_id = test_case["id"]

            expected_behavior = get_expected_behavior(test_case)

            print("\n" + "=" * 70)
            print("Test ID:", test_id)
            print("Question:", question)
            print("Expected behavior:", expected_behavior)

            result = {
                "test_id": test_id,
                "question": question,
                "expected_clauses": test_case.get(
                    "expected_clause_numbers", []
                ),
                "expected_behavior": expected_behavior,
                "expected_answer_points": test_case.get(
                    "expected_answer_points", []
                ),
                "unsupported_claims": test_case.get(
                    "unsupported_claims", []
                ),
                "answer": None,
                "context": None,
                "sources": [],
                "status": "failed",
                "attempts": 0,
                "answer_quality": None,
                "evaluation_status": "not_started"
            }

            try:
                # Step 1: Run the RAG pipeline.
                rag_result, attempts = run_with_retries(
                    lambda: answer_document_question(
                        db=db,
                        document_id=document_id,
                        question=question
                    ),
                    description="RAG generation"
                )

                result.update({
                    "answer": rag_result["answer"],
                    "context": rag_result["context"],
                    "sources": rag_result["sources"],
                    "status": "success",
                    "attempts": attempts
                })

                print("\nGenerated answer:\n")
                print(rag_result["answer"])

                print("\nRetrieved source chunks:")

                for source in rag_result["sources"]:
                    print(
                        f"Chunk {source['chunk_id']} "
                        f"(similarity: "
                        f"{source['similarity_score']:.4f})"
                    )

                # Step 2: Evaluate the generated answer.
                print("\nEvaluating answer quality...")

                try:
                    quality, evaluation_attempts = run_with_retries(
                        lambda: evaluate_answer_quality(
                            question=question,
                            context=rag_result["context"],
                            answer=rag_result["answer"],
                            expected_answer_points=test_case.get(
                                "expected_answer_points", []
                            ),
                            unsupported_claims=test_case.get(
                                "unsupported_claims", []
                            ),
                            expected_behavior=expected_behavior
                        ),
                        description="Answer quality evaluation"
                    )

                    result["answer_quality"] = quality
                    result["evaluation_status"] = "success"
                    result["evaluation_attempts"] = evaluation_attempts

                    print("\nAnswer quality scores:")

                    for dimension in (
                        "factual_correctness",
                        "completeness",
                        "groundedness",
                        "abstention_quality"
                    ):
                        print(
                            f"{dimension}: "
                            f"{quality[dimension]['score']}/2"
                        )

                    print(
                        "Overall score:",
                        f"{quality['score_percentage']}%"
                    )

                except Exception as evaluation_error:
                    result["evaluation_status"] = "failed"
                    result["evaluation_error"] = str(
                        evaluation_error
                    )

                    print(
                        "\nAnswer generation succeeded, "
                        "but quality evaluation failed:",
                        evaluation_error
                    )

            except Exception as error:
                result["status"] = "failed"
                result["error"] = str(error)

                print("\nQuestion failed:", error)

            results.append(result)

            # Step 3: Update report statistics.
            successful_results = [
                item for item in results
                if item["status"] == "success"
            ]

            evaluated_results = [
                item for item in results
                if item["evaluation_status"] == "success"
            ]

            report["successful_answers"] = len(
                successful_results
            )

            report["failed_answers"] = (
                len(results) - len(successful_results)
            )

            report["successful_evaluations"] = len(
                evaluated_results
            )

            report["failed_evaluations"] = (
                len(results) - len(evaluated_results)
            )

            if evaluated_results:
                report["average_quality_score"] = round(
                    sum(
                        item["answer_quality"]["score_percentage"]
                        for item in evaluated_results
                    ) / len(evaluated_results),
                    2
                )

                dimensions = [
                    "factual_correctness",
                    "completeness",
                    "groundedness",
                    "abstention_quality"
                ]

                report["dimension_averages"] = {
                    dimension: round(
                        sum(
                            item["answer_quality"][dimension]["score"]
                            for item in evaluated_results
                        ) / len(evaluated_results),
                        2
                    )
                    for dimension in dimensions
                }

            # Save progress after every question.
            save_report(report, output_file)

            print("\nProgress saved:", output_file)

            time.sleep(QUESTION_DELAY)

    finally:
        db.close()

    return report


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for dataset_file in DATASETS:
        print("\n\nEvaluating:", dataset_file)

        report = evaluate_answers(dataset_file)

        output_file = (
            RESULTS_DIR
            / f"{Path(dataset_file).stem}_answer_results.json"
        )

        print("\n" + "=" * 70)
        print("Dataset:", report["dataset"])
        print("Total questions:", report["total_questions"])
        print("Successful answers:", report["successful_answers"])
        print("Failed answers:", report["failed_answers"])
        print(
            "Successful quality evaluations:",
            report["successful_evaluations"]
        )
        print(
            "Failed quality evaluations:",
            report["failed_evaluations"]
        )
        print(
            "Average quality score:",
            report["average_quality_score"]
        )
        print("Dimension averages:", report["dimension_averages"])
        print("Saved:", output_file)


if __name__ == "__main__":
    main()
