
import json
import re
from pathlib import Path

import faiss
import numpy as np
from app.db.session import SessionLocal
from app.models.document import Document
from app.services.chunking_baseline import split_text_into_chunks as baseline_chunker
from app.services.chunking_service import split_text_into_chunks as clause_aware_chunker
from app.services.embedding_service import generate_embedding, generate_embeddings

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
EVALUATION_FILE = BASE_DIR / "evaluation_cases.json"

CHUNK_SIZE = 1000
OVERLAP = 200

# Evaluate retrieval at different K values
K_VALUES = [1, 3, 5, 10]
MAX_K = max(K_VALUES)


# --------------------------------------------------
# LOAD EVALUATION DATASET
# --------------------------------------------------

def load_evaluation_cases():

    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# CHECK WHETHER A CLAUSE EXISTS IN RETRIEVED TEXT
# --------------------------------------------------

def clause_found(text: str, clause_number: int) -> bool:

    pattern = (
        rf"(?<!\d)(?<!\S){re.escape(str(clause_number))}"
        rf"(?:\.\s*|\s+)(?=[A-Z])"
    )

    return re.search(pattern, text) is not None


# --------------------------------------------------
# BUILD FAISS INDEX
# --------------------------------------------------

def build_index(chunks: list[str]):

    if not chunks:
        raise ValueError("Cannot build an index without chunks")

    embeddings = generate_embeddings(chunks)

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return index


# --------------------------------------------------
# RETRIEVE TOP MAX_K CHUNKS
# --------------------------------------------------

def retrieve_chunks(index, chunks, question):

    query_embedding = generate_embedding(question)

    query_vector = np.asarray(
        [query_embedding],
        dtype=np.float32
    )

    # Retrieve up to 10 chunks.
    # Reuse these results for Recall@K and MRR@10.

    k = min(MAX_K, index.ntotal)

    scores, indices = index.search(
        query_vector,
        k
    )

    results = []

    for score, chunk_index in zip(
        scores[0],
        indices[0]
    ):

        if chunk_index == -1:
            continue

        results.append({
            "chunk_id": int(chunk_index),
            "content": chunks[int(chunk_index)],
            "score": float(score)
        })

    return results


# --------------------------------------------------
# CALCULATE RECALL AT DIFFERENT K VALUES
# --------------------------------------------------

def calculate_recall_at_k(
    results,
    expected_clauses,
    k
):

    # Consider only the top K retrieved chunks.

    top_k_results = results[:k]

    retrieved_text = " ".join(
        result["content"]
        for result in top_k_results
    )

    # Identify which expected clauses were retrieved.

    found_clauses = [
        clause
        for clause in expected_clauses
        if clause_found(retrieved_text, clause)
    ]

    total_expected = len(expected_clauses)

    total_found = len(found_clauses)

    recall = (
        total_found / total_expected * 100
        if total_expected
        else 0
    )

    return {
        "found_clauses": found_clauses,
        "found": total_found,
        "expected": total_expected,
        "recall": recall
    }


# --------------------------------------------------
# CALCULATE RECIPROCAL RANK (RR@10)
# --------------------------------------------------

def calculate_reciprocal_rank(results, expected_clauses):

    # Check retrieved chunks in ranking order.

    for rank, result in enumerate(results, start=1):

        # Check whether the current chunk contains
        # at least one expected clause.

        for clause in expected_clauses:

            if clause_found(result["content"], clause):

                # Return reciprocal rank of the
                # first relevant retrieved chunk.

                return 1 / rank

    # No relevant chunk found in the top 10.

    return 0.0


# --------------------------------------------------
# EVALUATE ONE CHUNKING STRATEGY
# --------------------------------------------------

def evaluate_strategy(
    name,
    cases,
    documents,
    chunker
):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    document_data = {}

    # ----------------------------------------------
    # STEP 1: CREATE CHUNKS AND FAISS INDEXES
    # ----------------------------------------------

    for document_id, document in documents.items():

        text = " ".join(
            document.extracted_text.split()
        )

        chunks = chunker(
            text,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP
        )

        index = build_index(chunks)

        document_data[document_id] = {
            "chunks": chunks,
            "index": index
        }

        print(
            f"Document {document_id}: "
            f"{len(chunks)} chunks, "
            f"{index.ntotal} vectors"
        )

    # ----------------------------------------------
    # STEP 2: INITIALIZE METRICS
    # ----------------------------------------------

    document_metrics = {}

    for document_id in documents:

        document_metrics[document_id] = {
            k: {
                "found": 0,
                "expected": 0,
                "recall": 0.0
            }
            for k in K_VALUES
        }

    # Initialize MRR metrics for each document.

    document_mrr = {
        document_id: {
            "rr_sum": 0.0,
            "questions": 0
        }
        for document_id in documents
    }

    # ----------------------------------------------
    # STEP 3: EVALUATE EACH QUESTION
    # ----------------------------------------------

    for document_id in documents:

        relevant_cases = [
            case
            for case in cases
            if case["document_id"] == document_id
            and case["answerable"]
        ]

        print(f"\n--- Document {document_id} ---")

        data = document_data[document_id]

        for case in relevant_cases:

            question = case["question"]

            expected_clauses = case["expected_clauses"]

            # Retrieve the top 10 chunks only once.

            results = retrieve_chunks(
                data["index"],
                data["chunks"],
                question
            )

            print(f"\nQuestion ID: {case['id']}")
            print(f"Question: {question}")
            print(f"Expected clauses: {expected_clauses}")

            # --------------------------------------
            # STEP 4: CALCULATE RECIPROCAL RANK
            # --------------------------------------

            rr = calculate_reciprocal_rank(
                results,
                expected_clauses
            )

            document_mrr[document_id]["rr_sum"] += rr
            document_mrr[document_id]["questions"] += 1

            print(f"Reciprocal Rank: {rr:.4f}")

            # --------------------------------------
            # STEP 5: CALCULATE RECALL@K
            # --------------------------------------

            for k in K_VALUES:

                metric = calculate_recall_at_k(
                    results,
                    expected_clauses,
                    k
                )

                document_metrics[document_id][k]["found"] += (
                    metric["found"]
                )

                document_metrics[document_id][k]["expected"] += (
                    metric["expected"]
                )

                print(
                    f"Recall@{k}: "
                    f"{metric['found']}/"
                    f"{metric['expected']} clauses "
                    f"({metric['recall']:.2f}%)"
                )

                print(
                    f"  Retrieved clauses: "
                    f"{metric['found_clauses']}"
                )

    # ----------------------------------------------
    # STEP 6: CALCULATE DOCUMENT-WISE RESULTS
    # ----------------------------------------------

    print("\n" + "-" * 70)
    print("DOCUMENT-WISE RESULTS")
    print("-" * 70)

    for document_id in documents:

        print(f"\nDocument {document_id}:")

        # Calculate Recall@K.

        for k in K_VALUES:

            metric = document_metrics[document_id][k]

            found = metric["found"]
            expected = metric["expected"]

            recall = (
                found / expected * 100
                if expected
                else 0
            )

            metric["recall"] = recall

            print(
                f"Recall@{k}: "
                f"{found}/{expected} = {recall:.2f}%"
            )

        # Calculate document-wise MRR@10.

        rr_sum = document_mrr[document_id]["rr_sum"]
        question_count = document_mrr[document_id]["questions"]

        mrr = (
            rr_sum / question_count
            if question_count
            else 0.0
        )

        document_mrr[document_id]["mrr"] = mrr

        print(f"MRR@10: {mrr:.4f}")

    # ----------------------------------------------
    # STEP 7: CALCULATE OVERALL RECALL
    # ----------------------------------------------

    overall_metrics = {}

    print("\n" + "-" * 70)
    print("OVERALL RESULTS")
    print("-" * 70)

    for k in K_VALUES:

        total_found = sum(
            document_metrics[doc_id][k]["found"]
            for doc_id in documents
        )

        total_expected = sum(
            document_metrics[doc_id][k]["expected"]
            for doc_id in documents
        )

        overall_recall = (
            total_found / total_expected * 100
            if total_expected
            else 0
        )

        overall_metrics[k] = {
            "found": total_found,
            "expected": total_expected,
            "recall": overall_recall
        }

        print(
            f"Recall@{k}: "
            f"{total_found}/{total_expected} "
            f"= {overall_recall:.2f}%"
        )

    # ----------------------------------------------
    # STEP 8: CALCULATE OVERALL MRR@10
    # ----------------------------------------------

    total_rr = sum(
        document_mrr[doc_id]["rr_sum"]
        for doc_id in documents
    )

    total_questions = sum(
        document_mrr[doc_id]["questions"]
        for doc_id in documents
    )

    overall_mrr = (
        total_rr / total_questions
        if total_questions
        else 0.0
    )

    print(f"\nOverall MRR@10: {overall_mrr:.4f}")

    return {
        "documents": document_metrics,
        "overall": overall_metrics,
        "document_mrr": document_mrr,
        "overall_mrr": overall_mrr
    }


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    cases = load_evaluation_cases()

    if not cases:
        raise ValueError("Evaluation dataset is empty")

    document_ids = sorted({
        case["document_id"]
        for case in cases
    })

    db = SessionLocal()

    try:

        documents = {}

        # ------------------------------------------
        # LOAD DOCUMENTS FROM DATABASE
        # ------------------------------------------

        for document_id in document_ids:

            document = (
                db.query(Document)
                .filter(Document.id == document_id)
                .first()
            )

            if document is None:
                raise ValueError(
                    f"Document {document_id} not found"
                )

            if not document.extracted_text:
                raise ValueError(
                    f"Document {document_id} has no extracted text"
                )

            documents[document_id] = document

        print("=" * 70)
        print("LEGAL EASE AI - RETRIEVAL EVALUATION")
        print("=" * 70)

        print(f"Evaluation questions: {len(cases)}")
        print(f"Documents: {document_ids}")
        print(f"Recall metrics: {K_VALUES}")
        print(f"Additional ranking metric: MRR@{MAX_K}")

        # ------------------------------------------
        # EVALUATE BASELINE CHUNKING
        # ------------------------------------------

        baseline = evaluate_strategy(
            "BASELINE: Fixed-size chunking",
            cases,
            documents,
            baseline_chunker
        )

        # ------------------------------------------
        # EVALUATE CLAUSE-AWARE CHUNKING
        # ------------------------------------------

        clause_aware = evaluate_strategy(
            "NEW: Clause-aware chunking",
            cases,
            documents,
            clause_aware_chunker
        )

        # ------------------------------------------
        # FINAL COMPARISON
        # ------------------------------------------

        print("\n" + "=" * 70)
        print("FINAL COMPARISON")
        print("=" * 70)

        print(
            f"{'Metric':<15}"
            f"{'Baseline':<18}"
            f"{'Clause-aware':<18}"
            f"{'Difference':<15}"
        )

        print("-" * 70)

        # Compare Recall@K.

        for k in K_VALUES:

            baseline_recall = (
                baseline["overall"][k]["recall"]
            )

            clause_recall = (
                clause_aware["overall"][k]["recall"]
            )

            difference = clause_recall - baseline_recall

            print(
                f"{'Recall@' + str(k):<15}"
                f"{baseline_recall:<18.2f}"
                f"{clause_recall:<18.2f}"
                f"{difference:+.2f} pp"
            )

        # Compare MRR@10.

        baseline_mrr = baseline["overall_mrr"]
        clause_mrr = clause_aware["overall_mrr"]

        difference = clause_mrr - baseline_mrr

        print(
            f"{'MRR@10':<15}"
            f"{baseline_mrr:<18.4f}"
            f"{clause_mrr:<18.4f}"
            f"{difference:+.4f}"
        )

        # ------------------------------------------
        # DOCUMENT-WISE COMPARISON
        # ------------------------------------------

        print("\n" + "=" * 70)
        print("DOCUMENT-WISE COMPARISON")
        print("=" * 70)

        for document_id in document_ids:

            print(f"\nDocument {document_id}:")

            # Compare Recall@K.

            for k in K_VALUES:

                old = baseline["documents"][document_id][k]["recall"]

                new = clause_aware["documents"][document_id][k]["recall"]

                print(
                    f"Recall@{k}: "
                    f"{old:.2f}% -> {new:.2f}% "
                    f"({new - old:+.2f} pp)"
                )

            # Compare MRR@10.

            old_mrr = baseline["document_mrr"][document_id]["mrr"]
            new_mrr = clause_aware["document_mrr"][document_id]["mrr"]

            print(
                f"MRR@10: {old_mrr:.4f} -> {new_mrr:.4f} "
                f"({new_mrr - old_mrr:+.4f})"
            )

    finally:

        db.close()


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(f"\nEvaluation failed: {exc}")
        raise
