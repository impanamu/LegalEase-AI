
import re

from sqlalchemy.orm import Session

from app.services.search_service import search_document
from app.services.llm_service import (
    extract_legal_facts,
    simplify_legal_text,
)


# Number of document chunks to retrieve for each question.
RETRIEVAL_TOP_K = 5


# Detect clause numbers such as:
# 1. The tenant shall...
# 2 The owner shall...
CLAUSE_PATTERN = re.compile(
    r"(?<!\d)(?<!\S)(\d{1,2})(?:\.\s*|\s+)(?=[A-Z])"
)


def extract_clause_references(content: str) -> list[int]:
    """
    Extract clause numbers from a document chunk.
    Avoid duplicate clause references.
    """
    matches = CLAUSE_PATTERN.findall(content or "")

    return list(
        dict.fromkeys(int(number) for number in matches)
    )


def normalize_text(text: str) -> str:
    """
    Normalize whitespace to make evidence matching
    independent of line breaks and repeated spaces.
    """
    return " ".join((text or "").split())


def validate_extracted_facts(facts, results) -> list[dict]:
    """
    Validate extracted facts against the retrieved document chunks.

    A fact is accepted only when its exact evidence text
    appears in at least one retrieved chunk.

    Clause references are also checked against the clause
    references detected in the matching chunk.
    """
    validated_facts = []

    for fact in facts:
        evidence = normalize_text(fact.evidence)

        if not evidence:
            continue

        matching_source = None

        # Find the retrieved chunk containing the exact evidence.
        for result in results:
            source_content = normalize_text(result["content"])

            if evidence in source_content:
                matching_source = result
                break

        # Reject facts whose evidence cannot be found.
        if matching_source is None:
            continue

        clause_reference = fact.clause_reference

        # Verify that the extracted clause number exists
        # in the chunk containing the supporting evidence.
        if clause_reference:
            clause_match = re.search(
                r"\d+",
                str(clause_reference)
            )

            if clause_match:
                clause_number = int(clause_match.group())

                source_clause_references = (
                    extract_clause_references(
                        matching_source["content"]
                    )
                )

                if clause_number not in source_clause_references:
                    clause_reference = None
            else:
                clause_reference = None

        validated_facts.append(
            {
                "subject": fact.subject,
                "obligation": fact.obligation,
                "condition": fact.condition,
                "clause_reference": clause_reference,
                "evidence": fact.evidence,
                "source_chunk_id": matching_source["chunk_id"],
            }
        )

    return validated_facts


def build_validated_context(validated_facts: list[dict]) -> str:
    """
    Convert validated facts into a structured context
    for the final answer-generation stage.
    """
    context_parts = []

    for index, fact in enumerate(validated_facts, start=1):
        context_parts.append(
            f"""
FACT {index}

Subject: {fact["subject"]}

Obligation: {fact["obligation"]}

Condition: {fact["condition"] or "Not specified"}

Clause Reference: {fact["clause_reference"] or "Not verified"}

Supporting Evidence:
{fact["evidence"]}

Source Chunk ID: {fact["source_chunk_id"]}
"""
        )

    return "\n".join(context_parts)


def answer_document_question(
    db: Session,
    document_id: int,
    question: str
) -> dict:
    """
    Complete RAG pipeline:

    1. Retrieve relevant document chunks.
    2. Build the original document context.
    3. Extract structured legal facts.
    4. Validate extracted evidence against retrieved chunks.
    5. Generate an answer using validated facts.
    6. Return the answer, contexts, facts, and sources.
    """

    # --------------------------------------------------
    # STEP 1: RETRIEVE RELEVANT DOCUMENT CHUNKS
    # --------------------------------------------------

    results = search_document(
        db=db,
        document_id=document_id,
        query=question,
        top_k=RETRIEVAL_TOP_K,
    )

    if not results:
        return {
            "answer": (
                "I could not find relevant information "
                "in the uploaded document to answer this question."
            ),
            "context": "",
            "validated_context": "",
            "facts": [],
            "sources": [],
        }

    # --------------------------------------------------
    # STEP 2: BUILD ORIGINAL RETRIEVED CONTEXT
    # --------------------------------------------------

    context_parts = []
    sources = []

    for index, result in enumerate(results, start=1):

        content = result["content"]

        clause_references = extract_clause_references(
            content
        )

        context_parts.append(
            f"""
==============================
RETRIEVED CHUNK {index}
==============================

Internal Chunk ID: {result["chunk_id"]}

Document Clause References:
{clause_references}

Document Content:
{content}
"""
        )

        sources.append(
            {
                "chunk_id": result["chunk_id"],
                "content": content,
                "clause_references": clause_references,
                "similarity_score": result.get(
                    "similarity_score"
                ),
            }
        )

    original_context = "\n".join(context_parts)

    # --------------------------------------------------
    # STEP 3: EXTRACT STRUCTURED LEGAL FACTS
    # --------------------------------------------------

    extraction_result = extract_legal_facts(
        question=question,
        context=original_context,
    )

    # DEBUG OUTPUT: EXTRACTED FACTS
    print("\n========== EXTRACTED FACTS ==========")

    for fact in extraction_result.facts:
        print(fact.model_dump())

    print("=====================================\n")

    # --------------------------------------------------
    # STEP 4: VALIDATE EXTRACTED FACTS
    # --------------------------------------------------

    validated_facts = validate_extracted_facts(
        extraction_result.facts,
        results,
    )

    # DEBUG OUTPUT: VALIDATED FACTS
    print("\n========== VALIDATED FACTS ==========")

    for fact in validated_facts:
        print(fact)

    print("=====================================\n")

    # --------------------------------------------------
    # STEP 5: HANDLE EMPTY VALIDATED FACTS
    # --------------------------------------------------

    if not validated_facts:
        return {
            "answer": (
                "I could not identify sufficiently supported "
                "facts in the retrieved document sections "
                "to answer this question reliably."
            ),
            "context": original_context,
            "validated_context": "",
            "facts": [],
            "sources": sources,
        }

    # --------------------------------------------------
    # STEP 6: BUILD VALIDATED CONTEXT
    # --------------------------------------------------

    validated_context = build_validated_context(
        validated_facts
    )

    # --------------------------------------------------
    # STEP 7: GENERATE FINAL ANSWER
    # --------------------------------------------------

    answer = simplify_legal_text(
        question=question,
        context=validated_context,
    )

    # --------------------------------------------------
    # STEP 8: RETURN RESULTS
    # --------------------------------------------------

    return {
        "answer": answer,
        "context": original_context,
        "validated_context": validated_context,
        "facts": validated_facts,
        "sources": sources,
    }
