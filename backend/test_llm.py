
from app.services.llm_service import simplify_legal_text


context = """
Clause 17: If the tenant does not vacate the premises
after termination of the rental agreement, damages are
calculated at twice the rent for the period of occupation
commencing from expiry. Payment of these damages does
not prevent the owner from initiating legal proceedings
to recover possession.
"""

question = "What happens if the tenant does not vacate after termination?"

answer = simplify_legal_text(
    question=question,
    context=context
)

print("Question:", question)
print("\nGemini explanation:\n")
print(answer)
