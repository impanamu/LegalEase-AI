
from app.services.llm_service import simplify_legal_text


context = """
Clause 17: If the tenant fails to vacate the premises
after termination of the rental agreement, the tenant
must pay damages calculated at twice the rent amount
until the premises are vacated.
"""

question = "What happens if the tenant does not vacate after termination?"

answer = simplify_legal_text(
    question=question,
    context=context
)

print("Question:", question)
print("\nGemini explanation:\n")
print(answer)
