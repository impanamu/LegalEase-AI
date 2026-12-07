from app.services.embedding_service import generate_embedding, generate_embeddings

texts = [
    "The tenant must pay rent every month.",
    "The landlord can terminate the rental agreement.",
    "The tenant must pay a security deposit."
]

embeddings = generate_embeddings(texts)

print("Embedding shape:", embeddings.shape)
print("First embedding dimensions:", embeddings[0][:5])

# Test a single text
single_embedding = generate_embedding(texts[0])

print("Single embedding shape:", single_embedding.shape)