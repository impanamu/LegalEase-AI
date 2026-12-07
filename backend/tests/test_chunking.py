
from app.services.chunking_service import split_text_into_chunks


def test_clause_boundaries_are_preserved():
    text = """
    6. That the security deposit shall be refunded.
    7. That all fittings shall be handed over in good condition.
    8. That the tenant shall not sublet the premises.
    9. That day-to-day minor repairs are the tenant's responsibility.
    """

    chunks = split_text_into_chunks(
        text,
        chunk_size=150,
        overlap=30
    )

    combined_text = " ".join(chunks)

    for clause in ["6.", "7.", "8.", "9."]:
        assert clause in combined_text

    print("\nGenerated chunks:")

    for index, chunk in enumerate(chunks):
        print(f"\nChunk {index + 1}:")
        print(chunk)


def test_long_clause_is_split():
    long_clause = (
        "9. " + ("The tenant must maintain the premises. " * 100)
    )

    chunks = split_text_into_chunks(
        long_clause,
        chunk_size=1000,
        overlap=200
    )

    assert len(chunks) > 1

    print("\nLong clause split into:", len(chunks), "chunks")


if __name__ == "__main__":
    test_clause_boundaries_are_preserved()
    test_long_clause_is_split()

    print("\nAll chunking tests passed.")
