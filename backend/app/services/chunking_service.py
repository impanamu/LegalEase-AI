
import re


# Detect numbered clauses in formats such as:
# 6. That the security deposit...
# 11 The tenant also agrees...
# 12.The landlord shall...
CLAUSE_PATTERN = re.compile(
    r"(?<!\d)(?<!\S)\d{1,2}(?:\.\s*|\s+)(?=[A-Z])"
)


def split_long_text(
    text: str,
    chunk_size: int,
    overlap: int
) -> list[str]:
    """
    Split an individual long clause into smaller chunks.
    Uses overlap to preserve context between these chunks.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    # Normalize whitespace.
    text = " ".join(text.split())

    if not text:
        return []

    # Identify the starting positions of numbered clauses.
    matches = list(CLAUSE_PATTERN.finditer(text))

    # If no numbered clauses exist, use character-based chunking.
    if not matches:
        return split_long_text(text, chunk_size, overlap)

    # Split the document into clause-level sections.
    sections = []

    if matches[0].start() > 0:
        sections.append(text[:matches[0].start()].strip())

    for index, match in enumerate(matches):
        start = match.start()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(text)

        section = text[start:end].strip()

        if section:
            sections.append(section)

    chunks = []
    current_chunk = ""

    for section in sections:

        # Split an individual clause if it exceeds the limit.
        if len(section) > chunk_size:

            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            chunks.extend(
                split_long_text(
                    section,
                    chunk_size,
                    overlap
                )
            )

            continue

        # Add the next complete clause if it fits.
        if not current_chunk:
            current_chunk = section

        elif len(current_chunk) + len(section) + 1 <= chunk_size:
            current_chunk += " " + section

        else:
            chunks.append(current_chunk)
            current_chunk = section

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
