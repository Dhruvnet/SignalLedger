
import argparse
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv


# Project root: findocgpt/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_chunk(chunk_id: str):
    dsn = os.getenv("POSTGRES_DSN")

    if not dsn:
        raise RuntimeError("POSTGRES_DSN not found in .env")

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    chunk_id,
                    filing_id,
                    parent_chunk_id,
                    chunk_type,
                    item_key,
                    section_title,
                    content,
                    token_count,
                    metadata
                FROM chunks
                WHERE chunk_id = %s
                """,
                (chunk_id,),
            )

            return cur.fetchone()


def main():
    parser = argparse.ArgumentParser(
        description="Display a chunk's text and metadata by chunk ID."
    )
    parser.add_argument(
        "chunk_id",
        help="Exact chunk ID to retrieve",
    )

    args = parser.parse_args()

    try:
        chunk = get_chunk(args.chunk_id)
    except Exception as exc:
        print(f"Database error: {exc}", file=sys.stderr)
        sys.exit(1)

    if not chunk:
        print(f"Chunk not found: {args.chunk_id}")
        sys.exit(1)

    (
        chunk_id,
        filing_id,
        parent_chunk_id,
        chunk_type,
        item_key,
        section_title,
        content,
        token_count,
        metadata,
    ) = chunk

    print("=" * 80)
    print(f"Chunk ID       : {chunk_id}")
    print(f"Filing ID      : {filing_id}")
    print(f"Parent Chunk   : {parent_chunk_id}")
    print(f"Chunk Type     : {chunk_type}")
    print(f"Item Key       : {item_key}")
    print(f"Section        : {section_title}")
    print(f"Token Count    : {token_count}")
    print("=" * 80)

    print("\nCHUNK CONTENT\n")
    print(content or "[No content]")

    print("\n" + "=" * 80)
    print("METADATA")
    print("=" * 80)

    if metadata:
        for key, value in metadata.items():
            print(f"{key}: {value}")

    print("=" * 80)


if __name__ == "__main__":
    main()