# """
# src/findocgpt/storage/postgres_store.py

# Postgres is the source of truth (DESIGN.md section 3): raw chunk text + all
# metadata + ingestion status. reconciliation.py treats this store's chunk_id
# set as the anchor that Pinecone/BM25 are checked against.
# """

# from __future__ import annotations

# import json
# import os
# import time
# from contextlib import contextmanager
# from dataclasses import dataclass
# from typing import Optional

# import psycopg2
# import psycopg2.extras

# from findocgpt.storage.chunk_record import ChunkRecord


# class PostgresStoreError(Exception):
#     pass


# @dataclass(frozen=True)
# class PostgresConfig:
#     dsn: str

#     @classmethod
#     def from_env(cls) -> "PostgresConfig":
#         dsn = os.environ.get("POSTGRES_DSN") or os.environ.get("DATABASE_URL")
#         if not dsn:
#             raise PostgresStoreError(
#                 "POSTGRES_DSN (or DATABASE_URL) not set in .env -- needed to connect "
#                 "to the local docker-compose Postgres instance."
#             )
#         return cls(dsn=dsn)


# class PostgresStore:
#     def __init__(self, config: Optional[PostgresConfig] = None):
#         self.config = config or PostgresConfig.from_env()
#         self._conn = None
#         self._last_used = 0.0
#         self._connect()

#     def _connect(self) -> None:
#         self._conn = psycopg2.connect(
#             self.config.dsn,
#             connect_timeout=15,
#             keepalives=1,
#             keepalives_idle=30,
#             keepalives_interval=10,
#             keepalives_count=5,
#         )
#         self._conn.autocommit = True
#         self._last_used = time.monotonic()

#     def _ensure_conn(self) -> None:
#         """Neon kills idle connections on scale-to-zero. Ping only if idle
#         more than 30s, so the hot path costs nothing."""
#         if self._conn is None or self._conn.closed:
#             self._connect()
#             return
#         if time.monotonic() - self._last_used > 30:
#             try:
#                 with self._conn.cursor() as c:
#                     c.execute("SELECT 1")
#             except (psycopg2.OperationalError, psycopg2.InterfaceError):
#                 try:
#                     self._conn.close()
#                 except Exception:
#                     pass
#                 self._connect()
#         self._last_used = time.monotonic()

#     def close(self) -> None:
#         self._conn.close()

#     def __enter__(self) -> "PostgresStore":
#         return self

#     def __exit__(self, exc_type, exc, tb) -> None:
#         if exc_type is None:
#             self._conn.commit()
#         else:
#             self._conn.rollback()
#         self.close()

#     @contextmanager
#     def _cursor(self):
#         self._ensure_conn()
#         cur = self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
#         try:
#             yield cur
#         finally:
#             cur.close()
#             self._last_used = time.monotonic()

#     def apply_schema(
#         self, schema_path: str = "src/findocgpt/storage/schema.sql"
#     ) -> None:
#         with open(schema_path, "r", encoding="utf-8") as f:
#             sql = f.read()
#         with self._cursor() as cur:
#             cur.execute(sql)
#         self._conn.commit()

#     # ------------------------------------------------------------------ #
#     # ingested_filings
#     # ------------------------------------------------------------------ #

#     def upsert_ingested_filing(
#         self,
#         cik: str,
#         accession_number: str,
#         fiscal_year: int,
#         form: str,
#         ticker: Optional[str] = None,
#         status: str = "pending",
#     ) -> int:
#         with self._cursor() as cur:
#             cur.execute(
#                 """
#                 INSERT INTO ingested_filings (cik, accession_number, ticker, fiscal_year, form, status, updated_at)
#                 VALUES (%s, %s, %s, %s, %s, %s, now())
#                 ON CONFLICT (cik, accession_number)
#                 DO UPDATE SET status = EXCLUDED.status,
#                             chunk_count = 0,
#                             error = NULL,
#                             updated_at = now()
#                 RETURNING id
#                 """,
#                 (cik, accession_number, ticker, fiscal_year, form, status),
#             )
#             row = cur.fetchone()
#         self._conn.commit()
#         return row["id"]

#     def update_filing_status(
#         self,
#         filing_id: int,
#         status: str,
#         chunk_count: Optional[int] = None,
#         error: Optional[str] = None,
#     ) -> None:
#         with self._cursor() as cur:
#             cur.execute(
#                 """
#                 UPDATE ingested_filings
#                 SET status = %s,
#                     chunk_count = COALESCE(%s, chunk_count),
#                     error = %s,
#                     updated_at = now()
#                 WHERE id = %s
#                 """,
#                 (status, chunk_count, error, filing_id),
#             )
#         self._conn.commit()

#     def get_filing_status(self, cik: str, accession_number: str) -> Optional[dict]:
#         with self._cursor() as cur:
#             cur.execute(
#                 "SELECT * FROM ingested_filings WHERE cik = %s AND accession_number = %s",
#                 (cik, accession_number),
#             )
#             row = cur.fetchone()
#         return dict(row) if row else None

#     def list_filings(self, status: Optional[str] = None) -> list[dict]:
#         with self._cursor() as cur:
#             if status:
#                 cur.execute(
#                     "SELECT * FROM ingested_filings WHERE status = %s ORDER BY id",
#                     (status,),
#                 )
#             else:
#                 cur.execute("SELECT * FROM ingested_filings ORDER BY id")
#             rows = cur.fetchall()
#         return [dict(r) for r in rows]

#     # ------------------------------------------------------------------ #
#     # chunks
#     # ------------------------------------------------------------------ #
#     def write_chunks(self, chunks: list[ChunkRecord]) -> None:
#         if not chunks:
#             return
#         with self._cursor() as cur:
#             psycopg2.extras.execute_batch(
#                 cur,
#                 """
#                 INSERT INTO chunks
#                     (chunk_id, filing_id, parent_chunk_id, chunk_type, item_key,
#                      section_title, content, token_count, metadata)
#                 VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
#                 ON CONFLICT (chunk_id) DO UPDATE SET
#                     content = EXCLUDED.content,
#                     metadata = EXCLUDED.metadata
#                 """,
#                 [
#                     (
#                         c.chunk_id,
#                         c.filing_id,
#                         c.parent_chunk_id,
#                         c.chunk_type,
#                         c.item_key,
#                         c.section_title,
#                         c.content,
#                         c.token_count,
#                         json.dumps(c.metadata),
#                     )
#                     for c in chunks
#                 ],
#             )
#         self._conn.commit()

#     def get_chunk_ids_for_filing(
#         self, filing_id: int, chunk_type: Optional[str] = None
#     ) -> set[str]:
#         with self._cursor() as cur:
#             if chunk_type:
#                 cur.execute(
#                     "SELECT chunk_id FROM chunks WHERE filing_id = %s AND chunk_type = %s",
#                     (filing_id, chunk_type),
#                 )
#             else:
#                 cur.execute(
#                     "SELECT chunk_id FROM chunks WHERE filing_id = %s", (filing_id,)
#                 )
#             rows = cur.fetchall()
#         return {r["chunk_id"] for r in rows}

#     def get_chunks_for_filing(self, filing_id: int) -> list[ChunkRecord]:
#         with self._cursor() as cur:
#             cur.execute("SELECT * FROM chunks WHERE filing_id = %s", (filing_id,))
#             rows = cur.fetchall()
#         return [
#             ChunkRecord(
#                 chunk_id=r["chunk_id"],
#                 filing_id=r["filing_id"],
#                 chunk_type=r["chunk_type"],
#                 content=r["content"],
#                 item_key=r["item_key"],
#                 section_title=r["section_title"],
#                 parent_chunk_id=r["parent_chunk_id"],
#                 token_count=r["token_count"],
#                 metadata=r["metadata"] or {},
#             )
#             for r in rows
#         ]

#     def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
#         """Batch lookup by chunk_id. Needed for parent expansion in
#         retriever.py and citation_checker.py's cited-chunk lookup.

#         FIX: this method was previously defined outside the class body
#         (module-level function, never attached to PostgresStore -- calling
#         pg.get_chunks_by_ids() raised AttributeError). Moved inside the
#         class where it belongs; logic itself was already correct."""
#         if not chunk_ids:
#             return {}
#         with self._cursor() as cur:
#             cur.execute("SELECT * FROM chunks WHERE chunk_id = ANY(%s)", (chunk_ids,))
#             rows = cur.fetchall()
#         return {
#             r["chunk_id"]: ChunkRecord(
#                 chunk_id=r["chunk_id"],
#                 filing_id=r["filing_id"],
#                 chunk_type=r["chunk_type"],
#                 content=r["content"],
#                 item_key=r["item_key"],
#                 section_title=r["section_title"],
#                 parent_chunk_id=r["parent_chunk_id"],
#                 token_count=r["token_count"],
#                 metadata=r["metadata"] or {},
#             )
#             for r in rows
#         }

#     def delete_chunks_for_filing(self, filing_id: int) -> int:
#         """Remove every chunk row for a filing. Called before a re-write so
#         stale chunk_ids from an older chunker/parser run cannot linger in
#         Postgres (upsert alone never deletes them)."""
#         with self._cursor() as cur:
#             cur.execute("DELETE FROM chunks WHERE filing_id = %s", (filing_id,))
#             deleted = cur.rowcount
#         self._conn.commit()
#         return deleted

#     def get_fiscal_years_for_filing_ids(self, filing_ids: set[int]) -> dict[int, int]:
#         if not filing_ids:
#             return {}
#         with self._cursor() as cur:
#             cur.execute(
#                 "SELECT id, fiscal_year FROM ingested_filings WHERE id = ANY(%s)",
#                 (list(filing_ids),),
#             )
#             rows = cur.fetchall()
#         return {r["id"]: r["fiscal_year"] for r in rows}

#     # ------------------------------------------------------------------ #
#     # reconciliation logging
#     # ------------------------------------------------------------------ #
#     def log_reconciliation(
#         self,
#         filing_id: int,
#         status: str,
#         postgres_count: int,
#         pinecone_count: int,
#         bm25_count: int,
#         details: dict,
#     ) -> None:
#         with self._cursor() as cur:
#             cur.execute(
#                 """
#                 INSERT INTO reconciliation_log
#                     (filing_id, status, postgres_count, pinecone_count, bm25_count, details)
#                 VALUES (%s, %s, %s, %s, %s, %s)
#                 """,
#                 (
#                     filing_id,
#                     status,
#                     postgres_count,
#                     pinecone_count,
#                     bm25_count,
#                     json.dumps(details),
#                 ),
#             )
#         self._conn.commit()

#     def get_filing_ids(self, cik: str, fiscal_year: int) -> list[int]:
#         with self._cursor() as cur:
#             cur.execute(
#                 "SELECT id FROM ingested_filings WHERE cik = %s AND fiscal_year = %s",
#                 (cik, fiscal_year),
#             )
#             rows = cur.fetchall()
#         return [r["id"] for r in rows]

#     def get_cik_for_filing_ids(self, filing_ids: set[int]) -> dict[int, str]:
#         if not filing_ids:
#             return {}
#         with self._cursor() as cur:
#             cur.execute(
#                 "SELECT id, cik FROM ingested_filings WHERE id = ANY(%s)",
#                 (list(filing_ids),),
#             )
#             rows = cur.fetchall()
#         return {r["id"]: r["cik"] for r in rows}

#     def get_chunk_ids_by_item_key(
#         self, filing_ids: set[int], item_keys: list[str]
#     ) -> set[str]:
#         if not filing_ids or not item_keys:
#             return set()
#         with self._cursor() as cur:
#             cur.execute(
#                 "SELECT chunk_id FROM chunks WHERE filing_id = ANY(%s) AND item_key = ANY(%s)",
#                 (list(filing_ids), item_keys),
#             )
#             rows = cur.fetchall()
#         return {r["chunk_id"] for r in rows}

#     def get_ingested_years(self, cik: str) -> list[int]:
#         """Local-corpus fiscal years for cik. Replaces live SEC EDGAR
#         call in year_resolution.py's no-year-stated default paths
#         (UPDATE.MD §4.10d)."""
#         with self._cursor() as cur:
#             cur.execute(
#                 "SELECT DISTINCT fiscal_year FROM ingested_filings WHERE cik = %s "
#                 "ORDER BY fiscal_year DESC",
#                 (cik,),
#             )
#             rows = cur.fetchall()
#         return [r["fiscal_year"] for r in rows]



"""
src/findocgpt/storage/postgres_store.py

Postgres is the source of truth (DESIGN.md section 3): raw chunk text + all
metadata + ingestion status. reconciliation.py treats this store's chunk_id
set as the anchor that Pinecone/BM25 are checked against.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional
import functools
import psycopg2
import psycopg2.extras

from findocgpt.storage.chunk_record import ChunkRecord


class PostgresStoreError(Exception):
    pass

def _retry_read(fn):
    """Reconnect + retry idempotent reads if server dropped (restart/OOM)."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        last = None
        for attempt in range(10):
            try:
                return fn(self, *args, **kwargs)
            except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
                last = exc
                try:
                    if self._conn is not None:
                        self._conn.close()
                except Exception:
                    pass
                time.sleep(3)
                try:
                    self._connect()
                except psycopg2.OperationalError as exc2:
                    last = exc2
        raise last
    return wrapper

@dataclass(frozen=True)
class PostgresConfig:
    dsn: str

    @classmethod
    def from_env(cls) -> "PostgresConfig":
        dsn = os.environ.get("POSTGRES_DSN") or os.environ.get("DATABASE_URL")
        if not dsn:
            raise PostgresStoreError(
                "POSTGRES_DSN (or DATABASE_URL) not set in .env -- needed to connect "
                "to the local docker-compose Postgres instance."
            )
        return cls(dsn=dsn)


class PostgresStore:
    def __init__(self, config: Optional[PostgresConfig] = None):
        self.config = config or PostgresConfig.from_env()
        self._conn = None
        self._last_used = 0.0
        self._connect()

    def _connect(self) -> None:
        self._conn = psycopg2.connect(
            self.config.dsn,
            connect_timeout=15,
            keepalives=1,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=5,
        )
        self._conn.autocommit = True
        self._last_used = time.monotonic()

    def _ensure_conn(self) -> None:
        """Neon kills idle connections on scale-to-zero. Ping only if idle
        more than 30s, so the hot path costs nothing."""
        if self._conn is None or self._conn.closed:
            self._connect()
            return
        if time.monotonic() - self._last_used > 30:
            try:
                with self._conn.cursor() as c:
                    c.execute("SELECT 1")
            except (psycopg2.OperationalError, psycopg2.InterfaceError):
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._connect()
        self._last_used = time.monotonic()

    def __enter__(self) -> "PostgresStore":
        return self

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self._conn is not None and not self._conn.closed:
                if exc_type is None:
                    self._conn.commit()
                else:
                    self._conn.rollback()
        finally:
            self.close()

    @contextmanager
    def _cursor(self):
        self._ensure_conn()
        cur = self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        try:
            yield cur
        finally:
            cur.close()
            self._last_used = time.monotonic()

    def apply_schema(
        self, schema_path: str = "src/findocgpt/storage/schema.sql"
    ) -> None:
        with open(schema_path, "r", encoding="utf-8") as f:
            sql = f.read()
        with self._cursor() as cur:
            cur.execute(sql)
        self._conn.commit()

    # ------------------------------------------------------------------ #
    # ingested_filings
    # ------------------------------------------------------------------ #

    def upsert_ingested_filing(
        self,
        cik: str,
        accession_number: str,
        fiscal_year: int,
        form: str,
        ticker: Optional[str] = None,
        status: str = "pending",
    ) -> int:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingested_filings (cik, accession_number, ticker, fiscal_year, form, status, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, now())
                ON CONFLICT (cik, accession_number)
                DO UPDATE SET status = EXCLUDED.status,
                            chunk_count = 0,
                            error = NULL,
                            updated_at = now()
                RETURNING id
                """,
                (cik, accession_number, ticker, fiscal_year, form, status),
            )
            row = cur.fetchone()
        self._conn.commit()
        return row["id"]

    def update_filing_status(
        self,
        filing_id: int,
        status: str,
        chunk_count: Optional[int] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                UPDATE ingested_filings
                SET status = %s,
                    chunk_count = COALESCE(%s, chunk_count),
                    error = %s,
                    updated_at = now()
                WHERE id = %s
                """,
                (status, chunk_count, error, filing_id),
            )
        self._conn.commit()

    def get_filing_status(self, cik: str, accession_number: str) -> Optional[dict]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM ingested_filings WHERE cik = %s AND accession_number = %s",
                (cik, accession_number),
            )
            row = cur.fetchone()
        return dict(row) if row else None

    @_retry_read
    def list_filings(self, status: Optional[str] = None) -> list[dict]:
        with self._cursor() as cur:
            if status:
                cur.execute(
                    "SELECT * FROM ingested_filings WHERE status = %s ORDER BY id",
                    (status,),
                )
            else:
                cur.execute("SELECT * FROM ingested_filings ORDER BY id")
            rows = cur.fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # chunks
    # ------------------------------------------------------------------ #
    def write_chunks(self, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            return
        with self._cursor() as cur:
            psycopg2.extras.execute_batch(
                cur,
                """
                INSERT INTO chunks
                    (chunk_id, filing_id, parent_chunk_id, chunk_type, item_key,
                     section_title, content, token_count, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    content = EXCLUDED.content,
                    metadata = EXCLUDED.metadata
                """,
                [
                    (
                        c.chunk_id,
                        c.filing_id,
                        c.parent_chunk_id,
                        c.chunk_type,
                        c.item_key,
                        c.section_title,
                        c.content,
                        c.token_count,
                        json.dumps(c.metadata),
                    )
                    for c in chunks
                ],
            )
        self._conn.commit()

    @_retry_read
    def get_chunk_ids_for_filing(
        self, filing_id: int, chunk_type: Optional[str] = None
    ) -> set[str]:
        with self._cursor() as cur:
            if chunk_type:
                cur.execute(
                    "SELECT chunk_id FROM chunks WHERE filing_id = %s AND chunk_type = %s",
                    (filing_id, chunk_type),
                )
            else:
                cur.execute(
                    "SELECT chunk_id FROM chunks WHERE filing_id = %s", (filing_id,)
                )
            rows = cur.fetchall()
        return {r["chunk_id"] for r in rows}

    def get_chunks_for_filing(self, filing_id: int) -> list[ChunkRecord]:
        with self._cursor() as cur:
            cur.execute("SELECT * FROM chunks WHERE filing_id = %s", (filing_id,))
            rows = cur.fetchall()
        return [
            ChunkRecord(
                chunk_id=r["chunk_id"],
                filing_id=r["filing_id"],
                chunk_type=r["chunk_type"],
                content=r["content"],
                item_key=r["item_key"],
                section_title=r["section_title"],
                parent_chunk_id=r["parent_chunk_id"],
                token_count=r["token_count"],
                metadata=r["metadata"] or {},
            )
            for r in rows
        ]

    def get_chunks_for_filings_by_item(
        self,
        filing_ids: list[int] | set[int],
        item_keys: list[str],
        chunk_type: str = "child",
    ) -> list[ChunkRecord]:
        """Load a filing section in document order for deterministic drift.

        Retrieval-ranked evidence is intentionally not used for drift: absence
        claims are only meaningful when every stored section unit is compared.
        """
        if not filing_ids or not item_keys:
            return []
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT * FROM chunks
                WHERE filing_id = ANY(%s)
                  AND item_key = ANY(%s)
                  AND chunk_type = %s
                ORDER BY filing_id, item_key, chunk_id
                """,
                (list(filing_ids), item_keys, chunk_type),
            )
            rows = cur.fetchall()
        return [
            ChunkRecord(
                chunk_id=r["chunk_id"],
                filing_id=r["filing_id"],
                chunk_type=r["chunk_type"],
                content=r["content"],
                item_key=r["item_key"],
                section_title=r["section_title"],
                parent_chunk_id=r["parent_chunk_id"],
                token_count=r["token_count"],
                metadata=r["metadata"] or {},
            )
            for r in rows
        ]

    @_retry_read
    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        """Batch lookup by chunk_id. Needed for parent expansion in
        retriever.py and citation_checker.py's cited-chunk lookup.

        FIX: this method was previously defined outside the class body
        (module-level function, never attached to PostgresStore -- calling
        pg.get_chunks_by_ids() raised AttributeError). Moved inside the
        class where it belongs; logic itself was already correct."""
        if not chunk_ids:
            return {}
        with self._cursor() as cur:
            cur.execute("SELECT * FROM chunks WHERE chunk_id = ANY(%s)", (chunk_ids,))
            rows = cur.fetchall()
        return {
            r["chunk_id"]: ChunkRecord(
                chunk_id=r["chunk_id"],
                filing_id=r["filing_id"],
                chunk_type=r["chunk_type"],
                content=r["content"],
                item_key=r["item_key"],
                section_title=r["section_title"],
                parent_chunk_id=r["parent_chunk_id"],
                token_count=r["token_count"],
                metadata=r["metadata"] or {},
            )
            for r in rows
        }

    def delete_chunks_for_filing(self, filing_id: int) -> int:
        """Remove every chunk row for a filing. Called before a re-write so
        stale chunk_ids from an older chunker/parser run cannot linger in
        Postgres (upsert alone never deletes them)."""
        with self._cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE filing_id = %s", (filing_id,))
            deleted = cur.rowcount
        self._conn.commit()
        return deleted

    @_retry_read
    def get_fiscal_years_for_filing_ids(self, filing_ids: set[int]) -> dict[int, int]:
        if not filing_ids:
            return {}
        with self._cursor() as cur:
            cur.execute(
                "SELECT id, fiscal_year FROM ingested_filings WHERE id = ANY(%s)",
                (list(filing_ids),),
            )
            rows = cur.fetchall()
        return {r["id"]: r["fiscal_year"] for r in rows}

    # ------------------------------------------------------------------ #
    # reconciliation logging
    # ------------------------------------------------------------------ #
    def log_reconciliation(
        self,
        filing_id: int,
        status: str,
        postgres_count: int,
        pinecone_count: int,
        bm25_count: int,
        details: dict,
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO reconciliation_log
                    (filing_id, status, postgres_count, pinecone_count, bm25_count, details)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    filing_id,
                    status,
                    postgres_count,
                    pinecone_count,
                    bm25_count,
                    json.dumps(details),
                ),
            )
        self._conn.commit()

    @_retry_read
    def get_filing_ids(self, cik: str, fiscal_year: int) -> list[int]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT id FROM ingested_filings WHERE cik = %s AND fiscal_year = %s",
                (cik, fiscal_year),
            )
            rows = cur.fetchall()
        return [r["id"] for r in rows]
    
    @_retry_read
    def get_cik_for_filing_ids(self, filing_ids: set[int]) -> dict[int, str]:
        if not filing_ids:
            return {}
        with self._cursor() as cur:
            cur.execute(
                "SELECT id, cik FROM ingested_filings WHERE id = ANY(%s)",
                (list(filing_ids),),
            )
            rows = cur.fetchall()
        return {r["id"]: r["cik"] for r in rows}

    @_retry_read
    def get_chunk_ids_by_item_key(
        self, filing_ids: set[int], item_keys: list[str]
    ) -> set[str]:
        if not filing_ids or not item_keys:
            return set()
        with self._cursor() as cur:
            cur.execute(
                "SELECT chunk_id FROM chunks WHERE filing_id = ANY(%s) AND item_key = ANY(%s)",
                (list(filing_ids), item_keys),
            )
            rows = cur.fetchall()
        return {r["chunk_id"] for r in rows}

    @_retry_read
    def get_ingested_years(self, cik: str) -> list[int]:
        """Local-corpus fiscal years for cik. Replaces live SEC EDGAR
        call in year_resolution.py's no-year-stated default paths
        (UPDATE.MD §4.10d)."""
        with self._cursor() as cur:
            cur.execute(
                "SELECT DISTINCT fiscal_year FROM ingested_filings WHERE cik = %s "
                "ORDER BY fiscal_year DESC",
                (cik,),
            )
            rows = cur.fetchall()
        return [r["fiscal_year"] for r in rows]
