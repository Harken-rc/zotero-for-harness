import sqlite3
from typing import Any
from pathlib import Path
import re
from sources import CORPUS_DIR
import pymupdf
from documents import resolve_pdf_attachment
from contextlib import closing
from library import prepare_library_records, zot
from mcp.server.mcpserver.exceptions import ToolError
import json



PDF_KEYWORD_DB = CORPUS_DIR.parent / "pdf_keyword_index.sqlite"
def open_pdf_keyword_index(
    db_path: Path = PDF_KEYWORD_DB,
    *,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Open the on-disk PDF keyword index for building or querying."""
    if read_only:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        return sqlite3.connect(uri, uri=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)
def create_pdf_keyword_table(connection: sqlite3.Connection) -> None:
    """Create the document-level full-text index for PDF attachments."""
    connection.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS pdf_keywords USING fts5(
            item_key UNINDEXED,
            attachment_key UNINDEXED,
            title,
            filename,
            abstract,
            tags,
            body,
            tokenize = 'porter unicode61'
            )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS pdf_keyword_state(
        item_key TEXT NOT NULL,
        attachment_key TEXT NOT NULL,
        signature TEXT NOT NULL,
        text_source TEXT NOT NULL,
        PRIMARY KEY (item_key, attachment_key)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS pdf_keyword_scope(
            item_key TEXT PRIMARY KEY NOT NULL,
            collection_keys TEXT NOT NULL,
            tags TEXT NOT NULL)
        """)
def insert_pdf_keyword_record(
        connection: sqlite3.Connection,
        paper: dict[str, Any],
        attachment_key: str,
        filename: str,
        body: str,
) -> None:
    """Insert one PDF attachment and its searchable text into the index."""
    connection.execute(
        """
        INSERT INTO pdf_keywords
            (item_key, attachment_key, title, filename, abstract, tags, body)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper["item_key"],
            attachment_key,
            paper["title"],
            filename,
            paper["abstract"],
            " ".join(paper["tags"]),
            body,
        ),
    )

def read_zotero_cached_text(pdf_path: Path, attachment_key: str) -> str:
    """Read the local Zotero text cache if it is at least as recent as the PDF."""
    if pdf_path.parent.name != attachment_key:
        return ""
    cache_path = pdf_path.parent / ".zotero-ft-cache"
    try:
        if cache_path.stat().st_mtime_ns < pdf_path.stat().st_mtime_ns:
            return ""
        return cache_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
def pdf_keyword_signature(
        paper: dict[str, Any],
        attachment_key: str,
        pdf_path: Path,
) -> str:
    """Describe the files and metadata used by one PDF index entry."""
    pdf_stat = pdf_path.stat()
    file_stats = [pdf_stat]
    if pdf_path.parent.name == attachment_key:
        cache_path = pdf_path.parent / ".zotero-ft-cache"
        try:
            cache_stat = cache_path.stat()
        except FileNotFoundError:
            cache_stat = None
        if cache_stat is not None and cache_stat.st_mtime_ns >= pdf_stat.st_mtime_ns:
            file_stats.append(cache_stat)
    return json.dumps({
        "version": 1,
        "pymupdf": pymupdf.VersionBind,
        "path": str(pdf_path),
        "files": [
            [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            for stat in file_stats
        ],
        "title": paper["title"],
        "abstract": paper["abstract"],
        "tags": " ".join(paper["tags"]),
    }, ensure_ascii=False)
def index_pdf_attachment(
        connection: sqlite3.Connection,
        paper: dict[str, Any],
        attachment_key: str,
        pdf_path: Path,
        signature: str,
) -> str:
    """Index one PDF attachment and report the source of its text."""

    body = read_zotero_cached_text(pdf_path, attachment_key)
    text_source = "zotero_cache"
    if not body.strip():
        with pymupdf.open(pdf_path) as pdf:
            if not pdf.needs_pass:
                body = "\n".join(page.get_text("text") for page in pdf)
        text_source = "pdf" if body.strip() else "metadata_only"
    if pdf_keyword_signature(paper, attachment_key, pdf_path) != signature:
        raise ValueError("构建索引期间 PDF 或 Zotero 文本缓存发生变化")
    insert_pdf_keyword_record(
        connection, paper, attachment_key, pdf_path.name, body
    )
    connection.execute(
        """
        INSERT INTO pdf_keyword_state
            (item_key, attachment_key, signature, text_source)
        VALUES(?, ?, ?, ?)
        """,
        (paper["item_key"], attachment_key, signature, text_source),
    )
    return text_source
    
def search_pdf_keywords(
        connection: sqlite3.Connection,
        query: str,
        top_k: int = 5,
        item_keys: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return ranked PDF candidates for a keyword query."""
    if top_k < 1:
        raise ValueError("top_k 必须大于等于1")
    terms = re.findall(r"[^\W_]+", query.casefold())
    if not terms:
        return []
    match_query = "OR".join(f'"{term}"' for term in dict.fromkeys(terms))
    item_keys_json = json.dumps(item_keys) if item_keys is not None else None
    rows = connection.execute(
        """
        SELECT rowid, item_key, attachment_key, title, filename,
            -bm25(pdf_keywords) AS score
        FROM pdf_keywords
        WHERE pdf_keywords MATCH ?
        AND (? IS NULL OR item_key IN (SELECT value FROM json_each(?)))
        ORDER BY score DESC, item_key, attachment_key
        LIMIT ?
        """,
        (match_query, item_keys_json, item_keys_json, top_k),
    )
    body_query = f"body:({match_query})"
    matches = []
    for row_id, item_key, attachment_key, title, filename, score in rows:
        preview = connection.execute(
            """
            SELECT snippet(pdf_keywords, 6, '', '', '..', 18)
            FROM pdf_keywords
            WHERE rowid = ? AND pdf_keywords MATCH ?
            """,
            (row_id, body_query),
        ).fetchone()
        matches.append({
            "item_key": item_key,
            "attachment_key": attachment_key,
            "title": title,
            "filename": filename,
            "score": score,
            "body_preview": " ".join(preview[0].split())[:240] if preview else "",
        })
    return matches

def remove_pdf_keyword_record(
        connection: sqlite3.Connection,
        item_key: str,
        attachment_key: str,
) -> None:
    """Remove an attachment from the keyword index and its state table."""
    key = (item_key, attachment_key)
    connection.execute(
        "DELETE FROM pdf_keywords WHERE item_key = ? AND attachment_key = ?", key
    )
    connection.execute(
        "DELETE FROM pdf_keyword_state WHERE item_key = ? AND attachment_key = ?", key
    )

def build_pdf_keyword_index(
        db_path: Path = PDF_KEYWORD_DB,
) -> dict[str, int]:
    """Refresh the pdf keyword index in a single transaction."""
    with closing(open_pdf_keyword_index(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        tables = {
            name for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
            )
        }
        records = zot.everything(zot.items(limit = 100))
        papers = prepare_library_records(records)
        if not papers and "pdf_keywords" not in tables:
            raise ValueError("Zotero 没有返回可用的文库记录")
        create_pdf_keyword_table(connection)
        if "pdf_keyword_state" not in tables:
            connection.execute("DELETE FROM pdf_keywords")
        previous = {
            (item_key, attachment_key): (signature, text_source)
            for item_key, attachment_key, signature, text_source in connection.execute(
                "SELECT item_key, attachment_key, signature, text_source FROM pdf_keyword_state"
            )
        }
        counts = {
            "papers": len(papers),
            "papers_without_pdf": sum(not paper["attachment_keys"] for paper in papers),
            "pdf_attachments": sum(len(paper["attachment_keys"]) for paper in papers),
            "zotero_cache": 0,
            "pdf": 0,
            "metadata_only": 0,
            "reused": 0,
            "updated": 0,
            "removed": 0,
        }
        for paper in papers:
            for attachment_key in paper["attachment_keys"]:
                key = (paper["item_key"], attachment_key)
                _, pdf_path = resolve_pdf_attachment(*key)
                signature = pdf_keyword_signature(paper, attachment_key, pdf_path)
                saved = previous.pop(key, None)
                if saved is not None and saved[0] == signature:
                    counts[saved[1]] += 1
                    counts["reused"] += 1
                    continue
                if saved is not None:
                    remove_pdf_keyword_record(connection, *key)
                source = index_pdf_attachment(
                    connection, paper, attachment_key, pdf_path, signature
                )
                counts[source] += 1
                counts["updated"] += 1
        for key in previous:
            remove_pdf_keyword_record(connection, *key)
            counts["removed"] += 1
        connection.executemany(
            """
            INSERT INTO pdf_keyword_scope (item_key, collection_keys, tags)
            VALUES(?, ?, ?)
            ON CONFLICT(item_key) DO UPDATE SET
                collection_keys = excluded.collection_keys,
                tags = excluded.tags
            WHERE pdf_keyword_scope.collection_keys != excluded.collection_keys
                OR pdf_keyword_scope.tags != excluded.tags
            """,
            (
                (
                    paper["item_key"],
                    json.dumps(sorted(set(paper["collection_keys"])), ensure_ascii=False),
                    json.dumps(sorted(set(paper["tags"])), ensure_ascii = False),
                )
                for paper in papers
                if paper["attachment_keys"]
            ),
        )
        connection.execute("""
            DELETE FROM pdf_keyword_scope
            WHERE item_key NOT IN (SELECT item_key FROM pdf_keyword_state)
        """)
    return counts
def build_zotero_pdf_index() -> dict[str, int]:
    """Build or refresh the full Zotero PDF keyword index on explicit user request."""
    return build_pdf_keyword_index()
def search_zotero_pdf_index(
        query: str,
        top_k: int = 5,
        item_keys: list[str] | None = None,
        collection_key: str | None = None,
        tag: str | None = None,
        ) -> dict[str, object]:
    """Find candidate PDFs in the saved keyword index. Use retrieve_pdf for citations.

    Combine all supplied filters. collection_key matches direct collection membership. tag matches the full Zotero tag. An empty item_keys list matches nothing.
    """
    if not PDF_KEYWORD_DB.is_file():
        raise ToolError("请先调用build_zotero_pdf_index建立PDF关键词索引")
    with closing(open_pdf_keyword_index(read_only=True)) as connection:
        connection.execute("BEGIN")
        tables = {
            name for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if "pdf_keywords" not in tables:
            raise ToolError("请先调用build_zotero_pdf_index建立PDF关键词索引")
        scoped_item_keys = item_keys
        if collection_key is not None or tag is not None:
            if "pdf_keyword_scope" not in tables:
                raise ToolError("请先调用build_zotero_pdf_index 刷新分类和标签索引")
            scoped_item_keys = [
                key for (key,) in connection.execute(
                    """
                    SELECT item_key
                    FROM pdf_keyword_scope
                    WHERE (:collection_key IS NULL OR :collection_key IN(
                        SELECT value FROM json_each(collection_keys)
                    ))
                    AND (:tag IS NULL OR :tag IN(
                        SELECT value FROM json_each(tags)
                    ))
                    AND (:item_keys IS NULL OR item_key IN (
                        SELECT value FROM json_each(:item_keys)
                        ))
                    """,
                    {
                        "collection_key": collection_key,
                        "tag": tag,
                        "item_keys": json.dumps(item_keys) if item_keys is not None else None
                    },
                )
            ]
        matches = search_pdf_keywords(connection, query, top_k, item_keys=scoped_item_keys)
    return {
        "source_kind": "pdf_keyword_candidates",
        "scope": {"item_keys": item_keys, "collection_key": collection_key, "tag": tag},
        "query": query,
        "match_count": len(matches),
        "matches": matches,
    }
