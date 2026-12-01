import sqlite3
from typing import Any
from pathlib import Path
import re
from sources import CORPUS_DIR
import pymupdf
from documents import resolve_pdf_attachment
from contextlib import closing
from tempfile import TemporaryDirectory
from library import prepare_library_records, zot
from mcp.server.mcpserver.exceptions import ToolError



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

def index_pdf_attachment(
        connection: sqlite3.Connection,
        paper: dict[str, Any],
        attachment_key: str,
) -> str:
    """Index one PDF attachment and report the source of its text."""
    from documents import resolve_pdf_attachment
    _, pdf_path = resolve_pdf_attachment(paper["item_key"], attachment_key)
    body = read_zotero_cached_text(pdf_path, attachment_key)
    text_source = "zotero_cache"
    if not body.strip():
        with pymupdf.open(pdf_path) as pdf:
            if not pdf.needs_pass:
                body = "\n".join(page.get_text("text") for page in pdf)
        text_source = "pdf" if body.strip() else "metadata_only"
        
    insert_pdf_keyword_record(
        connection, paper, attachment_key, pdf_path.name, body
    )
    return text_source
    
def search_pdf_keywords(
        connection: sqlite3.Connection,
        query: str,
        top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return ranked PDF candidates for a keyword query."""
    if top_k < 1:
        raise ValueError("top_k 必须大于等于1")
    terms = re.findall(r"[^\W_]+", query.casefold())
    if not terms:
        return []
    match_query = "OR".join(f'"{term}"' for term in dict.fromkeys(terms))
    rows = connection.execute(
        """
        SELECT item_key, attachment_key, title, filename,
            -bm25(pdf_keywords) AS score
        FROM pdf_keywords
        WHERE pdf_keywords MATCH ?
        ORDER BY score DESC, item_key, attachment_key
        LIMIT ?
        """,
        (match_query, top_k),
    )
    return [
        {
            "item_key": item_key,
            "attachment_key": attachment_key,
            "title": title,
            "filename": filename,
            "score": score,
        }
        for item_key, attachment_key, title, filename, score in rows
    ]

def build_pdf_keyword_index(
    db_path: Path = PDF_KEYWORD_DB,
) -> dict[str, int]:
    """Build a fresh PDF keyword index and publish it after a successful build."""
    records = zot.everything(zot.items(limit=100))
    papers = prepare_library_records(records)
    if not papers:
        raise ValueError("Zotero 没有返回可用的文库记录")
    counts = {
        "papers": len(papers),
        "papers_without_pdf": sum(not paper["attachment_keys"] for paper in papers),
        "pdf_attachments": sum(len(paper["attachment_keys"]) for paper in papers),
        "zotero_cache": 0,
        "pdf": 0,
        "metadata_only": 0,
    }
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=db_path.parent) as directory:
        temp_path = Path(directory) / db_path.name
        with closing(open_pdf_keyword_index(temp_path)) as connection:
            with connection:
                create_pdf_keyword_table(connection)
                for paper in papers:
                    for attachment_key in paper["attachment_keys"]:
                        source = index_pdf_attachment(connection, paper, attachment_key)
                        counts[source] += 1
        temp_path.replace(db_path)
    return counts
def build_zotero_pdf_index() -> dict[str, int]:
    """Build or refresh the full Zotero PDF keyword index on explicit user request."""
    return build_pdf_keyword_index()
def search_zotero_pdf_index(query: str, top_k: int = 5) -> dict[str, object]:
    """Find candidate PDFs in the saved keyword index. Use retrieve_pdf for citations."""
    if not PDF_KEYWORD_DB.is_file():
        raise ToolError("请先调用build_zotero_pdf_index建立PDF关键词索引")
    with closing(open_pdf_keyword_index(read_only=True)) as connection:
        matches = search_pdf_keywords(connection, query, top_k)
    return {
        "source_kind": "pdf_keyword_candidates",
        "query": query,
        "match_count": len(matches),
        "matches": matches,
    }