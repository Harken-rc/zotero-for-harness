"""Offline regression tests: synthetic metadata, PDFs and temporary indexes only."""
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scratch-service"))
import glossary
import keyword_index
import library


@pytest.fixture
def records(monkeypatch):
    records = [
        {"key": "PAPER001", "data": {
            "itemType": "journalArticle", "title": "Synthetic plasma study",
            "DOI": "10.1234/Example", "collections": ["COLL0001"],
            "tags": [{"tag": "magnetic null"}],
            "abstractNote": "Magnetospheric Multiscale (MMS) observes plasma.",
        }},
        {"key": "ATTACH01", "data": {
            "itemType": "attachment", "contentType": "application/pdf",
            "parentItem": "PAPER001",
        }},
    ]
    zot = SimpleNamespace(
        items=lambda **kwargs: records,
        everything=lambda result: result,
        item=lambda key: next(record for record in records if record["key"] == key),
    )
    monkeypatch.setattr(library, "zot", zot)
    monkeypatch.setattr(keyword_index, "zot", zot)
    return records


@pytest.fixture
def index(tmp_path, monkeypatch, records):
    pdf_path = tmp_path / "synthetic.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "UniqueToken reconnection boundary.")
        pdf.save(pdf_path)
    db_path = tmp_path / "index.sqlite"
    monkeypatch.setattr(keyword_index, "PDF_KEYWORD_DB", db_path)
    original_open = keyword_index.open_pdf_keyword_index
    monkeypatch.setattr(keyword_index, "open_pdf_keyword_index",
                        lambda db_path=db_path, **kwargs: original_open(db_path, **kwargs))
    monkeypatch.setattr(keyword_index, "resolve_pdf_attachment",
                        lambda *args: ({}, pdf_path))
    keyword_index.build_pdf_keyword_index(db_path)
    return db_path


def test_abbreviation_tool_preserves_source_and_offsets(records):
    result = glossary.extract_zotero_abstract_abbreviations("PAPER001")
    assert result["item_key"] == "PAPER001"
    assert result["doi"] == "10.1234/Example"
    assert result["term_count"] == 1
    term = result["terms"][0]
    assert term["long_form"] == "Magnetospheric Multiscale"
    assert term["short_form"] == "MMS"
    abstract = records[0]["data"]["abstractNote"]
    assert abstract[term["start_char"]:term["end_char"]] == term["evidence"]


@pytest.mark.parametrize("abstract", ["", None])
def test_abbreviation_tool_missing_abstract(records, abstract):
    records[0]["data"]["abstractNote"] = abstract
    result = glossary.extract_zotero_abstract_abbreviations("PAPER001")
    assert result["terms"] == []
    assert result["has_abstract"] is False


@pytest.mark.parametrize("query", ["10.1234/example", "https://doi.org/10.1234/EXAMPLE"])
def test_doi_lookup_exact_and_no_bm25(records, monkeypatch, query):
    def unexpected_bm25(**kwargs):
        pytest.fail("DOI lookup must not fall back to BM25")
    monkeypatch.setattr(library.BM25Retriever, "from_defaults", unexpected_bm25)
    result = library.search_library_metadata(query)
    assert [m["metadata"]["item_key"] for m in result["matches"]] == ["PAPER001"]
    assert library.search_library_metadata("10.1234/missing")["matches"] == []


def test_keyword_body_preview_and_combined_scope(index):
    result = keyword_index.search_zotero_pdf_index(
        "UniqueToken", item_keys=["PAPER001"], collection_key="COLL0001", tag="magnetic null"
    )
    assert result["match_count"] == 1
    assert "UniqueToken" in result["matches"][0]["body_preview"]
    for filters in ({"item_keys": []}, {"collection_key": "MISSING"}, {"tag": "magnetic"}):
        assert keyword_index.search_zotero_pdf_index("UniqueToken", **filters)["matches"] == []


def test_incremental_reuse_and_collection_only_refresh(index, records, monkeypatch):
    def unexpected_pdf(*args, **kwargs):
        pytest.fail("Unchanged PDF must not be parsed again")
    monkeypatch.setattr(keyword_index, "index_pdf_attachment", unexpected_pdf)
    records[0]["data"]["collections"] = ["COLL0002"]
    counts = keyword_index.build_pdf_keyword_index(index)
    assert (counts["reused"], counts["updated"], counts["removed"]) == (1, 0, 0)
    assert keyword_index.search_zotero_pdf_index("UniqueToken", collection_key="COLL0001")["matches"] == []
    assert keyword_index.search_zotero_pdf_index("UniqueToken", collection_key="COLL0002")["match_count"] == 1


def test_incremental_metadata_update_and_removal(index, records):
    records[0]["data"]["title"] = "Changed title"
    counts = keyword_index.build_pdf_keyword_index(index)
    assert (counts["updated"], counts["reused"]) == (1, 0)
    assert keyword_index.search_zotero_pdf_index("UniqueToken")["matches"][0]["title"] == "Changed title"
    records.pop()  # The attachment is no longer in this synthetic library.
    counts = keyword_index.build_pdf_keyword_index(index)
    assert counts["removed"] == 1
    assert keyword_index.search_zotero_pdf_index("UniqueToken")["matches"] == []


def test_failed_refresh_rolls_back_index_and_scope(index, records, monkeypatch):
    records[0]["data"]["title"] = "Must roll back"
    records.append({"key": "ATTACH02", "data": {
        "itemType": "attachment", "contentType": "application/pdf", "parentItem": "PAPER001",
    }})
    resolve = keyword_index.resolve_pdf_attachment
    def missing_attachment(item_key, attachment_key):
        if attachment_key == "ATTACH02":
            raise FileNotFoundError("synthetic missing PDF")
        return resolve(item_key, attachment_key)
    monkeypatch.setattr(keyword_index, "resolve_pdf_attachment", missing_attachment)
    with pytest.raises(FileNotFoundError, match="synthetic missing PDF"):
        keyword_index.build_pdf_keyword_index(index)
    result = keyword_index.search_zotero_pdf_index("UniqueToken", collection_key="COLL0001")
    assert result["match_count"] == 1
    assert result["matches"][0]["title"] == "Synthetic plasma study"
    with sqlite3.connect(index) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone() == ("ok",)


def test_missing_index_query_does_not_create_database(tmp_path, monkeypatch):
    missing = tmp_path / "missing.sqlite"
    monkeypatch.setattr(keyword_index, "PDF_KEYWORD_DB", missing)
    with pytest.raises(keyword_index.ToolError):
        keyword_index.search_zotero_pdf_index("plasma")
    assert not missing.exists()
