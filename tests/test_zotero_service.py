"""Offline regression tests: synthetic metadata, PDFs and temporary indexes only."""
import json
import sqlite3
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from llama_index.core.schema import MetadataMode
import pymupdf
import pytest

# 测试从项目根目录运行，先把 scratch-service 加入导入路径，才能直接 import 里面的模块。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scratch-service"))
import evidence
import glossary
import keyword_index
import library


# 合成的 Zotero 文库：一篇论文（PAPER001）和它的一个 PDF 附件（ATTACH01）。
# 用 SimpleNamespace 伪造一个只有 items、everything、item 三个方法的 zot，
# 再用 monkeypatch 替换各模块里的 zot，测试期间不会连接真实的 Zotero。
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


# 在临时目录里生成一页合成 PDF，并用它建立临时关键词索引。
# PDF_KEYWORD_DB 和 open_pdf_keyword_index 都指向临时数据库，不碰真实索引；
# resolve_pdf_attachment 被替换成直接返回这份合成 PDF 的路径。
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


# 从摘要里提取出 MMS 的全称，并且字符下标能切回摘要里的原文。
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


# 摘要为空字符串或缺失（None）时，返回空候选，并标明没有摘要。
# parametrize 让同一个测试分别用 "" 和 None 各跑一次。
@pytest.mark.parametrize("abstract", ["", None])
def test_abbreviation_tool_missing_abstract(records, abstract):
    records[0]["data"]["abstractNote"] = abstract
    result = glossary.extract_zotero_abstract_abbreviations("PAPER001")
    assert result["terms"] == []
    assert result["has_abstract"] is False


# DOI 大小写不同、带或不带 https://doi.org/ 前缀都能精确找到论文，而且不会退回 BM25；
# 不存在的 DOI 返回空结果。
@pytest.mark.parametrize("query", ["10.1234/example", "https://doi.org/10.1234/EXAMPLE"])
def test_doi_lookup_exact_and_no_bm25(records, monkeypatch, query):
    # 一旦调用 BM25 就让测试失败。
    def unexpected_bm25(**kwargs):
        pytest.fail("DOI lookup must not fall back to BM25")
    monkeypatch.setattr(library.BM25Retriever, "from_defaults", unexpected_bm25)
    result = library.search_library_metadata(query)
    assert [m["metadata"]["item_key"] for m in result["matches"]] == ["PAPER001"]
    assert library.search_library_metadata("10.1234/missing")["matches"] == []


# 正文关键词能找到论文并返回正文预览；论文 Key、分类、标签同时给出时取交集。
# 空的 Key 列表、不存在的分类、只写了一半的标签都应该查不到。
def test_keyword_body_preview_and_combined_scope(index):
    result = keyword_index.search_zotero_pdf_index(
        "UniqueToken", item_keys=["PAPER001"], collection_key="COLL0001", tag="magnetic null"
    )
    assert result["match_count"] == 1
    assert "UniqueToken" in result["matches"][0]["body_preview"]
    for filters in ({"item_keys": []}, {"collection_key": "MISSING"}, {"tag": "magnetic"}):
        assert keyword_index.search_zotero_pdf_index("UniqueToken", **filters)["matches"] == []


# 只改了论文的分类时，刷新索引不重新读取 PDF 正文，但分类筛选要随之更新。
def test_incremental_reuse_and_collection_only_refresh(index, records, monkeypatch):
    # 一旦重新解析 PDF 就让测试失败。
    def unexpected_pdf(*args, **kwargs):
        pytest.fail("Unchanged PDF must not be parsed again")
    monkeypatch.setattr(keyword_index, "index_pdf_attachment", unexpected_pdf)
    records[0]["data"]["collections"] = ["COLL0002"]
    counts = keyword_index.build_pdf_keyword_index(index)
    assert (counts["reused"], counts["updated"], counts["removed"]) == (1, 0, 0)
    assert keyword_index.search_zotero_pdf_index("UniqueToken", collection_key="COLL0001")["matches"] == []
    assert keyword_index.search_zotero_pdf_index("UniqueToken", collection_key="COLL0002")["match_count"] == 1


# 改了标题，刷新后这个附件被更新；附件从文库里删除后，刷新会把它移出索引。
def test_incremental_metadata_update_and_removal(index, records):
    records[0]["data"]["title"] = "Changed title"
    counts = keyword_index.build_pdf_keyword_index(index)
    assert (counts["updated"], counts["reused"]) == (1, 0)
    assert keyword_index.search_zotero_pdf_index("UniqueToken")["matches"][0]["title"] == "Changed title"
    records.pop()  # The attachment is no longer in this synthetic library.
    counts = keyword_index.build_pdf_keyword_index(index)
    assert counts["removed"] == 1
    assert keyword_index.search_zotero_pdf_index("UniqueToken")["matches"] == []


# 刷新途中出错（新附件找不到 PDF）时，整次刷新回滚：
# 标题和分类范围都保持刷新前的样子，数据库完整性检查通过。
def test_failed_refresh_rolls_back_index_and_scope(index, records, monkeypatch):
    records[0]["data"]["title"] = "Must roll back"
    records.append({"key": "ATTACH02", "data": {
        "itemType": "attachment", "contentType": "application/pdf", "parentItem": "PAPER001",
    }})
    resolve = keyword_index.resolve_pdf_attachment
    # 只有新加的 ATTACH02 找不到文件，其他附件照常处理。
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


# 索引不存在时查询会报错，而且不会因为查询顺手建出一个空数据库文件。
def test_missing_index_query_does_not_create_database(tmp_path, monkeypatch):
    missing = tmp_path / "missing.sqlite"
    monkeypatch.setattr(keyword_index, "PDF_KEYWORD_DB", missing)
    with pytest.raises(keyword_index.ToolError):
        keyword_index.search_zotero_pdf_index("plasma")
    assert not missing.exists()


# 防止句子索引建到一半中断后永远不可用。这个测试会建一个带残留文件的旧目录，
# 分三种情况：完成记录缺失、JSON 只写了一半、完成记录缺少语料指纹。
# 检查第一次检索会重建索引并清掉残留文件，第二次检索直接复用。
# 它能抓到的典型错误：捕获的异常类型写错、完成记录写到错误位置、发布新目录的缩进放错层级。
@pytest.mark.parametrize("manifest_text", [None, "{", '{"schema_version": 1, "node_count": 1}'])
def test_retrieve_pdf_rebuilds_incomplete_sentence_index(tmp_path, monkeypatch, manifest_text):
    """Rebuild an interrupted sentence index and reuse the replacement."""
    text = "Plasma crosses the reconnection boundary."
    corpus = {
        "schema_version": 1,
        "library": "0",
        "item_key": "PAPER001",
        "attachment_key": "ATTACH01",
        "page_count": 1,
        "pages": [{
            "pdf_page": 1,
            "text": text,
            "sentences": [{
                "sentence_number": 1, "start_char": 0, "end_char": len(text), "text": text,
            }],
        }],
    }
    # 语料文件名必须等于文件内容的 SHA-256，沿用生产代码的真实校验。
    content = json.dumps(corpus).encode("utf-8")
    corpus_id = sha256(content).hexdigest()
    (tmp_path / f"{corpus_id}.json").write_bytes(content)
    # 语料和索引都放进临时目录，不读写 .runtime，也不连接 Zotero。
    monkeypatch.setattr(evidence, "CORPUS_DIR", tmp_path)
    monkeypatch.setattr(evidence, "BM25_DIR", tmp_path / "bm25")
    monkeypatch.setattr(evidence, "build_pdf_corpus", lambda *_: {
        "corpus_id": corpus_id, "item_key": "PAPER001", "attachment_key": "ATTACH01",
        "title": "Synthetic paper", "doi": "", "pdf_sha256": "0" * 64, "status": "reused",
    })

    # 模拟中断留下的半成品目录：有残留文件，完成记录按参数缺失或写坏。
    index_path = evidence.BM25_DIR / corpus_id
    index_path.mkdir(parents=True)
    (index_path / "partial").write_text("interrupted", encoding="utf-8")
    if manifest_text is not None:
        (index_path / "manifest.json").write_text(manifest_text, encoding="utf-8")

    args = ("PAPER001", "ATTACH01", "plasma", "Where does the plasma cross?")
    rebuilt = evidence.retrieve_pdf(*args)
    assert rebuilt["index_status"] == "created"
    assert rebuilt["matches"][0]["text"] == text
    assert not (index_path / "partial").exists()
    assert evidence.retrieve_pdf(*args)["index_status"] == "reused"


# 防止检索文本处理误改数学符号和行内连字符，也防止漏掉常见连字。
# 行尾断词要同时保留拆开和合并两种写法，连续多次断行要一次处理完。
@pytest.mark.parametrize(("raw", "expected"), [
    ("ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ", "ff fi fl ffi ffl st st"),
    ("recon-\nnection", "recon nection reconnection"),
    ("recon-\r\n  nection", "recon nection reconnection"),
    ("recon\u00ad\nnection", "recon nection reconnection"),
    ("field-\naligned", "field aligned fieldaligned"),
    ("low-\nlatitude", "low latitude lowlatitude"),
    ("re-\ncon-\nnection", "re con nection reconnection"),
    ("field-aligned 2-\nD ∇B x² 𝑥", "field-aligned 2-\nD ∇B x² 𝑥"),
])
def test_normalize_sentence_text(raw, expected):
    """Keep split and joined line-end variants while preserving other notation."""
    assert evidence.normalize_sentence_text(raw) == expected


# 防止只处理查询、不处理索引（或反过来），防止复合词因合并而漏检，
# 也防止处理后的文字覆盖返回给模型的证据原文和字符位置。
# 同时检查没有版本号的旧索引会自动重建一次，之后复用。
@pytest.mark.parametrize("query", [
    "field", "ﬁeld", "reconnection", "recon-\nnection",
    "low latitude", "low-latitude", "field aligned", "field-aligned",
    "three dimensional",
])
def test_sentence_normalization_rebuilds_old_index_and_preserves_raw_text(
    tmp_path, monkeypatch, query,
):
    """Retrieve ordinary words and compounds while retaining original evidence."""
    raw = (
        "The magnetic ﬁeld vanishes during recon-\nnection with "
        "low-\nlatitude, field-\naligned and three-\ndimensional plasma ﬂow."
    )
    corpus = {
        "schema_version": 1,
        "library": "0", "item_key": "PAPER001", "attachment_key": "ATTACH01",
        "page_count": 1,
        "pages": [{
            "pdf_page": 1, "text": raw,
            "sentences": [{
                "sentence_number": 1, "start_char": 0, "end_char": len(raw), "text": raw,
            }],
        }],
    }
    # 保留真实的语料指纹校验，文件全部放在 pytest 临时目录。
    content = json.dumps(corpus).encode("utf-8")
    corpus_id = sha256(content).hexdigest()
    corpus_path = tmp_path / f"{corpus_id}.json"
    corpus_path.write_bytes(content)
    monkeypatch.setattr(evidence, "CORPUS_DIR", tmp_path)
    monkeypatch.setattr(evidence, "BM25_DIR", tmp_path / "bm25")
    monkeypatch.setattr(evidence, "build_pdf_corpus", lambda *_: {
        "corpus_id": corpus_id, "item_key": "PAPER001", "attachment_key": "ATTACH01",
        "title": "Synthetic paper", "doi": "", "pdf_sha256": "0" * 64, "status": "reused",
    })

    # 模拟一份能加载、但没有检索文本版本号的旧索引。
    index_path = evidence.BM25_DIR / corpus_id
    index_path.mkdir(parents=True)
    old = evidence.BM25Retriever.from_defaults(
        nodes=[evidence.TextNode(text=raw)], similarity_top_k=1, language="en",
    )
    old.persist(str(index_path))
    manifest_path = index_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 1, "corpus_id": corpus_id, "node_count": 1,
    }), encoding="utf-8")

    result = evidence.retrieve_pdf("PAPER001", "ATTACH01", query, "Which conditions apply?")
    assert result["index_status"] == "created"
    assert result["match_count"] == 1

    # 返回的候选必须仍是原文，并能按原偏移切回页面文本。
    match = result["matches"][0]
    metadata = match["metadata"]
    assert match["text"] == raw
    assert corpus["pages"][0]["text"][metadata["start_char"]:metadata["end_char"]] == raw
    assert "raw_text" not in metadata
    assert evidence.get_candidate(match["candidate_id"])["text"] == raw
    assert corpus_path.read_bytes() == content

    # 原文保存在元数据中，但参与 BM25 的内容只应包含处理后的文本。
    loaded = evidence.BM25Retriever.from_persist_dir(str(index_path))
    node = loaded.retrieve(evidence.normalize_sentence_text(query))[0].node
    assert node.get_content(metadata_mode=MetadataMode.EMBED) == evidence.normalize_sentence_text(raw)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["text_normalization_version"] == evidence.SENTENCE_TEXT_NORMALIZATION_VERSION
    assert evidence.retrieve_pdf(
        "PAPER001", "ATTACH01", query, "Which conditions apply?",
    )["index_status"] == "reused"


# 防止中文夹带缩写时漏识别，以及短缩写被相似拼写或长词误命中。
# expected 只列字段与原始匹配文字；下面还会核对字符位置能切回原问题。
@pytest.mark.parametrize(("question", "short_form", "long_form", "expected"), [
    ("用MMS研究", "MMS", "magnetospheric multiscale", [("short_form", "MMS")]),
    ("用mms研究", "MMS", "magnetospheric multiscale", [("short_form", "mms")]),
    ("F-O-T-E", "FOTE", "first-order Taylor expansion", [("short_form", "F-O-T-E")]),
    ("F O T E", "FOTE", "first-order Taylor expansion", [("short_form", "F O T E")]),
    ("比较2D结果", "2-D", "two-dimensional", [("short_form", "2D")]),
    ("比较2-D结果", "2-D", "two-dimensional", [("short_form", "2-D")]),
    ("Kelvin‐Helmholtz不稳定性", "KH", "kelvin-helmholtz", [
        ("long_form", "Kelvin‐Helmholtz"),
    ]),
    ("kelvin helmholtz", "KH", "kelvin- helmholtz", [
        ("long_form", "kelvin helmholtz"),
    ]),
    ("MAGNETOSPHERIC MULTISCALE", "MMS", "magnetospheric multiscale", [
        ("long_form", "MAGNETOSPHERIC MULTISCALE"),
    ]),
    ("first order Taylor expansion", "FOTE", "first-order Taylor expansion", [
        ("long_form", "first order Taylor expansion"),
    ]),
    ("first-order Taylor expansion (FOTE)", "FOTE", "first-order Taylor expansion", [
        ("short_form", "FOTE"), ("long_form", "first-order Taylor expansion"),
    ]),
    ("MMS与mms", "MMS", "magnetospheric multiscale", [
        ("short_form", "MMS"), ("short_form", "mms"),
    ]),
    ("FOTE", "FTE", "flux transfer event", []),
    ("SOTE", "FOTE", "first-order Taylor expansion", []),
    ("FOT", "FOTE", "first-order Taylor expansion", []),
    ("KHI", "KH", "kelvin-helmholtz", []),
    ("DNS", "NS", "null structure", []),
    ("MMS_DATA", "MMS", "magnetospheric multiscale", []),
    ("magnetosphericmultiscale", "MMS", "magnetospheric multiscale", []),
    ("magnetosperic multiscale", "MMS", "magnetospheric multiscale", []),
    ("spacecraft", "SC", "space-craft", []),
    ("space-craft", "SC", "spacecraft", []),
    ("仅有中文问题", "MMS", "magnetospheric multiscale", []),
    ("", "MMS", "magnetospheric multiscale", []),
    ("some text", "", "", []),
])
def test_find_abstract_term_mentions(question, short_form, long_form, expected):
    """Match known spellings without guessing corrections or changing offsets."""
    result = glossary.find_abstract_term_mentions(question, short_form, long_form)
    assert [(item["matched_field"], item["matched_text"]) for item in result] == expected
    for item in result:
        assert question[item["start_char"]:item["end_char"]] == item["matched_text"]


# 保留上一版的大小写标记检查。
@pytest.mark.parametrize(("question", "short_form", "long_form", "expected"), [
    ("MMS", "MMS", "magnetospheric multiscale", True),
    ("mms", "MMS", "magnetospheric multiscale", False),
    ("M M S", "MMS", "magnetospheric multiscale", True),
    ("m-m-s", "MMS", "magnetospheric multiscale", False),
    ("Kelvin‐Helmholtz", "KH", "Kelvin-Helmholtz", True),
    ("kelvin helmholtz", "KH", "Kelvin-Helmholtz", False),
])
def test_abstract_term_case_exact(question, short_form, long_form, expected):
    """Report letter case without rejecting separator or case variants."""
    mentions = glossary.find_abstract_term_mentions(question, short_form, long_form)
    assert len(mentions) == 1
    assert mentions[0]["case_exact"] is expected


# 归一键只折叠允许的大小写和分隔符，不把不同缩写或全称的词边界抹掉。
@pytest.mark.parametrize(("short_form", "long_form", "expected"), [
    ("KH", "Kelvin- Helmholtz", ("kh", "kelvin helmholtz")),
    ("KH", "Kelvin‐Helmholtz", ("kh", "kelvin helmholtz")),
    ("KH", " Kelvin\tHelmholtz ", ("kh", "kelvin helmholtz")),
    ("m-m-s", "MULTISCALE MISSION", ("mms", "multiscale mission")),
    ("SC", "spacecraft", ("sc", "spacecraft")),
    ("SC", "space-craft", ("sc", "space craft")),
    ("FTE", "flux transfer event", ("fte", "flux transfer event")),
    ("FOTE", "first-order Taylor expansion", ("fote", "first order taylor expansion")),
])
def test_abstract_term_group_key(short_form, long_form, expected):
    """Fold formatting without merging word boundaries or different acronyms."""
    assert glossary.abstract_term_group_key(short_form, long_form) == expected


@pytest.fixture
def abstract_terms_memory(monkeypatch):
    """Supply SQLite snapshots without creating files or using Zotero."""
    # 每次查询取得独立内存快照，并禁止写入；不创建真实数据库文件。
    connect = sqlite3.connect
    database = connect(":memory:")
    database.execute("""
        CREATE TABLE abstract_terms (
            short_form TEXT, long_form TEXT, library TEXT, item_key TEXT,
            title TEXT, doi TEXT, abstract_sha256 TEXT, evidence TEXT,
            start_char INTEGER, end_char INTEGER
        )
    """)
    calls = []
    path = Path("/abstract-glossary-test.sqlite")

    def open_snapshot(database_uri, **kwargs):
        assert database_uri == path.as_uri() + "?mode=ro"
        assert kwargs == {"uri": True}
        calls.append(database_uri)
        snapshot = connect(":memory:")
        database.backup(snapshot)
        snapshot.execute("PRAGMA query_only=ON")
        return snapshot

    monkeypatch.setattr(glossary, "ABSTRACT_GLOSSARY_DB", SimpleNamespace(
        is_file=lambda: True, resolve=lambda: path,
    ))
    monkeypatch.setattr(glossary.sqlite3, "connect", open_snapshot)
    try:
        yield database, calls
    finally:
        database.close()


def insert_abstract_term(database, short_form, long_form, item_key):
    """Insert a synthetic source with internally consistent text and offsets."""
    # 证据、哈希和位置都依据各自原始写法生成，不能拿分组代表写法替代。
    text = long_form + " (" + short_form + ")"
    database.execute("INSERT INTO abstract_terms VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
        short_form, long_form, "0", item_key, "Paper " + item_key, "10.test/" + item_key,
        sha256(text.encode()).hexdigest(), text, 0, len(text),
    ))


def test_match_zotero_abstract_terms_preserves_meanings_and_sources(abstract_terms_memory):
    """Keep distinct meanings, cap only sources, and retain provenance."""
    database, calls = abstract_terms_memory
    for key, long_form in [
        ("P3", "magnetospheric multiscale"),
        ("P1", "magnetospheric multiscale"),
        ("P4", "multiscale mission"),
        ("P2", "magnetospheric multiscale"),
    ]:
        insert_abstract_term(database, "MMS", long_form, key)
    database.commit()
    question = "用mms研究"
    result = glossary.match_zotero_abstract_terms(question, sources_per_term=2)
    assert len(calls) == 1
    assert result["status"] == "matched"
    assert result["question"] == question
    assert result["source_field"] == "abstract"
    assert result["match_count"] == 2
    first, second = result["matches"]
    assert first["long_form"] == "magnetospheric multiscale"
    assert first["source_count"] == 3
    assert first["sources_truncated"] is True
    assert [source["item_key"] for source in first["sources"]] == ["P1", "P2"]
    assert second["long_form"] == "multiscale mission"
    assert second["source_count"] == 1
    assert second["sources_truncated"] is False
    for candidate in result["matches"]:
        mention = candidate["mentions"][0]
        assert mention["case_exact"] is False
        assert question[mention["start_char"]:mention["end_char"]] == "mms"
        for source in candidate["sources"]:
            text = source["long_form"] + " (" + source["short_form"] + ")"
            assert text[source["start_char"]:source["end_char"]] == source["evidence"]
            assert source["abstract_sha256"] == sha256(text.encode()).hexdigest()
            assert source["library"] == "0"
            assert source["title"] == "Paper " + source["item_key"]
            assert source["doi"] == "10.test/" + source["item_key"]


def test_match_zotero_abstract_terms_groups_formatting(abstract_terms_memory):
    """Merge formatting groups while retaining variants and deduplicating mentions."""
    database, _ = abstract_terms_memory
    pairs = [
        ("KH", "Kelvin- Helmholtz"),
        ("KH", "Kelvin-Helmholtz"),
        ("KH", "Kelvin‐Helmholtz"),
        ("MMS", "Magnetospheric Multiscale"),
        ("MMS", "Multiscale mission"),
        ("MMS", "multiscale mission"),
    ]
    for index, (short_form, long_form) in enumerate(pairs):
        insert_abstract_term(database, short_form, long_form, "P" + str(index))
    database.commit()
    result = glossary.match_zotero_abstract_terms("用MMS研究KH不稳定性")
    assert result["match_count"] == 3
    kh, mms, mission = result["matches"]
    assert kh["source_count"] == 3
    assert kh["sources_truncated"] is True
    assert {item["long_form"] for item in kh["variants"]} == {
        "Kelvin- Helmholtz", "Kelvin-Helmholtz", "Kelvin‐Helmholtz",
    }
    assert mms["long_form"] == "Magnetospheric Multiscale"
    assert mission["source_count"] == 2
    assert {item["long_form"] for item in mission["variants"]} == {
        "Multiscale mission", "multiscale mission",
    }
    for candidate in result["matches"]:
        assert len(candidate["mentions"]) == 1
        for source in candidate["sources"]:
            # 每条出处必须对应自己的原样全称，不能被顶层代表写法覆盖。
            text = source["long_form"] + " (" + source["short_form"] + ")"
            assert source["evidence"] == text
            assert source["end_char"] == len(text)
            assert source["abstract_sha256"] == sha256(text.encode()).hexdigest()


@pytest.mark.parametrize(("question", "expected"), [
    ("Multiscale mission", True),
    ("multiscale mission", True),
    ("MULTISCALE MISSION", False),
])
def test_match_zotero_abstract_terms_variant_case(abstract_terms_memory, question, expected):
    """Use any matching original variant for the deduplicated case flag."""
    database, _ = abstract_terms_memory
    insert_abstract_term(database, "MMS", "Multiscale mission", "P1")
    insert_abstract_term(database, "MMS", "multiscale mission", "P2")
    database.commit()
    result = glossary.match_zotero_abstract_terms(question)
    assert result["match_count"] == 1
    mentions = result["matches"][0]["mentions"]
    assert len(mentions) == 1
    assert mentions[0]["matched_field"] == "long_form"
    assert mentions[0]["case_exact"] is expected


def test_match_zotero_abstract_terms_keeps_word_boundaries(abstract_terms_memory):
    """Do not merge a single full-form word with two separated parts."""
    database, _ = abstract_terms_memory
    insert_abstract_term(database, "SC", "spacecraft", "P1")
    insert_abstract_term(database, "SC", "space-craft", "P2")
    database.commit()
    result = glossary.match_zotero_abstract_terms("SC")
    assert result["match_count"] == 2
    assert {item["long_form"] for item in result["matches"]} == {"spacecraft", "space-craft"}


@pytest.mark.parametrize(("question", "short_form"), [
    ("the chain of events in the tail", "CHAIN"),
    ("tide effect on ionosphere", "TIDE"),
    ("时间分辨率为 10 ns", "NS"),
    ("an ace in the hole", "ACE"),
    ("swan song", "SWAN"),
    ("sc potential", "SC"),
    ("pic simulation", "PIC"),
])
def test_match_zotero_abstract_terms_lowercase_candidates(
    abstract_terms_memory, question, short_form,
):
    """Keep lowercase candidates flagged without claiming their meanings."""
    database, _ = abstract_terms_memory
    insert_abstract_term(database, short_form, "Example long form", "P1")
    database.commit()
    result = glossary.match_zotero_abstract_terms(question)
    assert result["status"] == "matched"
    mention = result["matches"][0]["mentions"][0]
    assert mention["matched_field"] == "short_form"
    assert mention["case_exact"] is False


@pytest.mark.parametrize(("has_table", "has_terms"), [
    (True, False), (True, True), (False, False),
])
def test_match_zotero_abstract_terms_empty_or_missing_table(
    abstract_terms_memory, has_table, has_terms,
):
    """Distinguish an available glossary without matches from an absent table."""
    database, _ = abstract_terms_memory
    if has_terms:
        insert_abstract_term(database, "MMS", "magnetospheric multiscale", "P1")
        database.commit()
    if not has_table:
        database.execute("DROP TABLE abstract_terms")
        database.commit()
    result = glossary.match_zotero_abstract_terms("unmatched query")
    assert result["status"] == ("no_match" if has_table else "missing")
    assert result["reason"] == ("" if has_table else "table_missing")
    assert result["match_count"] == 0
    assert result["matches"] == []


def test_match_zotero_abstract_terms_missing_file(abstract_terms_memory, monkeypatch):
    """Return missing without opening or creating a database."""
    _, calls = abstract_terms_memory
    monkeypatch.setattr(glossary, "ABSTRACT_GLOSSARY_DB", SimpleNamespace(is_file=lambda: False))
    result = glossary.match_zotero_abstract_terms("MMS")
    assert result["status"] == "missing"
    assert result["reason"] == "database_missing"
    assert result["matches"] == []
    assert calls == []


def test_match_zotero_abstract_terms_schema_error(abstract_terms_memory):
    """Do not hide incompatible database schemas as an empty match."""
    database, _ = abstract_terms_memory
    database.execute("ALTER TABLE abstract_terms RENAME COLUMN evidence TO wrong_field")
    database.commit()
    with pytest.raises(sqlite3.OperationalError):
        glossary.match_zotero_abstract_terms("MMS")


def test_match_zotero_abstract_terms_invalid_source_limit(abstract_terms_memory):
    """Reject a source limit that cannot return any provenance."""
    _, calls = abstract_terms_memory
    with pytest.raises(ValueError):
        glossary.match_zotero_abstract_terms("MMS", sources_per_term=0)
    assert calls == []


def test_match_zotero_abstract_terms_reverse_lookup(abstract_terms_memory):
    """Return the abbreviation and provenance for a full-form mention."""
    database, _ = abstract_terms_memory
    insert_abstract_term(database, "MMS", "magnetospheric multiscale", "P1")
    database.commit()
    result = glossary.match_zotero_abstract_terms("解释Magnetospheric Multiscale任务")
    assert result["status"] == "matched"
    candidate = result["matches"][0]
    assert candidate["short_form"] == "MMS"
    assert candidate["sources"][0]["item_key"] == "P1"
    assert candidate["mentions"][0]["matched_field"] == "long_form"
    assert candidate["mentions"][0]["matched_text"] == "Magnetospheric Multiscale"


# 防的是查表名写错：术语表明明存在，按缩写查询却一直提示先建库。
def test_lookup_zotero_abstract_abbreviations_reads_saved_terms(abstract_terms_memory):
    """Read saved sources, and raise only when the glossary table is absent."""
    database, _ = abstract_terms_memory
    insert_abstract_term(database, "FOTE", "first-order Taylor expansion", "P1")
    database.commit()
    result = glossary.lookup_zotero_abstract_abbreviations(" fote ")
    assert result["short_form"] == "FOTE"
    assert result["match_count"] == 1
    assert result["matches"][0]["item_key"] == "P1"
    assert result["matches"][0]["long_form"] == "first-order Taylor expansion"
    database.execute("DROP TABLE abstract_terms")
    database.commit()
    with pytest.raises(glossary.ToolError):
        glossary.lookup_zotero_abstract_abbreviations("FOTE")
