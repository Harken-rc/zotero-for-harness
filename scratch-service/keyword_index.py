# 本文件负责第一级检索：在整个 Zotero 文库里按关键词找出可能相关的 PDF 附件。
# 索引保存在一个 SQLite 文件里，用 SQLite 自带的 FTS5 全文检索模块按 BM25 排序。
# 第二级检索（在选中的 PDF 里找可引用的原句）在 evidence.py。
import sqlite3
from typing import Any
from pathlib import Path
import re
from sources import CORPUS_DIR
import pymupdf
# resolve_pdf_attachment 向本机 Zotero 查询附件在磁盘上的路径。
from documents import resolve_pdf_attachment
# closing 保证数据库连接用完后一定关闭。
from contextlib import closing
# zot 是本机 Zotero 客户端；prepare_library_records 把原始条目整理成“论文 + PDF 附件”列表。
from library import prepare_library_records, zot
# ToolError 让错误信息以可读的形式返回给模型。
from mcp.server.mcpserver.exceptions import ToolError
import json



# 关键词索引数据库的位置：.runtime/zotero-rag/pdf_keyword_index.sqlite。
# CORPUS_DIR 是 .runtime/zotero-rag/corpus，.parent 取它的上一级目录。
PDF_KEYWORD_DB = CORPUS_DIR.parent / "pdf_keyword_index.sqlite"
# 打开关键词索引数据库，返回数据库连接。
# read_only=True 用于查询：以只读模式打开，文件不存在时直接报错，不会顺手建出空库。
# read_only=False 用于建库：先确保目录存在，文件不存在时新建。
# 参数列表里的 * 表示它后面的 read_only 只能写成 read_only=True 这样按名字传入。
def open_pdf_keyword_index(
    db_path: Path = PDF_KEYWORD_DB,
    *,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Open the on-disk PDF keyword index for building or querying."""
    if read_only:
        # SQLite 的只读模式要用 URI 写法（file:///路径?mode=ro），并在 connect 时加 uri=True。
        uri = db_path.resolve().as_uri() + "?mode=ro"
        return sqlite3.connect(uri, uri=True)
    # parents=True 会一并创建缺失的上级目录；exist_ok=True 表示目录已存在也不报错。
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)
# 建立关键词索引用到的三张表。IF NOT EXISTS 表示表已存在就跳过，所以重复调用是安全的。
def create_pdf_keyword_table(connection: sqlite3.Connection) -> None:
    """Create the document-level full-text index for PDF attachments."""
    # pdf_keywords：FTS5 全文检索表，每个 PDF 附件一行。
    # UNINDEXED 表示这一列只保存、不参与检索；标题、文件名、摘要、标签、正文都能被关键词命中。
    # porter 把英文词还原成词干（例如 nulls 和 null 视为同一个词），unicode61 按 Unicode 规则切词并忽略大小写。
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
    # pdf_keyword_state：记录每个附件上次建索引时的签名（文件状态和题录字段）以及正文来源。
    # 下次刷新时签名没变，就跳过这个附件，不再重新读取正文。这是增量更新的依据。
    connection.execute("""
        CREATE TABLE IF NOT EXISTS pdf_keyword_state(
        item_key TEXT NOT NULL,
        attachment_key TEXT NOT NULL,
        signature TEXT NOT NULL,
        text_source TEXT NOT NULL,
        PRIMARY KEY (item_key, attachment_key)
        )
    """)
    # pdf_keyword_scope：记录每篇论文所属的 Zotero 分类和标签（各存成一个 JSON 列表），用于限定检索范围。
    connection.execute("""
        CREATE TABLE IF NOT EXISTS pdf_keyword_scope(
            item_key TEXT PRIMARY KEY NOT NULL,
            collection_keys TEXT NOT NULL,
            tags TEXT NOT NULL)
        """)
# 把一个 PDF 附件写入全文检索表。paper 是 prepare_library_records() 整理出的一篇论文，body 是这份 PDF 的正文。
# 这里只写入、不提交；提交或回滚由调用它的建库函数统一负责。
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
        # 下面这组值按顺序对应 SQL 里的 7 个问号。用问号传值，标题里的引号等字符不会破坏 SQL 语句。
        (
            paper["item_key"],
            attachment_key,
            paper["title"],
            filename,
            paper["abstract"],
            # 标签列表用空格连成一个字符串，每个标签里的词都能被检索到。
            " ".join(paper["tags"]),
            body,
        ),
    )

# 读取 Zotero 为这个 PDF 生成的全文缓存 .zotero-ft-cache（Zotero 自己从 PDF 提取的纯文本）。
# 缓存可用就返回缓存文本，不可用就返回空字符串，调用方再改为自己解析 PDF。
def read_zotero_cached_text(pdf_path: Path, attachment_key: str) -> str:
    """Read the local Zotero text cache if it is at least as recent as the PDF."""
    # Zotero 把附件存在 storage/<附件 Key>/ 目录下，全文缓存也在这个目录里。
    # PDF 不在这样的目录里（例如链接到别处的文件）时，就没有对应的缓存。
    if pdf_path.parent.name != attachment_key:
        return ""
    cache_path = pdf_path.parent / ".zotero-ft-cache"
    try:
        # 缓存比 PDF 旧，说明 PDF 换过而 Zotero 还没重新提取，旧缓存不能用。
        # st_mtime_ns 是文件最后修改时间，单位为纳秒。
        if cache_path.stat().st_mtime_ns < pdf_path.stat().st_mtime_ns:
            return ""
        return cache_path.read_text(encoding="utf-8")
    # 缓存文件不存在时，同样返回空字符串。
    except FileNotFoundError:
        return ""
# 为一个附件生成签名：一段描述它当前状态的 JSON 字符串。
# 签名包括 PDF 和可用缓存的文件状态、PyMuPDF 版本，以及标题、摘要、标签。
# 其中任何一项变化，签名就不同，刷新时才会重新索引这个附件。
def pdf_keyword_signature(
        paper: dict[str, Any],
        attachment_key: str,
        pdf_path: Path,
) -> str:
    """Describe the files and metadata used by one PDF index entry."""
    # stat() 只读取文件的元信息（大小、修改时间等），不读取文件内容，所以很快。
    pdf_stat = pdf_path.stat()
    file_stats = [pdf_stat]
    # 只有缓存可用（存在且不比 PDF 旧）时，才把它的状态记入签名，判断条件和 read_zotero_cached_text() 一致。
    if pdf_path.parent.name == attachment_key:
        cache_path = pdf_path.parent / ".zotero-ft-cache"
        try:
            cache_stat = cache_path.stat()
        except FileNotFoundError:
            cache_stat = None
        if cache_stat is not None and cache_stat.st_mtime_ns >= pdf_stat.st_mtime_ns:
            file_stats.append(cache_stat)
    # 生成签名字符串。ensure_ascii=False 让中文标题按原文保存，不转成 \u 编码。
    return json.dumps({
        "version": 1,
        "pymupdf": pymupdf.VersionBind,
        "path": str(pdf_path),
        "files": [
            # 设备号、inode（文件在磁盘上的编号）、大小、修改时间、状态变更时间。
            # 文件被替换或改写时，这几项至少有一项会变化。
            [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            for stat in file_stats
        ],
        "title": paper["title"],
        "abstract": paper["abstract"],
        "tags": " ".join(paper["tags"]),
    }, ensure_ascii=False)
# 取得一个附件的正文并写入索引，返回正文来源：
# zotero_cache（用了 Zotero 缓存）、pdf（自己从 PDF 提取）、metadata_only（取不到正文，只有题录）。
# signature 是调用方在读取正文之前算好的签名。
def index_pdf_attachment(
        connection: sqlite3.Connection,
        paper: dict[str, Any],
        attachment_key: str,
        pdf_path: Path,
        signature: str,
) -> str:
    """Index one PDF attachment and report the source of its text."""

    # 优先用 Zotero 的全文缓存，省去重新解析 PDF。
    body = read_zotero_cached_text(pdf_path, attachment_key)
    text_source = "zotero_cache"
    # 缓存不可用或为空时，才打开 PDF 自己提取文字。
    if not body.strip():
        with pymupdf.open(pdf_path) as pdf:
            # 加密的 PDF（needs_pass 为真）无法提取文字，跳过，正文保持为空。
            if not pdf.needs_pass:
                # 逐页取纯文本。检查通过后，page_text 才能加入字符串列表。
                page_texts: list[str] = []
                for page in pdf:
                    page_text = page.get_text("text")
                    if not isinstance(page_text, str):
                        raise TypeError("PDF 页面必须是字符串")
                    page_texts.append(page_text)
                # 用换行连接各页，供附件级关键词索引使用。
                body = "\n".join(page_texts)
        # 提取到文字记为 pdf；否则记为 metadata_only，这个附件只能靠标题、摘要、标签被检索到。
        text_source = "pdf" if body.strip() else "metadata_only"
    # 再算一次签名，和开始时的比较。不一致说明读取正文期间 PDF 或缓存被改动了，
    # 写入的正文可能和签名对不上，所以报错，让整个建库事务回滚。
    if pdf_keyword_signature(paper, attachment_key, pdf_path) != signature:
        raise ValueError("构建索引期间 PDF 或 Zotero 文本缓存发生变化")
    # 正文写入全文检索表。
    insert_pdf_keyword_record(
        connection, paper, attachment_key, pdf_path.name, body
    )
    # 同时在状态表记下签名和正文来源，下次刷新时据此判断能否跳过。
    connection.execute(
        """
        INSERT INTO pdf_keyword_state
            (item_key, attachment_key, signature, text_source)
        VALUES(?, ?, ?, ?)
        """,
        (paper["item_key"], attachment_key, signature, text_source),
    )
    return text_source
    
# 在已打开的索引里按关键词检索，返回按相关度排好序的候选附件列表。
# query：普通关键词；phrases：要按完整短语匹配的全称；item_keys：只在这些论文里找，None 表示不限。
# top_k：最多返回几条。
def search_pdf_keywords(
        connection: sqlite3.Connection,
        query: str,
        top_k: int = 5,
        item_keys: list[str] | None = None,
        phrases: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return ranked PDF candidates for a keyword query."""
    if top_k < 1:
        raise ValueError("top_k 必须大于等于1")
    # 将普通查询拆成独立关键词，每个词都是一个匹配条件。
    # 正则 [^\W_]+ 匹配连续的字母或数字（\W 是“非字母数字”，再把下划线也排除）；casefold() 统一成小写。
    terms = re.findall(r"[^\W_]+", query.casefold())
    # 每个词加上双引号，FTS5 就不会把 AND、OR、NOT 这类词当成运算符。
    clauses = [f'"{term}"' for term in terms]
    # 将全称拆成词，再把整组词包在同一对引号里。
    # FTS5 会按顺序匹配连续的词，例如 "first order taylor expansion"。
    for phrase in phrases or []:
        words = re.findall(r"[^\W_]+", phrase.casefold())
        if words:
            clauses.append('"'+" ".join(words)+'"')
    # 查询里没有任何可用的词（例如只有标点）时，直接返回空列表。
    if not clauses:
        return []
    # 去掉重复条件。任一关键词或任一完整短语命中即可进入候选。
    # dict.fromkeys 在去重的同时保留原来的顺序。
    match_query = " OR ".join(dict.fromkeys(clauses))
    # 限定论文范围时，把 Key 列表转成 JSON 字符串，交给 SQL 里的 json_each 逐个展开比较。
    item_keys_json = json.dumps(item_keys) if item_keys is not None else None
    # MATCH 做全文匹配；bm25() 的值越小越相关，取负号后变成越大越相关，再从高到低排序。
    # (? IS NULL OR ...)：没有限定范围时条件恒为真；限定时只保留 Key 在列表里的论文。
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
    # 正文预览只在 body 列里找命中位置，避免预览显示的是标题或摘要里的匹配。
    body_query = f"body:({match_query})"
    matches = []
    # 为每个候选取一段正文预览，方便模型判断要不要打开这篇 PDF。
    for row_id, item_key, attachment_key, title, filename, score in rows:
        # snippet() 截取命中词附近约 18 个词；6 是 body 列的序号（从 0 数起）；'..' 标出被截断的位置。
        # 只在标题或摘要命中、正文里没有命中时，fetchone() 返回 None。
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
            # 把换行和多余空白压成单个空格，最多保留 240 个字符，控制返回给模型的长度。
            "body_preview": " ".join(preview[0].split())[:240] if preview else "",
        })
    return matches

# 从全文检索表和状态表中删除一个附件。附件被删除，或内容变化需要重建时调用。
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

# 建立或增量刷新整个文库的关键词索引，返回各项计数。
# 所有写入都在同一个事务里：中途任何一步出错，数据库回到刷新前的状态，旧索引仍然可用。
def build_pdf_keyword_index(
        db_path: Path = PDF_KEYWORD_DB,
) -> dict[str, int]:
    """Refresh the pdf keyword index in a single transaction."""
    # closing(...) 保证用完后关闭连接；后面的 connection 作为上下文管理器，正常结束时提交事务，出错时回滚。
    with closing(open_pdf_keyword_index(db_path)) as connection, connection:
        # BEGIN IMMEDIATE 立即取得写锁，避免刷新期间有其他进程同时写入。
        connection.execute("BEGIN IMMEDIATE")
        # 记下数据库里已有哪些表，用来区分首次建库和后续刷新。
        tables = {
            name for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
            )
        }
        # 读取 Zotero 全部条目。zot.items(limit=100) 只取第一页，everything() 会自动翻页取完。
        records = zot.everything(zot.items(limit = 100))
        papers = prepare_library_records(records)
        # Zotero 一条记录都没返回、而且之前从没建过索引时报错，避免建出一个空索引。
        if not papers and "pdf_keywords" not in tables:
            raise ValueError("Zotero 没有返回可用的文库记录")
        create_pdf_keyword_table(connection)
        # 旧版本的索引没有状态表，无法判断哪些附件可以复用，所以清空正文表、全部重建。
        if "pdf_keyword_state" not in tables:
            connection.execute("DELETE FROM pdf_keywords")
        # 读出上一次建库时每个附件的签名和正文来源，键是 (论文 Key, 附件 Key)。
        previous = {
            (item_key, attachment_key): (signature, text_source)
            for item_key, attachment_key, signature, text_source in connection.execute(
                "SELECT item_key, attachment_key, signature, text_source FROM pdf_keyword_state"
            )
        }
        # 返回给 Harness 的统计：文库规模、正文来源分布，以及复用、更新、移除的附件数。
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
        # 逐篇论文、逐个 PDF 附件处理。
        for paper in papers:
            for attachment_key in paper["attachment_keys"]:
                key = (paper["item_key"], attachment_key)
                # 向 Zotero 查询附件在本机的文件路径；下划线 _ 表示返回的第一项（来源信息）这里用不到。
                # *key 把元组拆成两个参数，等同于 resolve_pdf_attachment(论文 Key, 附件 Key)。
                _, pdf_path = resolve_pdf_attachment(*key)
                signature = pdf_keyword_signature(paper, attachment_key, pdf_path)
                # pop 取出并删除这一项：循环结束后 previous 里剩下的，就是文库里已经不存在的附件。
                saved = previous.pop(key, None)
                # 签名没变，直接复用已有索引，只累计计数。
                if saved is not None and saved[0] == signature:
                    counts[saved[1]] += 1
                    counts["reused"] += 1
                    continue
                # 签名变了，先删掉旧记录，再重新索引。
                if saved is not None:
                    remove_pdf_keyword_record(connection, *key)
                source = index_pdf_attachment(
                    connection, paper, attachment_key, pdf_path, signature
                )
                counts[source] += 1
                counts["updated"] += 1
        # 这些附件已从 Zotero 删除，把它们移出索引。
        for key in previous:
            remove_pdf_keyword_record(connection, *key)
            counts["removed"] += 1
        # 更新每篇论文的分类和标签。ON CONFLICT ... DO UPDATE：论文已存在就更新，不存在就插入；
        # 后面的 WHERE 让内容没变的行保持不动。只记录带 PDF 附件的论文。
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
                    # 先去重再排序，同样的分类集合总是生成同样的 JSON 字符串。
                    json.dumps(sorted(set(paper["collection_keys"])), ensure_ascii=False),
                    json.dumps(sorted(set(paper["tags"])), ensure_ascii = False),
                )
                for paper in papers
                if paper["attachment_keys"]
            ),
        )
        # 状态表里已经没有附件的论文，也从范围表中删除。
        connection.execute("""
            DELETE FROM pdf_keyword_scope
            WHERE item_key NOT IN (SELECT item_key FROM pdf_keyword_state)
        """)
    return counts
# 注册给 Harness 的建库工具，没有参数，使用默认的索引路径。
# 由用户在 Harness 里明确要求时调用；日常提问只查询已有索引，不重建。
def build_zotero_pdf_index() -> dict[str, int]:
    """Build or refresh the full Zotero PDF keyword index on explicit user request."""
    return build_pdf_keyword_index()
# 注册给 Harness 的第一级检索工具：在已建好的索引里找候选 PDF。
# 可以按论文 Key、Zotero 分类、标签限定范围，几个条件同时给出时取交集。
# 返回的只是候选附件和正文预览；可引用的原句要再用 retrieve_pdf 去取。
def search_zotero_pdf_index(
        query: str,
        top_k: int = 5,
        item_keys: list[str] | None = None,
        collection_key: str | None = None,
        tag: str | None = None,
        phrases: list[str] | None = None,
        ) -> dict[str, object]:
    """Find candidate PDFs in the saved keyword index. Use retrieve_pdf for citations.

    Combine all supplied filters. collection_key matches direct collection membership. tag matches the full Zotero tag. An empty item_keys list matches nothing.
    Pass confirmed long forms in phrases to match them as complete phrases.
    """
    # 索引文件不存在时，提示先建库。
    if not PDF_KEYWORD_DB.is_file():
        raise ToolError("请先调用build_zotero_pdf_index建立PDF关键词索引")
    # 只读打开，查询不会改动索引。
    with closing(open_pdf_keyword_index(read_only=True)) as connection:
        # 开启读事务，让下面几次查询看到的是同一版索引。
        connection.execute("BEGIN")
        tables = {
            name for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if "pdf_keywords" not in tables:
            raise ToolError("请先调用build_zotero_pdf_index建立PDF关键词索引")
        # 默认只按调用方给的论文 Key 限定（None 表示不限）。
        scoped_item_keys = item_keys
        # 给了分类或标签时，先从范围表查出符合条件的论文 Key。
        if collection_key is not None or tag is not None:
            if "pdf_keyword_scope" not in tables:
                raise ToolError("请先调用build_zotero_pdf_index 刷新分类和标签索引")
            # :collection_key 这类写法是按名字传值的占位符，对应下面字典里的同名键。
            # json_each() 把 JSON 列表展开成多行，再用 IN 判断给定的分类或标签是否在其中。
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
        # 用筛出的论文范围和全称短语执行全文检索。
        matches = search_pdf_keywords(connection, query, top_k, item_keys=scoped_item_keys, phrases=phrases)
    # scope 原样记录调用方给的筛选条件，方便从工具回执核对这次实际查了什么范围。
    return {
        "source_kind": "pdf_keyword_candidates",
        "scope": {"item_keys": item_keys, "collection_key": collection_key, "tag": tag},
        "query": query,
        # 记录这次传入的全称，便于从工具回执核对查询条件。
        "phrases": phrases or [],
        "match_count": len(matches),
        "matches": matches,
    }
