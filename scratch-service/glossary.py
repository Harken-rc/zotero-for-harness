# 本文件建立和查询摘要缩写术语库：从论文摘要里提取“全称 (缩写)”，连同出处一起保存，
# 供检索时把缩写扩展成全称。
import re 
from typing import TypedDict
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from library import prepare_library_records, read_abstract, zot
# 术语库还没构建时，通过 MCP 返回可读的工具错误。
from mcp.server.mcpserver.exceptions import ToolError
from sources import CORPUS_DIR
# 把术语库放在项目的运行数据目录，和 PDF 关键词索引使用不同的数据库文件。
ABSTRACT_GLOSSARY_DB = CORPUS_DIR.parent / "abstract_glossary.sqlite"

class AbstractAbbreviation(TypedDict):
    # TypedDict 描述一条结果字典有哪些字段、每个字段是什么类型。
    long_form: str # 摘要里实际出现的英文全称。
    short_form: str # 括号里实际出现的缩写。
    evidence: str # 从摘要逐字截取的「全称（缩写）」片段。
    start_char: int # 原文片段的起始下标，从 0 开始。
    end_char: int # 原文片段的结束下标，不包含这个位置的字符。


def extract_abstract_abbreviation(abstract: str) -> list[AbstractAbbreviation]:
    """Extract explicit long form (abbreviation) pairs from an abstract."""
     # 一段摘要可能有多个缩写，所以用列表保存结果。
    results: list[AbstractAbbreviation] = []

    # 先找像缩写的括号内容，例如 (FOTE)、(MMS) 或 (2-D)。
    # 圆括号内允许有空格。捕获组只取缩写本身，不带括号和空格。
    for match in re.finditer(r"\(\s*([A-Z0-9][A-Z0-9-]{1,9})\s*\)", abstract):
        short_form = match.group(1)
        # 至少要有一个大写字母，避免把 (123) 当成缩写。
        if not short_form.isupper():
            continue
        # 匹配时忽略缩写中的连字符和字母大小写。
        # 例如 2-D 用 2d 去匹配，结果里仍保存原文写法 2-D。
        symbols = short_form.replace("-", "").casefold()
        # 只取括号左边、最近一个分隔符之后的文本。
        # 例如上一句有 "axial field"，下一句单独出现 (AF)，
        # 这条规则会阻止函数跨过句号把它们配成一对。
        prefix = re.split(r"[.!?;:()\n]", abstract[:match.start()])[-1]
        # 从最靠近左括号的位置往前找。
        # 对 FOTE，依次找 E、T、O、F，最后用 F 的位置确定全称从哪里开始。
        position = len(prefix) - 1
        for index in range(len(symbols) - 1, -1, -1):
            while position >= 0:
                # 当前字符在文本开头，或前一个字符不是字母或数字，
                # 就把当前位置视为一个词的开头。
                word_start = position == 0 or not prefix[position - 1].isalnum()

                # 缩写的第一个字符必须落在词首。
                # 其余字符可以出现在词中间，也可以出现在词首。
                if prefix[position].casefold() == symbols[index] and (index > 0 or word_start):
                    break
                position -= 1
                # 某个缩写字符找不到时，放弃当前括号，继续检查下一个。
            if position < 0:
                break
            # 当前字符已经用过，从它左边开始找下一个，避免重复用同一个位置。
            position -= 1
        else:
            # 这里的 else 属于 for。只有上面的 for 没有因 break 提前退出，
            # 也就是缩写的所有字符都匹配到了，才会执行这里。
            # 此时 position 已经退到全称起点左边一格，所以要加 1。
            long_form = prefix[position + 1:].rstrip()
            # 限制全称的长度，避免为了凑齐字母，把过长的前文牵进来。
            # 同时排除像 "MMS (MMS)" 这样把缩写自身当成全称的情况。
            max_words = min(len(symbols) + 5, 2* len(symbols))
            if len(long_form) <= len(short_form) or len(long_form.split()) > max_words:
                continue
            # position 是 prefix 内的位置。先算出 prefix 在摘要中从哪里开始，
            # 再加上全称在 prefix 里的偏移，得到摘要中的实际起点。
            start = match.start() - len(prefix) + position + 1
            end = match.end()
            # 直接从原始摘要切出证据，保留原来的拼写、括号和空格。
            # Python 的切片包含 start，但不包含 end。
            results.append({
                "long_form": long_form,
                "short_form": short_form,
                "evidence": abstract[start:end],
                "start_char": start,
                "end_char": end,
            })
    return results


def extract_zotero_abstract_abbreviations(item_key: str) -> dict[str, object]:
    """Return explicit abbrevition candidates and their Zotero source."""
    # 通过论文 Key 读取这篇论文的摘要、标题和 DOI。
    source = read_abstract(item_key)
    abstract = source["abstract"]
    # 把缺失的摘要当作空文本。其他类型的数据需要明确报错。
    if abstract is None:
        abstract = ""
    if not isinstance(abstract, str):
        raise TypeError("zotero摘要必须是字符串")
    # 摘要原样传入，这样候选的字符下标才能对回 Zotero 保存的文本。
    terms = extract_abstract_abbreviation(abstract)
    # 这批候选来自同一篇论文，所以论文身份统一放在外层。
    # has_abstract 可以区分「没有摘要」和「有摘要但没找到候选」。
    return {
        "source_kind": "zotero_abstract_terms",
        "library": source["library"],
        "item_key": source["item_key"],
        "title": source["title"],
        "doi": source["doi"],
        "source_field": "abstract",
        "has_abstract": bool(abstract.strip()),
        "term_count": len(terms),
        "terms": terms,
    }

def build_abstract_glossary(db_path: Path = ABSTRACT_GLOSSARY_DB) -> dict[str, int]:
    """Rebuild the abstract abbreviation glossary in one transaction."""

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as connection, connection:
        # 先取得写事务。清理旧候选和写入新候选都在这个事务内。
        # 中途报错时，SQLite 会撤回本次修改，上一版术语库仍可用。
        connection.execute("BEGIN IMMEDIATE")
        papers = prepare_library_records(zot.everything(zot.items(limit = 100)))
        counts = {
            "papers": len(papers),
            "papers_with_abstract": 0,
            "papers_with_terms": 0,
            "term_count": 0,
        }

        # 为每次术语出现保存来源。主键由文库、论文 Key 和字符范围组成，
        # 因此多个全称都叫 NS 时，各自的来源仍能保留下来。
        connection.execute("""
            CREATE TABLE IF NOT EXISTS abstract_terms(
                library TEXT NOT NULL,
                item_key TEXT NOT NULL,
                title TEXT NOT NULL,
                doi TEXT NOT NULL,
                abstract_sha256 TEXT NOT NULL,
                short_form TEXT NOT NULL,
                long_form TEXT NOT NULL,
                evidence TEXT NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                PRIMARY KEY (library, item_key, start_char, end_char)
            )
        """)
        # 每次显式构建时，用当前题录重新生成候选。
        connection.execute("DELETE FROM abstract_terms")
        for paper in papers:
            # 跳过缺失或纯空白的摘要。有内容的摘要原样传入，
            # 这样提取函数返回的下标就能对回 Zotero 保存的原文。
            abstract = paper["abstract"]
            if abstract is None:
                continue
            if not isinstance(abstract, str):
                raise TypeError(f"Zotero 条目 {paper['item_key']}的摘要必须是字符串")
            if not abstract.strip():
                continue
            counts["papers_with_abstract"] += 1
            # 提取当前论文摘要中的缩写候选。没有候选时直接处理下一篇。
            terms = extract_abstract_abbreviation(abstract)
            if not terms: 
                continue
            # 摘要哈希标记这些下标对应的文本版本。
            # 同一个论文 Key 的摘要改过后，可以据此识别来源变化。
            abstract_sha256 = sha256(abstract.encode("utf-8")).hexdigest()

            connection.executemany(
                """
                INSERT INTO abstract_terms (
                    library, item_key, title, doi, abstract_sha256,
                    short_form, long_form, evidence, start_char, end_char
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        paper["library"], paper["item_key"], paper["title"], paper["doi"] or "",
                        abstract_sha256, term["short_form"], term["long_form"],
                        term["evidence"], term["start_char"], term["end_char"],
                    )
                    for term in terms
                ),
            )
            counts["papers_with_terms"] += 1
            counts["term_count"] += len(terms)
    return counts

def build_zotero_abstract_glossary() -> dict[str, int]:
    """Build the glossary from the current Zotero library."""
    # Harness 只触发构建。数据库位置由项目内部的默认路径决定。
    return build_abstract_glossary()

# 注册给 Harness 的查询工具：按缩写查全称和出处。同一缩写有多个全称时，每条保留自己的出处。
def lookup_zotero_abstract_abbreviations(
        short_form: str,
        top_k: int = 20,
) -> dict[str, object]:
    """Look up an exact abbreviation and its saved Zotero abstract sources."""

    # 输入 " fote " 时，去掉首尾空格并转成 "FOTE"，与提取函数保存的缩写格式对齐。
    abbreviation = short_form.strip().upper()
    if not abbreviation:
        raise ValueError("缩写不能为空")
    if top_k < 1:
        raise ValueError("top_k 必须大于等于1")

    # 用只读模式打开已经构建的术语库。
    if not ABSTRACT_GLOSSARY_DB.is_file():
        raise ToolError("请先调用build_zotero_abstract_glossary 构建术语库")
    uri = ABSTRACT_GLOSSARY_DB.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        # sqlite3.Row 让查询结果带有列名，方便后面转成字典。
        # 开启读事务，让总数和候选列表都来自同一版术语库。
        connection  .row_factory = sqlite3.Row
        connection.execute("BEGIN")
        # 数据库文件可能已经创建，但首次构建失败时，术语表仍可能缺失。
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'abstract_terms'"
        ).fetchone() is None:
            raise ToolError("请先调用build_zotero_abstract_glossary构建术语库")
        # 先统计全部命中。即使 top_k 只要求返回一条，总数也能反映全部来源。
        match_count = connection.execute(
            "SELECT count(*) FROM abstract_terms WHERE short_form = ?",
            (abbreviation,),
        ).fetchone()[0]

        # 用等号匹配完整缩写，避免查 NS 时也返回 DNS。
        # 先按全称排序，再按论文和原文位置排序，让同一查询的顺序稳定。
        matches = [
            dict(row) for row in connection.execute(
                """
                SELECT library, item_key, title, doi, abstract_sha256, short_form, long_form, evidence, start_char, end_char
                FROM abstract_terms
                WHERE short_form = ?
                ORDER BY long_form COLLATE NOCASE, library, item_key, start_char, end_char
                LIMIT?
                """,
                (abbreviation, top_k),
            )
        ]
    return {
        "source_kind": "zotero_abstract_terms",
        "source_field": "abstract",
        "short_form": abbreviation,
        "match_count": match_count,
        "matches": matches,
    }