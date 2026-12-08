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
# 问题匹配与候选分组共用分隔符规则，避免两处规则不一致。
# r"..." 是原始字符串：反斜杠原样交给正则，\s 是空白，\u00ad 是软连字符，
# \u2010、\u2011 是两种 Unicode 连字符，\u2013 是短破折号，方括号末尾的 - 是普通连字符。
ABSTRACT_TERM_SEPARATOR = r"[\s\u00ad\u2010\u2011\u2013-]"

class AbstractAbbreviation(TypedDict):
    # TypedDict 描述一条结果字典有哪些字段、每个字段是什么类型。
    long_form: str # 摘要里实际出现的英文全称。
    short_form: str # 括号里实际出现的缩写。
    evidence: str # 从摘要逐字截取的「全称（缩写）」片段。
    start_char: int # 原文片段的起始下标，从 0 开始。
    end_char: int # 原文片段的结束下标，不包含这个位置的字符。


# 问题里匹配到的一处术语写法：哪个字段、原文怎么写、在问题里的位置。
class AbstractTermMention(TypedDict):
    # 匹配的是库中的缩写字段还是全称字段。
    matched_field: str
    # 用户问题中的原始写法，不改大小写、空白或连字符。
    matched_text: str
    # 只比较字母大小写，忽略本来就允许的空白和连字符差异。
    # False 只表示写法不同，不能当成错误或置信度。
    case_exact: bool
    # 原问题中的字符范围，包含 start_char，不包含 end_char。
    start_char: int
    end_char: int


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

# 接收一条记录的缩写和全称，返回 (缩写键, 全称键) 元组，用来判断两条记录是否只差排版。
def abstract_term_group_key(short_form: str, long_form: str) -> tuple[str, str]:
    """Group ASCII case and separator variants without joining full-form words."""
    # 与问题匹配共用分隔符规则，避免查询能认作变体、分组却认作不同术语。
    # re.sub(规则, 替换内容, 原文) 替换所有命中处；+ 表示连续几个分隔符算作一处。
    # 缩写里的分隔符直接删掉，所以 M-M-S、M M S 和 MMS 得到同一个键。
    short_key = re.sub(ABSTRACT_TERM_SEPARATOR + "+", "", short_form)
    # 全称里的分隔符统一换成一个空格，strip() 去掉首尾空白。
    long_key = re.sub(ABSTRACT_TERM_SEPARATOR + "+", " ", long_form).strip()
    # find_abstract_term_mentions 只忽略 ASCII 大小写，这里保持相同范围。
    # 不用 NFKC 或广泛的 Unicode 折叠改写科学符号。
    # str.maketrans 生成逐字对照表：第一个字符串的每个字母换成第二个字符串同一位置的字母。
    # 不用 lower()，因为 lower() 也会改希腊字母等非 ASCII 字符，与匹配规则不一致。
    lowercase = str.maketrans(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz",
    )
    # 全称保留词间边界，所以 spacecraft 与 space-craft 的键仍然不同。
    # translate 按对照表逐字替换，表里没有的字符保持原样。
    return short_key.translate(lowercase), long_key.translate(lowercase)


# 在用户问题里找某一条术语记录的出现位置，只认已知写法，不猜拼写纠正。
def find_abstract_term_mentions(
        question: str,
        short_form: str,
        long_form: str,
) -> list[AbstractTermMention]:
    """Find exact term mentions with case and separator variants."""
    results: list[AbstractTermMention] = []
    # 只把空白、软连字符和几种常见的印刷连字符视为分隔写法。
    # 不删除其他标点，不做编辑距离匹配，也不改动用户问题。
    separator = ABSTRACT_TERM_SEPARATOR
    for field, term in (("short_form", short_form), ("long_form", long_form)):
        # re.split 按一个或多个分隔符切开术语；列表推导式里的 if part 去掉切出来的空字符串。
        parts = [part for part in re.split(separator + "+", term.strip()) if part]
        if not parts:
            continue
        if field == "short_form":
            # 缩写必须保留全部字母、数字及其顺序，只允许中间有分隔符。
            # FOTE、fote、F-O-T-E 和 F O T E 可以成为同一缩写的候选；
            # FTE、SOTE 和 FOTE 则绝不会因相似而互相匹配。
            symbols = "".join(parts)
            # re.escape 让字母、数字按字面匹配；"*" 表示两个字符之间可以有零个或多个分隔符。
            body = (separator + "*").join(re.escape(symbol) for symbol in symbols)
        else:
            # 全称按词匹配：词间可用空格或连字符，但不能直接把词粘起来。
            # kelvin-helmholtz、kelvin- helmholtz 和 kelvin‐helmholtz 都可匹配。
            # spacecraft 与 space-craft 不在这里自动合并，由来源记录和模型判断。
            body = (separator + "+").join(re.escape(part) for part in parts)
        # 英文字母、数字和下划线划定边界，避免 NS 命中 DNS、KH 命中 KHI。
        # 中文不属于这些边界字符，因此“用MMS研究”仍能识别出 MMS。
        # ASCII 限定忽略大小写的范围，不顺带改写其他 Unicode 字母。
        # (?<!...) 要求前面不是这些字符，(?!...) 要求后面不是这些字符，两者都不占用字符。
        pattern = r"(?<![A-Za-z0-9_])" + body + r"(?![A-Za-z0-9_])"
        # finditer 逐个返回所有匹配；| 把两个匹配选项组合起来同时生效。
        for match in re.finditer(pattern, question, flags=re.IGNORECASE | re.ASCII):
            # 保存问题中的原始写法和字符位置，供后续回执追溯。
            # 这里只说明“哪段文字匹配了哪个字段”，不代表已确认专业含义。
            results.append({
                "matched_field": field,
                "matched_text": match.group(),
                # re.fullmatch 要求整段文字都符合规则；这里没有 IGNORECASE，大小写也一致才算命中。
                # 命中时返回 Match 对象，否则返回 None；is not None 把结果变成 True 或 False。
                "case_exact": re.fullmatch(body, match.group(), flags=re.ASCII) is not None,
                "start_char": match.start(),
                "end_char": match.end(),
            })
    return results


# 接收用户问题和每组最多展示几条出处，返回带状态的字典：
# matched 有候选，no_match 术语库可用但没有命中，missing 缺少数据库文件或术语表。
def match_zotero_abstract_terms(
        question: str,
        sources_per_term: int = 2,
) -> dict[str, object]:
    """Find glossary candidates, grouping only case and separator variants.

    Return matched, no_match, or missing. Limit sources per group, not meanings.
    A case flag is true if at least one saved variant matches the letter case.
    """
    if sources_per_term < 1:
        raise ValueError("sources_per_term 必须大于等于 1")
    # 缺库是可回退的状态，不在问答中顺手建库。
    # 保留原问题，供插件记录这批候选对应哪次输入。
    # dict[str, object] 表示键是字符串、值可以是任何类型。
    result: dict[str, object] = {
        "source_kind": "zotero_abstract_terms",
        "source_field": "abstract",
        "question": question,
        "status": "missing",
        "reason": "database_missing",
        "match_count": 0,
        "matches": [],
    }
    # 文件不存在时直接返回上面的 missing 结果；下面的 lookup 函数在这里报错，用途不同。
    if not ABSTRACT_GLOSSARY_DB.is_file():
        return result
    uri = ABSTRACT_GLOSSARY_DB.resolve().as_uri() + "?mode=ro"
    # 一次只读事务读取同一版术语库，不访问 Zotero，也不打开 PDF。
    # groups 的键是归一键元组，值是属于这一组的所有数据库行。
    groups: dict[tuple[str, str], list[sqlite3.Row]] = {}
    # 只读打开、Row 行格式、BEGIN 读事务和查表是否存在，写法都与下面的 lookup 函数相同。
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN")
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'abstract_terms'"
        ).fetchone() is None:
            # 表不存在时只改 reason，status 仍是 missing；return 会先经过 with 关闭连接。
            result["reason"] = "table_missing"
            return result
        # 三引号字符串可以跨多行；ORDER BY 固定顺序，保证每次分组和代表写法都一样。
        for row in connection.execute("""
            SELECT short_form, long_form, library, item_key, title, doi,
                   abstract_sha256, evidence, start_char, end_char
            FROM abstract_terms
            ORDER BY short_form, long_form, library, item_key, start_char, end_char
        """):
            # 归一键只负责分组；原始写法、摘要证据、哈希和位置都不改。
            key = abstract_term_group_key(row["short_form"], row["long_form"])
            # setdefault：键不存在时先放入空列表并返回它，存在时返回已有列表；append 再把这一行加进去。
            groups.setdefault(key, []).append(row)
    matches: list[dict[str, object]] = []
    # values() 只取字典的值，也就是每一组的行列表。
    for sources in groups.values():
        variants: list[dict[str, str]] = []
        # 同一种写法可能出自多篇论文；seen 记录已处理的 (缩写, 全称)，每种写法只匹配一次。
        seen: set[tuple[str, str]] = set()
        # mentions 的键是 (字段, 起点, 终点)，几种写法命中问题里同一位置时只保留一条。
        mentions: dict[tuple[str, int, int], AbstractTermMention] = {}
        for source in sources:
            pair = (source["short_form"], source["long_form"])
            if pair in seen:
                continue
            seen.add(pair)
            variants.append({"short_form": pair[0], "long_form": pair[1]})
            # 逐个原始变体匹配，不能拿归一键代替原文判断大小写。
            # *pair 把元组拆成两个参数，相当于传入 pair[0] 和 pair[1]。
            for mention in find_abstract_term_mentions(question, *pair):
                position = (
                    mention["matched_field"], mention["start_char"], mention["end_char"],
                )
                # get 查不到时返回 None，不会像 mentions[position] 那样报 KeyError。
                previous = mentions.get(position)
                if previous is None:
                    mentions[position] = mention
                elif mention["case_exact"]:
                    # 同一位置只返回一次；任一原始变体大小写一致就标为 True。
                    previous["case_exact"] = True
        # 这一组的所有写法都没出现在问题里，就不放进结果；空字典视为假。
        if not mentions:
            continue
        # 顶层保留排序后的第一种原始写法，便于兼容调用方；不是模型选义结果。
        # variants 列出全部原始写法，出处中也保留各自对应的缩写和全称。
        matches.append({
            "short_form": variants[0]["short_form"],
            "long_form": variants[0]["long_form"],
            "variants": variants,
            # sorted 按 key 返回的元组排序：先比起点，再比终点，最后比字段名。
            # lambda item: (...) 是只有一个表达式的匿名函数，item 是每一条 mention。
            "mentions": sorted(mentions.values(), key=lambda item: (
                item["start_char"], item["end_char"], item["matched_field"],
            )),
            "source_count": len(sources),
            "sources_truncated": len(sources) > sources_per_term,
            # sources[:n] 取前 n 条；dict(source) 把 sqlite3.Row 转成普通字典，才能作为 JSON 返回。
            "sources": [dict(source) for source in sources[:sources_per_term]],
        })
    # 只限制每组展示的出处数，不用全局 top_k 丢掉其他候选含义。
    # 数据库损坏或字段不兼容仍然抛错，不能伪装成 no_match。
    # update 用关键字参数一次改写多个键，没写到的键保持原值。
    # A if 条件 else B：条件成立取 A，否则取 B；matches 为空列表时取 no_match。
    result.update(
        status="matched" if matches else "no_match",
        reason="",
        match_count=len(matches),
        matches=matches,
    )
    return result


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