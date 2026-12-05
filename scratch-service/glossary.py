import re 
from typing import TypedDict
from library import read_abstract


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
