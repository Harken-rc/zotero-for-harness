from math import isfinite
from re import fullmatch
from typing import Any
# pyzotero：读取 Zotero 文库的 Python 库。
from pyzotero import Zotero
# TextNode 是一条可检索记录，NodeWithScore 是带得分的检索结果，BaseNode 是它们共同的基类。
from llama_index.core.schema import BaseNode, TextNode, NodeWithScore
# BM25Retriever：关键词检索器，这里用于题录检索。
from llama_index.retrievers.bm25 import BM25Retriever


# 连接正在运行的本机 Zotero。
# "0" 和 "user" 表示本机个人文库。
zot = Zotero("0", "user", local=True)



def read_abstract(item_key: str) -> dict[str,object]:
    """读取本机 Zotero 个人文库中一个论文条目的标题、DOI、原始摘要和标签。摘要为空表示未保存摘要，标签原样返回。"""
    # item_key 是 DSH 调用工具时传入的论文 Key。
    paper = zot.item(item_key)
    # data 保存标题、摘要等条目字段。
    data = paper["data"]
    # 附件、笔记和批注都有自己的 Key。
    # 这里要求传入论文条目的 Key。
    if data["itemType"] in ("attachment", "note", "annotation"):
        raise ValueError("请传入论文条目的 Key。")
    # 返回字典，保留论文身份和 Zotero 保存的原始摘要。
    # get 的第二个参数表示字段缺失时返回空字符串。
    return {
        "library": "0",
        "item_key": paper["key"],
        "title": data.get("title", ""),
        "doi": data.get("DOI", ""),
        "abstract": data.get("abstractNote", ""),
        # 保留 Zotero 返回的完整标签记录。
        # 字段缺失时返回空列表。
        "tags": data.get("tags", []),
    }



# 把 Zotero 返回的原始条目整理成论文列表，每篇论文附带它的 PDF 附件 Key。
# 书目条目（期刊论文等）和没有父条目的独立 PDF 各算一篇；笔记、批注和非 PDF 附件跳过。
# 返回的字段供关键词索引、术语库和题录检索共用。
def prepare_library_records(
        records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """将原始条目整理为书目或独立PDF记录，并关联子PDF。"""
    # 以论文 Key 为键，方便第二遍把子附件挂到对应论文下。
    papers: dict[str,dict[str, Any]] = {}
    # 第一遍：建立书目和独立PDF记录。
    for record in records:
        data = record["data"]
        item_type = data["itemType"]
        if item_type in ("note", "annotation"):
            continue
        # 附件只保留没有父条目的独立 PDF；挂在论文下面的 PDF 在第二遍处理。
        if item_type == "attachment":
            if data.get("contentType") != "application/pdf" or data.get("parentItem"):
                continue
        key = record["key"]
        # record_kind 区分书目条目和独立 PDF；独立 PDF 的附件就是它自己。
        papers[key] = {
            "library": "0",
            "item_key": key,
            "record_kind": "standalone_pdf" if item_type =="attachment" else "bibliographic",
            "item_type": item_type,
            "title": data.get("title") or "",
            "filename": data.get("filename") or "",
            "doi": data.get("DOI", ""),
            "abstract": data.get("abstractNote", ""),
            # Zotero 的标签是字典列表，这里只取标签文字。
            "tags": [tag["tag"] for tag in data.get("tags", [])],
            "collection_keys": data.get("collections", []),
            "attachment_keys": [key] if item_type == "attachment" else [],
        }
    # 第二遍：将子PDF挂到父书目下面。
    for record in records:
        data = record["data"]
        if data["itemType"] != "attachment" or data.get("contentType") != "application/pdf":
            continue
        parent_key = data.get("parentItem")
        if not parent_key:
            continue
        # 找不到父条目说明读到的文库数据不完整，直接报错，避免 PDF 被悄悄漏掉。
        if parent_key not in papers:
            raise ValueError(f"PDF的附件的父书目未读取到：{parent_key}")
        papers[parent_key]["attachment_keys"].append(record["key"])
    return list(papers.values())


def list_items(limit: int = 5) -> dict[str, object]:
    """列出本机 Zotero 个人文库最近修改的顶层条目，最多返回 limit 条。"""
    # limit 默认是 5，调用工具时可以传入其他正整数。
    if limit<1:
        raise ValueError("limit必须是整数")
    # top 读取顶层条目。
    # dateModified 表示按最近修改时间排序，desc 表示从新到旧。
    records = zot.top(
        limit = limit,
        sort = "dateModified",
        direction = "desc",
    )
    items = []
    # 从每个条目中取出选择论文所需的信息。
    for record in records:
        data = record["data"]
        items.append({
            "item_key": record["key"],
            "item_type": data["itemType"],
            "title": data.get("title", ""),
            # 判断摘要字段是否包含非空白内容。 
            "has_abstract": bool(data.get("abstractNote", "").strip()),
            "date_modified": data.get("dateModified",""),
        })
    return {
        "library": "0",
        "requested_limit": limit,
        "items": items,
    }


def list_pdf__attachments(item_key: str) ->dict[str,object]:
    """列出本机 Zotero 论文条目中记录为 application/pdf 的子附件。"""
    source = read_abstract(item_key)
    # children 读取这篇论文的子条目。
    # limit=None 让本机 API 返回这篇论文的全部子条目。
    children = zot.children(item_key,limit = None)
    pdf_attachments = []
    for child in children:
        data = child["data"]
        # 根据 Zotero 记录的条目类型和文件类型筛选 PDF。
        if (
            data["itemType"] == "attachment"
            and data.get("contentType") == "application/pdf"
        ):
            pdf_attachments.append({
                "attachments_key": child["key"],
                "title": data.get("title", ""),
                "filename": data.get("filename",""),
                "link_mode": data.get("linkMode",""),
            })
    return {
        "library": source["library"],
        "item_key": source["item_key"],
        "title": source["title"],
        "pdf_attachments": pdf_attachments,
    }


# 注册给 Harness 的题录检索工具：在全库的标题、摘要和标签里查找论文。
# 查询是完整 DOI 时按 DOI 精确匹配；否则临时建 BM25 索引排序。
# 每次调用都会读取全库题录，主题类问题应先用 search_zotero_pdf_index。
def search_library_metadata(query: str, top_k: int = 5) -> dict[str,object]:
    """Search Zotero titles, abstracts, and tags for bibliographic lookup.

    For topic questions or PDF text discovery, call search_zotero_pdf_index first.
    Use this tool for bibliographic questions or to locate a known paper that
    the saved PDF index did not find. Returns titles, DOIs, and PDF attachment keys.
    """
    query_for_search = query.strip()
    if not query_for_search:
        raise ValueError("检索词不能为空")
    if top_k < 1:
        raise ValueError("top_k必须大于等于1")
    # 去掉 https://doi.org/ 前缀并统一小写，再判断是不是 DOI（10.数字/后缀 的格式）。
    doi_query = query_for_search.casefold().removeprefix("https://doi.org/")
    is_doi_query = fullmatch(r"10\.\d+/\S+", doi_query) is not None
    # 读取全库条目并整理成论文列表。
    records = zot.everything(zot.items(limit=100))
    papers = prepare_library_records(records)
    nodes: list[BaseNode] = []
    # 每篇论文生成一条检索记录。
    for paper in papers:
        # DOI 查询只保留 DOI 完全一致的论文。
        if is_doi_query and paper["doi"].strip().casefold() != doi_query:
            continue
        # 每个书目或独立PDF建立一条检索记录。
        text = "\n".join([
            paper["title"] or paper["filename"],
            paper["abstract"],
            " ".join(paper["tags"]),
        ]).strip()
        # 标题、摘要、标签全为空的论文无法检索，跳过。
        if not text:
            continue
        # 命中后返回给模型的论文信息，其中的 PDF 附件 Key 供后续 retrieve_pdf 使用。
        metadata = {
            "library": paper["library"],
            "item_key": paper["item_key"],
            "record_kind": paper["record_kind"],
            "item_type": paper["item_type"],
            "title": paper["title"],
            "doi": paper["doi"],
            "attachment_keys": paper["attachment_keys"],
        }
        nodes.append(TextNode(
            id_ = paper["item_key"],
            text = text,
            metadata = metadata,
            excluded_embed_metadata_keys = list(metadata),
        ))
    # DOI 查询不需要排序，命中的每篇都给 1 分。
    if is_doi_query:
        results = [NodeWithScore(node=node, score=1.0) for node in nodes[:top_k]]
    # 普通查询：用这次整理出的记录临时建 BM25 索引并检索。
    else:
        if not nodes:
            raise ValueError("文库中没有可检索的标题、摘要或标签")
        retriever = BM25Retriever.from_defaults(
            nodes = nodes,
            similarity_top_k = min(top_k, len(nodes)),
            language = "en",
        )
        results = retriever.retrieve(query_for_search)
    # 只保留得分大于 0 的结果，即至少有一个关键词命中。
    matches = []
    for result in results:
        if result.score is None:
            raise ValueError("BM25未返回分数")
        score = float(result.score)
        if not isfinite(score):
            raise ValueError("BM25分数必须是有限数值")
        if score <= 0:
            continue
        matches.append({
            "rank": len(matches) + 1,
            "score": score,
            "text": result.node.get_content(),
            "metadata": result.node.metadata,
        })
    return {
        "source_kind": "zotero_metadata",
        "query": query,
        "record_count": len(papers),
        "indexed_count": len(nodes),
        "match_count": len(matches),
        "matches": matches,
    }
