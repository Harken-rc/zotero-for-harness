from math import isfinite
from re import fullmatch
from typing import Any
from pyzotero import Zotero
from llama_index.core.schema import BaseNode, TextNode, NodeWithScore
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



def prepare_library_records(
        records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """将原始条目整理为书目或独立PDF记录，并关联子PDF。"""
    papers: dict[str,dict[str, Any]] = {}
    # 第一遍：建立书目和独立PDF记录。
    for record in records:
        data = record["data"]
        item_type = data["itemType"]
        if item_type in ("note", "annotation"):
            continue
        if item_type == "attachment":
            if data.get("contentType") != "application/pdf" or data.get("parentItem"):
                continue
        key = record["key"]
        papers[key] = {
            "library": "0",
            "item_key": key,
            "record_kind": "standalone_pdf" if item_type =="attachment" else "bibliographic",
            "item_type": item_type,
            "title": data.get("title") or "",
            "filename": data.get("filename") or "",
            "doi": data.get("DOI", ""),
            "abstract": data.get("abstractNote", ""),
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
    doi_query = query_for_search.casefold().removeprefix("https://doi.org/")
    is_doi_query = fullmatch(r"10\.\d+/\S+", doi_query) is not None
    records = zot.everything(zot.items(limit=100))
    papers = prepare_library_records(records)
    nodes: list[BaseNode] = []
    for paper in papers:
        if is_doi_query and paper["doi"].strip().casefold() != doi_query:
            continue
        # 每个书目或独立PDF建立一条检索记录。
        text = "\n".join([
            paper["title"] or paper["filename"],
            paper["abstract"],
            " ".join(paper["tags"]),
        ]).strip()
        if not text:
            continue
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
    if is_doi_query:
        results = [NodeWithScore(node=node, score=1.0) for node in nodes[:top_k]]
    else:
        if not nodes:
            raise ValueError("文库中没有可检索的标题、摘要或标签")
        retriever = BM25Retriever.from_defaults(
            nodes = nodes,
            similarity_top_k = min(top_k, len(nodes)),
            language = "en",
        )
        results = retriever.retrieve(query_for_search)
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
