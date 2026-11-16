# 从官方 MCP SDK 导入创建服务的类。
from mcp.server import MCPServer
from pyzotero import Zotero
from importlib.resources import files
import nltk.data
from nltk.tokenize.punkt import PunktSentenceTokenizer, load_punkt_params
# PyMuPDF 负责打开 PDF 并提取页面文字。
import pymupdf
# Path 用于读取本机文件。
from pathlib import Path
# urlsplit 拆解地址，unquote 还原中文、空格等编码。
from urllib.parse import urlsplit, unquote
# Document 把文字与来源信息放在一起。
from llama_index.core import Document
# SentenceSplitter 优先按句子边界，把长文字切成较小的片段。
from llama_index.core.node_parser import SentenceSplitter
# BaseNode 用于类型标注，TextNode 用于保存待检索片段。
from llama_index.core.schema import BaseNode, TextNode
# BM25Retriever 为片段建立关键词索引，并按相关分数排序。
from llama_index.retrievers.bm25 import BM25Retriever
# 检查评分是否为正常的有限数值，排除 NaN 和无穷大。
from math import isfinite
# Literal 限定允许传入的字符串，MCP 会据此校验参数。
from typing import Literal
# 为每次扩展生成独立的会话编号。
from uuid import uuid4






# 使用当前环境中 LlamaIndex 已附带的英文分句数据。
nltk_cache = str(files("llama_index.core") / "_static" / "nltk_cache")
nltk.data.path.append(nltk_cache)
# 加载英文分句参数。
punkt_model = nltk.data.find(
    "tokenizers/punkt_tab/english/",
    paths=[nltk_cache],
)
parameters = load_punkt_params(punkt_model)
# 将常见缩写作为分句规则的一部分。
parameters.abbrev_types.update({"e.g", "i.e"})
# 创建分句器。
sentence_tokenizer = PunktSentenceTokenizer(parameters)
# 创建 MCP 服务，服务名称为 zotero-rag。
mcp = MCPServer("zotero-rag")
# 连接正在运行的本机 Zotero。
# "0" 和 "user" 表示本机个人文库。
zot = Zotero("0","user",local=True)
# 字典保存在当前 Python 进程的内存中。
# session_id 是键，对应的值保存本次扩展状态。
# 重启服务后清空，不写入磁盘。
expansion_session = {}
# 装饰器将下面的函数注册为 MCP 工具，供 DSH 发现和调用。
@mcp.tool()

def health() -> str:
    # health 没有输入参数，-> str 表示返回值是字符串。
    # 下面的文档字符串会作为工具说明提供给模型。
    """检查python MCP服务是否能够正常响应"""
    return "Python MCP 服务连接成功"
@mcp.tool()
# def read_abstract(item_key: str) -> dict[str, str]:
    # """读取本机 Zotero 个人文库中一个论文条目的标题、DOI 和原始摘要。摘要为空表示该条目未保存摘要。"""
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
@mcp.tool()
def validate_term(
    item_key: str,
    english: str,
    evidence: str,
) -> dict[str, object]:
    """忽略大小写检查术语和证据的匹配关系，并返回原始摘要。"""
    # 复用已有函数，从 Zotero 重新读取当前摘要。
    source = read_abstract(item_key)
    abstract = source["abstract"]
     # 检查摘要字段的类型。
    if not isinstance(abstract, str):
        raise ValueError("zotero 摘要字段应为字符串。")
    # bool 将结果转换为 True 或 False。
    # strip 去掉首尾空白，用于识别空字符串和全空白输入。
    english_nonempty = bool(english.strip())
    evidence_nonempty = bool(evidence.strip())
    english_for_match = english.casefold()
    abstract_for_match = abstract.casefold()
    evidence_for_match = evidence.casefold()
    # in 检查左侧字符串是否逐字出现在右侧字符串中。
    # 实际匹配使用原始文本，包括原始连字符。
    checks = {
        "english_in_abstract": english_nonempty and english_for_match in abstract_for_match,
        "evidence_in_abstract": evidence_nonempty and evidence_for_match in abstract_for_match,
        "english_in_evidence": english_nonempty and english_for_match in evidence_for_match,

    }
    return{
        "library": source["library"],
        "item_key": source["item_key"],
        # source_field 表示来源字段，与候选术语 JSON 对齐。
        "source_file": "abstractNote",
        "english": english,
        "abstract":abstract,
        "checks": checks,
        # 三项检查全部为 True 时，整体匹配通过。
        "text_match_passed": all(checks.values()),

    }
@mcp.tool()
def search_abstract(item_key: str, query: str) -> dict[str, object]:
    """按字面短语忽略大小写检索摘要，返回命中原句及原始字符位置。"""
    # 整理检索词，创建用于匹配的大小写归一化副本。
    query_for_match = query.strip().casefold()
    if not query_for_match:
        raise ValueError("检索词不能为空。")
    # 复用已有工具，取得 Zotero 保存的原始摘要。
    source = read_abstract(item_key)
    abstract = source["abstract"]
    if not isinstance(abstract, str):
        raise ValueError("zotero摘要应为字符串")
    matches = []
    # 分句器给出每句话在原始摘要中的起止位置。
    for start, end in sentence_tokenizer.span_tokenize(abstract):
        # 按原始位置截取句子，取得原文。
        sentence = abstract[start:end]
        # 比较时忽略大小写。
        if query_for_match in sentence.casefold():
            matches.append({
                # 返回从原始摘要中截取的句子。
                "text": sentence,
                # 字符位置从 0 开始，包含 start，不包含 end。
                "start_char": start,
                "end_char": end,
            })
    return{
        "library": source["library"],
        "item_key": source["item_key"],
        "source_field": "abstractNote",
        "query": query,
        "matches": matches,
    }
@mcp.tool()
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

@mcp.tool()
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
@mcp.tool()
def read_pdf_page(
    item_key: str,
    attachment_key: str,
    pdf_page: int = 1,
) -> dict[str, object]:
    """读取论文的本机 PDF 附件指定页，pdf_page 从 1 开始。"""
    if pdf_page < 1:
        raise ValueError("PDF页序必须从1开始")
    # 读取论文信息和附件信息。
    source = read_abstract(item_key)
    attachment = zot.item(attachment_key)
    data = attachment["data"]
    # 确认传入的 Key 对应 PDF 附件。
    if (
        data.get("itemType") !="attachment"
        or data.get("contentType") != "application/pdf"
    ):
        raise ValueError("传入的key必须是pdf附件")
    # 确认附件属于这篇论文，保证来源关联正确
    if data.get("parentItem") != source["item_key"]:
        raise ValueError("该附件不属于该论文")
    # 使用已有客户端，向本机 Zotero 查询附件位置。
    client = zot.client
    if client is None:
        raise RuntimeError("Zotero客户端尚未启动")
    response = client.get(
        f"{zot.endpoint}/users/0/items/{attachment_key}/file",
        # 不自动跟随跳转，由我们读取返回的本机文件地址。
        follow_redirects=False,
    )
    # 这里预期收到 302，文件地址放在 Location 响应头中。
    if response.status_code != 302:
        raise ValueError(f"Zotero未返回本机附件地址，HTTP{response.status_code}")
    file_url = urlsplit(response.headers["Location"])
    # 只接受本机文件地址。
    if file_url.scheme != "file" or file_url.netloc not in ("","localhost"):
        raise ValueError("Zotero返回的不是本机地址")  
    # 解码路径后读取现有文件，content 仍然是二进制字节。
    # read_bytes() 不会修改 PDF
    content = Path(unquote(file_url.path)).read_bytes()
    if not isinstance(content,bytes):
        raise ValueError("PDF附件应为二进制")
    # 从内存中的字节打开 PDF。
    # with 会在这个代码块结束后关闭文档。
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("该PDF需要密码")
        text = document[pdf_page-1].get_text("text")
        page_count = document.page_count
        if pdf_page > page_count:
            raise ValueError(f"该PDF共{page_count}页，请选择有效页序")
        # 对外页序从 1 开始，Python 索引从 0 开始。
        text = document[pdf_page-1].get_text("text")
        if not isinstance(text, str):
            raise ValueError("PDF页面文字应为字符串")
    # 将这一页拆成句子，并保存每句在页面原文中的位置。
    sentences = []
    # span_tokenize 返回每个句子的开始、结束字符位置。
    # enumerate 从 1 开始给句子编号。
    for number, (start, end) in enumerate(
        sentence_tokenizer.span_tokenize(text), start=1
    ):
        sentences.append({
            "sentence_number": number,
            # 从原文切取，保留原始大小写、标点和内部换行。
            # 字符范围是 [start, end)，包含开始位置，不包含结束位置。
            "text": text[start:end],
            "start_char": start,
            "end_char": end,
        })
    return {
        "library": source["library"],
        "item_key": source["item_key"],
        "title": source["title"],
        "attachment_key":attachment["key"],
        "pdf_page":pdf_page,
        "page_count":page_count,
        # 标记这一页是否提取到了非空白文字。
        "has_text":bool(text.strip()),
        "text":text,
        "sentences": sentences,
    }
@mcp.tool()
def chunk_pdf_page(
    item_key: str,
    attachment_key: str,
    pdf_page: int = 1,
) -> dict[str, object]:
    """将本机 PDF 的指定页切成带来源信息的文字片段。"""
    # 复用刚刚验证成功的函数，取得这一页的文字与来源。
    source = read_pdf_page(item_key,attachment_key,pdf_page)
    text = source["text"]
    if not isinstance(text, str):
        raise ValueError("PDF页面文字必须是字符串")
    chunks = []
    # 空白页没有可以检索的内容，直接保留空列表。
    if text.strip():
        document = Document(
            # text 是页面正文。
            text = text,
            # metadata 是来源信息，会传给切分后的每个片段。
            metadata = {
                "library": source["library"],
                "item_key": source["item_key"],
                "attachment_key": source["attachment_key"],
                "pdf_page": source["pdf_page"],
            }
        )
        splitter = SentenceSplitter(
            # 每块的 token 预算，包含来源元数据占用的部分。
            # token 是模型的分词单位，不等于字符数或单词数。
            chunk_size = 512,
            # 相邻块允许保留部分重复内容，减少边界处的上下文丢失。
            # 64 是重叠预算，并不保证每次恰好重叠 64 个 token。
            chunk_overlap=64,
        )
        # Document 是整页，Node 是切分得到的小片段。
        # 方括号表示传入一个只包含这页文档的列表。
        nodes = splitter.get_nodes_from_documents([document])
        # 将框架的 Node 转成可以由 MCP 返回的普通字典。
        for number, node in enumerate(nodes, start = 1):
            # 这是当前页内的片段序号，从 1 开始。
            chunks.append({
                "chunk_number": number,
                "text":node.get_content(),
                "metadata": node.metadata, 
            })
    return {
        "library": source["library"],
        "item_key": source["item_key"],
        "title": source["title"],
        "attachment_key": source["attachment_key"],
        "pdf_page": source["pdf_page"],
        "page_count": source["page_count"],
        "chunk_count": len(chunks),
        "chunks": chunks,
                             
    }
@mcp.tool()
def search_pdf_page(
    item_key: str,
    attachment_key: str,
    query: str,
    pdf_page: int =1,
) -> dict[str, object]:
    """用 BM25 在指定 PDF 页的片段中检索英文关键词。"""
    # 去掉查询两端的空白，拒绝空查询。
    query_for_search = query.strip()
    if not query_for_search:
        raise ValueError("检索词不能为空")
    # 复用上一轮的分块函数。
    source = chunk_pdf_page(item_key,attachment_key,pdf_page)
    chunks = source["chunks"]
    if not isinstance(chunks, list):
        raise ValueError("分块结果应为列表")
    matches = []
    # 空白页没有片段，直接返回空的 matches。
    if chunks:
        nodes: list[BaseNode] = []
    for chunk in chunks:
        # ** 把原字典里的键值对展开到新字典中。
        # 保留来源，并加上当前页内的片段序号。
        metadata = {
            **chunk["metadata"],
            "chunk_number": chunk["chunk_number"],
        }
        # 将普通字典还原成检索器使用的 TextNode。
        nodes.append(TextNode(
            text = chunk["text"],
            metadata = metadata,
            # 来源信息保留，但不参与检索打分。
            excluded_embed_metadata_keys = list(metadata),
        ))
    # 在内存中建立临时索引，本次调用结束后不保存到磁盘。
    retriever = BM25Retriever.from_defaults(
        nodes = nodes,
        # 最多返回 3 块，片段不足 3 块时按实际数量取。
        similarity_top_k = min(3, len(nodes)),
        language="en",
    )
    # retrieve 返回按分数从高到低排列的结果
    for result in retriever.retrieve(query_for_search):
        # 没有关键词匹配的片段可能得到 0 分，跳过它们。
        if result.score is None or result.score <=0:
            continue
        matches.append({
            "rank": len(matches) +1,
            "score": result.score,
            "text": result.node.get_content(),
            "metadata": result.node.metadata,
        })
    return {
        "library": source["library"],
        "item_key": source["item_key"],
        "title": source["title"],
        "attachment_key": source["attachment_key"],
        "pdf_page": source["pdf_page"],
        "page_count": source["page_count"],
        "query": query,
        "matches": matches,
    }
def accept_expansion(
        initial_score: float,
        previous_score: float,
        candidate_score: float,
) -> bool:
    """判断候选上下文是否满足双重 5% 约束。"""
    scores = (initial_score, previous_score, candidate_score)
    if not all(isfinite(score) for score in scores):
        raise ValueError("评分必须是有限数值")
    if initial_score <= 0 or previous_score <=0 or candidate_score < 0:
        raise ValueError("初始评分和上次评分必须为正，候选评分不能为负")
    if candidate_score <= previous_score *0.95:
        return False
    if candidate_score <= initial_score*0.95:
        return False
    return True
@mcp.tool()
def prepare_sentence_windows(
    item_key: str,
    attachment_key: str,
    query: str,
    sentence_number: int,
    pdf_page: int=1,
) ->dict[str, object]:
    """准备起始句，以及分别加入前一句、后一句的候选窗口。"""
    if not query.strip():
        raise ValueError("问题不能为空")
    source = read_pdf_page(item_key,attachment_key,pdf_page)
    text = source["text"]
    sentences = source["sentences"]
    if not isinstance(text, str) or not isinstance(sentences, list):
        raise TypeError("页面文字或句子列表类型不正确")
    if sentence_number < 1 or sentence_number > len(sentences):
        raise ValueError(f"请选择1到{len(sentences)}之间的有效句子编号")
    index = sentence_number -1
    ranges = [
        ("seed", index, index),
        ("previous", index-1, index),
        ("next", index, index+1),
    ]
    windows = []
    for kind, first, last in ranges:
        if first < 0 or last >= len(sentences):
            continue
        start = sentences[first]["start_char"]
        end = sentences[last]["end_char"]
        if not 0 <= start < end <= len(text):
            raise ValueError(f"窗口 {kind} 的字符位置异常：start={start}, end={end}")
        windows.append({
            "kind": kind,
            "start_sentence": first + 1,
            "end_sentence": last+1,
            "start_char":start,
            "end_char": end,
            "text": text[start:end],
        })
    return{
    "library": source["library"],
    "item_key": source["item_key"],
    "attachment_key": source["attachment_key"],
    "pdf_page": source["pdf_page"],
    "query": query,
    "windows": windows,
    }
@mcp.tool()
def evaluate_expansion(
    kind: Literal["previous","next"],
    initial_score: float,
    previous_score: float,
    candidate_score: float,
    topic_relation: Literal["related", "unrelated","unclear"],
    added_value: Literal["necessary", # 补全必要信息
                         "helpful", # 提供有用补充。
                         "redundant", # 纯重复，没有新增帮助。
                         "unrelated", # 无关。
                         "unclear", # 暂时无法明确判断。
                    ],
) -> dict[str,object]:
    """根据模型评分与主题关系，判断是否接受一次候选扩展。"""
    # 复用已经测试通过的双重 5% 约束。
    # 非法评分在调试阶段仍然报错。
    score_passed = accept_expansion(initial_score,previous_score,candidate_score)
    # 明确无关则拒绝。
    # 无法明确判断主题时，允许继续由评分规则判断。
    topic_allowed = topic_relation != "unrelated"
    # 明确为纯重复时，不接受扩展。
    non_redundant = added_value != "redundant"
    # 新增内容不能是纯重复，也不能明确与回答问题无关。
    value_allowed = added_value not in ("redundant", "unrelated")
    # and 表示两项都通过才接受。
    accepted= score_passed and topic_allowed and value_allowed
    return {
        "kind": kind,
        "initial_score": initial_score,
        "previous_score": previous_score,
        "candidate_score": candidate_score,
        "topic_relation": topic_relation,
        # 分开返回两个判断，便于看出拒绝原因。
        "score_passed": score_passed,
        "topic_allowed": topic_allowed,
        "added_value": added_value,
        "non_redundant": non_redundant,
        "value_allowed": value_allowed,
        "accepted": accepted,
        
    }
@mcp.tool()
def start_expansion_session(
    item_key: str,
    attachment_key: str,
    query: str,
    sentence_number: int,
    pdf_page: int =1,
) -> dict[str, object]:
    """保存本页原文和起始句，创建等待初始评分的扩展会话。"""
    if not query.strip():
        raise ValueError("问题不能为空")
    source = read_pdf_page(item_key, attachment_key, pdf_page)
    text = source["text"]
    sentences = source["sentences"]
    if not isinstance(text, str) or not isinstance(sentences, list):
        raise TypeError("页面文字或句子列表的类型不正确")
    if sentence_number <1 or sentence_number > len(sentences):
        raise ValueError(f"请选择 1 到 {len(sentences)} 之间的有效句子编号。")
    sentence = sentences[sentence_number-1]
    start = sentence["start_char"]
    end = sentence["end_char"]
    if not 0<= start <end <= len(text):
        raise ValueError("起始句的字符位置异常")
    # 每个会话有独立编号，后续通过它找到已保存的状态。
    session_id = uuid4().hex
    expansion_session[session_id] = {
        # 保存本次读取的原文，后续窗口从这份原文切取。
        "source": source,
        "query": query,
        "seed_sentence": sentence_number,
        # 当前窗口最初只有起始句。
        "start_sentence": sentence_number,
        "end_sentence": sentence_number,
        # None 表示尚未收到模型评分，不代表 0 分。
        "initial_score": None,
        "previous_score": None,
        # 后续记录哪些方向已经停止扩展。
        "stopped_directions": [],
        # 后续用版本号识别评分对应的是哪一轮窗口。
        "revision": 0,
        "steps_taken": 0,
        "max_steps": 4
    }
    return {
        "session_id": session_id,
        "revision": 0,
        # 本会话已处理的候选提交次数。
        "steps_taken": 0,
        # 本轮测试最多处理 4 次，不代表最佳窗口长度。
        "max_steps": 4,
        "status": "awaiting_seed_score",
        "item_key": source["item_key"],
        "attachment_key": source["attachment_key"],
        "pdf_page": source["pdf_page"],
        "query": query,
        "seed":{
            "sentence_number": sentence_number,
            "start_char": start,
            "end_char": end,
            "text": text[start:end],
        }
    }
@mcp.tool()
def submit_seed_score(
    session_id: str,
    seed_score: float,
    expected_revision: int =0,

) -> dict[str,object]:
    """保存初始评分，禁止覆盖已保存的初始评分。"""
    session = expansion_session.get(session_id)
    # 防止把旧版本窗口的评分提交到新状态。
    if session is None:
        raise ValueError("会话不存在，请重新创建会话")
    # 防止把旧版本窗口的评分提交到新状态。
    if expected_revision != session["revision"]:
        raise ValueError("会话版本不一致，请使用当前版本")
    # 初始分数一旦保存，后续扩展不能改动它。
    if session["initial_score"] is not None:
        raise ValueError("会话已有评分，不能覆盖")
    # 调试阶段遇到非法评分立即报错。
    if not isfinite(seed_score) or not 0 < seed_score <=1:
        raise ValueError("初始评分必须大于0、不超过1的有限数值")
    # 当前窗口只有起始句，所以两个分数最初相同。
    session["initial_score"] = seed_score
    session["previous_score"] = seed_score
    # 状态发生变化，版本号增加。
    session["revision"] += 1
    return {
        "session_id": session_id,
        "revision": session["revision"],
        "status": "ready",
        "initial_score": session["initial_score"],
        "previous_score": session["previous_score"],
        "start_sentence": session["start_sentence"],
        "end_sentence": session["end_sentence"],
    }
@mcp.tool()
def get_expansion_windows(session_id: str) -> dict[str,object]:
    """从会话保存的原文生成当前窗口和相邻候选窗口。"""
    session = expansion_session.get(session_id)
    if session is None:
        raise ValueError("会话不存在，请重新创建会话")
    if session["initial_score"] is None:
        raise ValueError("请先提交初始评分")
    # 使用会话中已经保存的页面，不重新读取 PDF。
    source = session["source"]
    text = source["text"]
    sentences = source["sentences"]
    # 将当前窗口的句子编号转换为列表索引。
    left = session["start_sentence"] - 1
    right = session["end_sentence"] - 1
    if not 0 <= left <= right < len(sentences):
        raise ValueError("会话中的句子范围异常")
    ranges = [
        ("current", left, right),# 当前已接受的窗口。
        ("previous", left - 1, right), # 向前试加一句。
        ("next", left, right + 1),# 向后试加一句。
    ]
    windows = []
    for kind, first, last in ranges:
        # 已经停止扩展的方向，不再生成候选。
        if kind in session["stopped_directions"]:
            continue
        # 页首、页尾可能没有相邻句。
        if first < 0 or last >= len(sentences):
            continue
        start = sentences[first]["start_char"]
        end = sentences[last]["end_char"]
        # 切片结束位置允许等于全文长度。
        if not 0 <= start < end <= len(text):
            raise ValueError(f"窗口{kind}的字符位置异常")
        windows.append({
            "kind": kind,
            "start_sentence": first+1,
            "end_sentence": last +1,
            "start_char": start,
            "end_char": end,
            # 整段从原文切取，保留内部换行和空白。
            "text": text[start:end],
        })
    if len(windows) == 1:
        # 没有相邻句，或者两个方向都已停止。
        status = "no_candidates"
    elif session["steps_taken"] >= session["max_steps"]:
        # 仍有相邻句，但预算已经用完。
        status = "step_limit_reached"
        # current 排在第一项，保留它作为最终窗口。
        windows = [windows[0]]
    else:
        status = "candidates_ready"

        
    return {
        "session_id": session_id,
        # 模型后续提交评分时，要带上这个版本号。
        "revision": session["revision"],
        # 只有 current 时，表示已经没有可扩展的候选。
        "status": status,
        "steps_taken": session["steps_taken"],
        "max_steps": session["max_steps"],
        "item_key": source["item_key"],
        "attachment_key": source["attachment_key"],
        "pdf_page": source["pdf_page"],
        "query": session["query"],
        # 直接读取 Python 保存的分数。
        "initial_score": session["initial_score"],
        "previous_score": session["previous_score"],
        "windows": windows,
    }
@mcp.tool()
def submit_expansion_score(
    session_id: str,
    expected_revision: int,
    kind: Literal["previous","next"],
    candidate_score: float,
    topic_relation: Literal["related","unrelated","unclear"],
    added_value: Literal[
        "necessary", # 补全必要信息。
        "helpful", # 提供有用补充。
        "redundant", # 纯重复，没有新增帮助。
        "unrelated", # 无关。
        "unclear", # 暂时无法明确判断。
    ]
) -> dict[str, object]:
    """提交一个候选评分，接受则扩大窗口，拒绝则停止该方向。"""
    session = expansion_session.get(session_id)
    if session is None:
        raise ValueError("会话不存在，请重新创建会话")
    if expected_revision != session["revision"]:
        raise ValueError("窗口版本已变化，请重新获取窗口并评分")
    # 即使调用方继续提交，Python 也会拒绝超出预算的操作
    if session["steps_taken"] >= session["max_steps"]:
        raise ValueError("已达到本会话的拓展提交上限")
    if not isfinite(candidate_score) or not 0 <= candidate_score <= 1:
        raise ValueError("候选分数应为0到1的有限数值")
    # 由 Python 根据已保存状态取得候选，模型不能指定窗口位置。
    prepared = get_expansion_windows(session_id)
    raw_windows = prepared["windows"]
    if not isinstance(raw_windows,list):
        raise TypeError("候选窗口应为列表")
    # 把窗口列表转换为按 kind 查找的字典。
    windows = {
        window["kind"]: window
        for window in raw_windows
    }
    if kind not in windows:
        raise ValueError("该方向已停止或没有可拓展的句子")
    candidate = windows[kind]
    # 初始分数和上次分数都由 Python 读取。
    score_passed = accept_expansion(
        session["initial_score"],
        session["previous_score"],
        candidate_score,
    )
    topic_allowed = topic_relation != "unrelated"
    non_redundant = added_value != "redundant"
    value_allowed = added_value not in ("redundant", "unrelated")
    accepted = score_passed and topic_allowed and value_allowed
    # 先准备更新后的状态，暂时不修改原会话。
    updated = dict(session)
    updated["stopped_directions"] = list(session["stopped_directions"])
    if accepted:
        updated["start_sentence"] = candidate["start_sentence"]
        updated["end_sentence"] = candidate["end_sentence"]
        updated["previous_score"] = candidate_score
        selected = candidate
    else:
        updated["stopped_directions"].append(kind)
        selected = windows["current"]
    # 初始评分保持不变。
    # 拒绝也会改变方向状态，所以同样增加版本号。
    updated["revision"] += 1
    # 只有通过校验、实际完成判断的提交才计数。
    updated["steps_taken"] += 1
    has_previous = (
        updated["start_sentence"] > 1
        and "previous" not in updated["stopped_directions"]
    )
    has_next = (
        updated["end_sentence"] < len(updated["source"]["sentences"])
        and "next" not in updated["stopped_directions"]
    )
    if not (has_previous or has_next):
        status = "finished"
    elif updated["steps_taken"] >= updated["max_steps"]:
        status = "step_limit_reached"
    else:
        status = "ready"
    # 先构造完整返回结果，避免字段错误导致状态只更新了一半。
    result = {
        "session_id": session_id,
        "revision": updated["revision"],
        "status": status,
        "steps_taken": updated["steps_taken"],
        "max_steps": updated["max_steps"],
        "kind": kind,
        "candidate_score": candidate_score,
        "topic_relation": topic_relation,
        "score_passed": score_passed,
        "topic_allowed": topic_allowed,
        "added_value": added_value,
        "non_redundant": non_redundant,
        "value_allowed": value_allowed,
        "accepted": accepted,
        "initial_score": updated["initial_score"],
        "previous_score": updated["previous_score"],
        "stopped_directions": list(updated["stopped_directions"]),
        "start_sentence": selected["start_sentence"],
        "end_sentence": selected["end_sentence"],
        "start_char": selected["start_char"],
        "end_char": selected["end_char"],
        "text": selected["text"],
    }
    expansion_session[session_id] = updated
    return result












# 当这个文件被直接运行时，启动服务。
# 当其他 Python 文件导入它时，仅加载定义。
if __name__ == "__main__":
    mcp.run(transport="stdio")