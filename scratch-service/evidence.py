import json
from hashlib import sha256
from math import isfinite
from typing import Literal
from uuid import uuid4
from sources import CORPUS_DIR, BM25_DIR, get_candidate, remember_candidates
from llama_index.core.schema import BaseNode, TextNode
from llama_index.retrievers.bm25 import BM25Retriever
from documents import build_pdf_corpus


# 字典保存在当前 Python 进程的内存中。
# session_id 是键，对应的值保存本次扩展状态。
# 重启服务后清空，不写入磁盘。
expansion_session = {}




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

def start_expansion_session(candidate_id: str, seed_score: float,) -> dict[str, object]:
    """Register a retrieved body sentence with its supplied seed score.

    candidate_id: from retrieve_pdf; expires after MCP server restart.
    seed_score: finite semantic relevance in (0,1], separate from BM25.
    Restores the saved question and source. Returns session_id, revision,
    current evidence and same-page adjacent windows; no second seed-score call.
    Use this tool when adjancent context is needed; direct sentence citations need no session.
    """
    # 调试阶段遇到非法评分立即报错。
    if not isfinite(seed_score) or not 0 < seed_score <=1:
        raise ValueError("初始评分必须大于0、不超过1的有限数值")
    candidate = get_candidate(candidate_id)
    location = candidate["source"]
    item_key = location["item_key"]
    attachment_key = location["attachment_key"]
    corpus_id = location["corpus_id"]
    pdf_page = location["pdf_page"]
    sentence_number = location["sentence_number"]
    query = candidate["question"]
    if not query.strip():
        raise ValueError("问题不能为空")
    # 指定语料时，只读取保存的 JSON。
    if len(corpus_id) != 64 or any(c not in "0123456789abcedf" for c in corpus_id):
        raise ValueError("corpus_id 必须是64位小写十六进制指纹")
    content = (CORPUS_DIR / f"{corpus_id}.json").read_bytes()
    if sha256(content).hexdigest() != corpus_id:
        raise ValueError("语料内容与指纹不一致")
    corpus = json.loads(content)
    if corpus["schema_version"] != 1:
        raise ValueError("不支持该语料结构版本")
    if corpus["item_key"] != item_key or corpus["attachment_key"] != attachment_key:
        raise ValueError("语料不属于指定论文或附件")
    if corpus["page_count"] != len(corpus["pages"]):
        raise ValueError("语料页数与页面列表不一致")
    if not 1 <= pdf_page <= corpus["page_count"]:
        raise ValueError("PDF 页序超出语料范围")
    # 页码从 1 开始，列表索引从 0 开始。
    page = corpus["pages"][pdf_page - 1]
    if page["pdf_page"] != pdf_page:
        raise ValueError("语料页码与页面位置不一致")
    
    # 统一成原会话使用的页面结构，后面的代码可以继续复用。
    
    source = {
        **page,
        "corpus_id": corpus_id,
        "library": corpus["library"],
        "item_key": corpus["item_key"],
        "attachment_key": corpus["attachment_key"],
        "title": corpus["title"],
        "doi": corpus["doi"],
        "pdf_sha256": corpus["pdf_sha256"],
        "page_count": corpus["page_count"],
    }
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
    if text[start:end] != candidate["text"]:
        raise ValueError("候选原文与语料不一致")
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
        # 创建会话时，同时保存种子的初始评分。
        "initial_score": seed_score,
        "previous_score": seed_score,
        # 后续记录哪些方向已经停止扩展。
        "stopped_directions": [],
        # 后续用版本号识别评分对应的是哪一轮窗口。
        "revision": 1,
        "steps_taken": 0,
        "max_steps": 4
    }
    return get_expansion_windows(session_id, expansion_session[session_id])

def get_expansion_windows(session_id: str, session: dict) -> dict[str,object]:
    """从传入的会话状态生成当前窗口和相邻候选窗口。"""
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
        "evidence": {
            "evidence_id": f"{session_id}:{session['revision']}",
            "library": source["library"],
            "item_key": source["item_key"],
            "attachment_key": source["attachment_key"],
            "corpus_id": source["corpus_id"],
            "pdf_sha256": source["pdf_sha256"],
            "title": source["title"],
            "doi": source["doi"],
            "pdf_page": source["pdf_page"],
            **windows[0],
        },
        "windows": windows,
    }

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
    """Score one returned previous/next window; return decision and updated windows.

    Use the latest revision as expected_revision; submit sequentially.
    candidate_score: finite [0,1] relevance of the whole window to the saved question.
    topic_relation concerns the window; added_value concerns the added sentence.
    Scores must exceed 95% of both seed and last accepted scores.
    An unrelated topic or redundant/unrelated addition rejects the window;
    unclear is currently allowed.
    Every valid submission uses one of 4 steps and changes revision/evidence_id,
    even if rejected. Rejection stops that direction.
    """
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
    prepared = get_expansion_windows(session_id, session)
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
    value_allowed = added_value not in ("redundant", "unrelated")
    accepted = score_passed and topic_allowed and value_allowed
    updated = dict(session)
    updated["stopped_directions"] = list(session["stopped_directions"])
    if accepted:
        updated["start_sentence"] = candidate["start_sentence"]
        updated["end_sentence"] = candidate["end_sentence"]
        updated["previous_score"] = candidate_score
    else:
        updated["stopped_directions"].append(kind)
    updated["revision"] += 1
    updated["steps_taken"] += 1
    # Build the response before committing the new state.
    result = {
        **get_expansion_windows(session_id, updated),
        "decision": {
            "kind": kind,
            "candidate_score": candidate_score,
            "topic_relation": topic_relation,
            "added_value": added_value,
            "score_passed": score_passed,
            "topic_allowed": topic_allowed,
            "value_allowed": value_allowed,
            "accepted": accepted,
        },
    }
    expansion_session[session_id] = updated
    return result
def build_sentence_bm25(corpus_id: str) -> dict[str, object]:
    """从已保存的 PDF 语料建立 BM25 句子索引，不覆盖已有索引。"""
    # 指纹必须是 64 位小写十六进制字符串，不能传入任意路径。
    if len(corpus_id) != 64 or any (c not in "0123456789abcdef" for c in corpus_id):
        raise ValueError("cirpus_id 必须是64位小写十六进制指纹")
    corpus_path = CORPUS_DIR / f"{corpus_id}.json"
    content = corpus_path.read_bytes()
    if sha256(content).hexdigest() != corpus_id:
        raise ValueError("语料内容与指纹不一致")
    corpus = json.loads(content)
    if corpus["schema_version"] != 1:
        raise ValueError("不支持该语料结构版本")
    if corpus["page_count"] != len(corpus["pages"]):
        raise ValueError("语料页数与页面列表不一致")
    nodes: list[BaseNode] = []
    for page_number, page in enumerate(corpus["pages"], start=1):
        if page["pdf_page"] != page_number:
            raise ValueError("语料页码必须从1开始连续排序")
        for sentence_number, sentence in enumerate(page["sentences"], start=1):
            start, end = sentence["start_char"], sentence["end_char"]
            text = sentence["text"]
            # 核对编号、位置，以及是否确实来自页面原文。
            if (
                sentence["sentence_number"] != sentence_number
                or not 0 <= start < end <= len(page["text"])
                or page["text"][start:end] != text
            ):
                raise ValueError("句子编号、字符位置或原文不一致")
            if not text.strip():
                continue
            metadata = {
                "corpus_id": corpus_id,
                "library": corpus["library"],
                "item_key": corpus["item_key"],
                "attachment_key": corpus["attachment_key"],
                "pdf_page":page_number,
                "sentence_number": sentence_number,
                "start_char": start,
                "end_char": end,
            }
            nodes.append(TextNode(
                # 同一份语料中的每句话都有稳定、唯一的编号。
                id_ = f"{corpus_id}:{page_number}:{sentence_number}",
                text = text,
                metadata = metadata,
                # 只用句子正文打分，来源字段不参与关键词检索。
                excluded_embed_metadata_keys = list(metadata),
            ))
    if not nodes:
        raise ValueError("语料中没有可检索的句子")
    # 在内存中建立英文关键词索引，无需调用模型。
    retriever = BM25Retriever.from_defaults(
        nodes = nodes,
        similarity_top_k = min(5, len(nodes)),
        language = "en",
    )
    index_path = BM25_DIR / corpus_id
    # 目录已存在时直接报错，避免覆盖已有索引。
    index_path.mkdir(parents= True, exist_ok=False)
    retriever.persist(str(index_path))
    # 最后写入完成记录。
    # 后续加载时，没有这份记录的目录不能视为完整索引。
    manifest = {
        "schema_version": 1,
        "corpus_id": corpus_id,
        "node_count": len(nodes),
    }
    with (index_path / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    return {
        "status": "created",
        "corpus_id": corpus_id,
        "index_path": str(index_path),
        "node_count": len(nodes),
    }
def search_sentence_bm25(
    corpus_id: str,
    query: str,
    top_k: int = 5,
) ->dict[str, object]:
    """加载已保存的 BM25 索引，检索英文关键词并返回原始句子。"""
    if len(corpus_id) != 64 or any(c not in "0123456789abcdef" for c in corpus_id):
        raise ValueError("corpus_id必须是64位小写十六进制指纹")
    query_for_search = query.strip()
    if not query_for_search:
        raise ValueError("检索词不能为空")
    if top_k < 1:
        raise ValueError("top_k必须大于等于1")
    index_path = BM25_DIR / corpus_id
    # 完成记录必须存在，并且属于指定语料。
    manifest = json.loads(
        (index_path / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["schema_version"] != 1 or manifest["corpus_id"] != corpus_id:
        raise ValueError("索引完成记录与指定语料不一致")
    # 直接读取磁盘索引，不调用构建工具、不读取 Zotero 或 PDF。
    retriever = BM25Retriever.from_persist_dir(str(index_path))
    # 框架允许 corpus 为 None，先确认句子记录已加载。
    indexed_corpus = retriever.corpus
    if indexed_corpus is None:
        raise ValueError("索引未加载句子记录")
    # 排除 None 后，才能计算记录数量。
    node_count = len(indexed_corpus)
    if node_count <1 or node_count != manifest["node_count"]:
        raise ValueError("索引记录数量与完成记录不一致")
    # top_k 是最多返回多少条；记录不足时按实际数量取。
    retriever.similarity_top_k = min(top_k, node_count)
    matches = []
    for result in retriever.retrieve(query_for_search):
        if result.score is None:
            raise ValueError("BM25 未返回分数")
        score = float(result.score)
        if not isfinite(score):
            raise ValueError("BM25 分数必须是有效值")
        # 没有关键词命中的句子可能得到 0 分，不作为结果返回。
        if score <= 0:
            continue
        if result.node.metadata["corpus_id"] != corpus_id:
            raise ValueError("命中句子来源与指定语料不一致")
        matches.append({
            "rank": len(matches) + 1,
            "score": score,
            # 返回保存的原文，不改写大小写、标点或换行。
            "text": result.node.get_content(),
            "metadata": result.node.metadata,
        })
    return {
        "corpus_id": corpus_id,
        "query": query,
        "requested_top_k": top_k,
        "match_count": len(matches),
        "matches": matches,
    }

def retrieve_pdf(
    item_key: str,
    attachment_key: str,
    query: str,
    question: str,
    top_k: int = 5,
) -> dict[str, object]:
    """Retrieve sentence candidates from one PDF, building or reusing its index.

    item_key/attachment_key: keys from search_library_metadata.
    question: complete user question with references resolved; fixed scoring task.
    query: nonempty BM25 keywords; may be translated or rewritten.
    top_k: positive result limit (default 5).
    Returns matches with candidate_id, text, BM25 score and page/sentence locations,
    plus title, DOI, PDF hash and corpus/index statuses.
    Selected sentences can be cited by candidate_id; start a session only for more context.
    """
    if not question.strip():
        raise ValueError("完整问题不能为空")
    if not query.strip():
        raise ValueError("检索词不能为空")
    if top_k < 1:
        raise ValueError("top_k必须大于等于1")
    corpus = build_pdf_corpus(item_key, attachment_key)
    corpus_id = corpus["corpus_id"]
    if not isinstance(corpus_id, str):
        raise ValueError("corpus_id必须是字符串")
    index_path = BM25_DIR / corpus_id
    if index_path.exists():
        index_status = "reused"
    else:
        build_sentence_bm25(corpus_id)
        index_status = "created"
    # 检索函数会核对完成记录并加载索引，损坏时直接报错。   
    result = search_sentence_bm25(corpus_id, query, top_k)
    matches = result["matches"]
    if not isinstance(matches, list):
        raise ValueError("检索匹配结果必须是列表")
    candidate_ids = remember_candidates(question, result)
    for match,candidate_id in zip(matches, candidate_ids, strict=True):
        match["candidate_id"] = candidate_id
    return {
        **result,
        "item_key": corpus["item_key"],
        "attachment_key": corpus["attachment_key"],
        "title": corpus["title"],
        "doi": corpus["doi"],
        "pdf_sha256": corpus["pdf_sha256"],
        "corpus_status": corpus["status"],
        "index_status": index_status,
    }