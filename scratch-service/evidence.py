# 本文件负责第二级检索和证据扩展：
# 1. retrieve_pdf：在选中的一篇 PDF 里用 BM25 找原句，返回可引用的候选；
# 2. start_expansion_session / submit_expansion_score：候选句缺上下文时逐句向前或向后扩展，
#    由模型打分，由 Python 按双重 5% 约束决定是否接受。
import json
from fcntl import LOCK_EX, flock
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4
# CORPUS_DIR、BM25_DIR 是语料和句子索引的保存目录；get_candidate、remember_candidates 管理检索候选。
from sources import CORPUS_DIR, BM25_DIR, get_candidate, remember_candidates
# TextNode 是 LlamaIndex 里的一条可检索记录，这里每句话一条。
from llama_index.core.schema import BaseNode, TextNode
# BM25Retriever：LlamaIndex 提供的 BM25 关键词检索器。
from llama_index.retrievers.bm25 import BM25Retriever
# build_pdf_corpus 生成或复用 PDF 的逐页句子语料。
from documents import build_pdf_corpus
import re




# 字典保存在当前 Python 进程的内存中。
# session_id 是键，对应的值保存本次扩展状态。
# 重启服务后清空，不写入磁盘。
expansion_session = {}




# 双重 5% 约束：扩展后的窗口评分要同时高于两个基准的 95%。
# 一个是起始句的评分，防止越扩越偏离最初的证据；另一个是上一次接受的窗口评分，防止单步明显下降。
# 都满足返回 True，否则返回 False。评分由模型给出，这里只做数值判断。
def accept_expansion(
        initial_score: float,
        previous_score: float,
        candidate_score: float,
) -> bool:
    """判断候选上下文是否满足双重 5% 约束。"""
    scores = (initial_score, previous_score, candidate_score)
    # isfinite 排除 NaN 和无穷大。
    if not all(isfinite(score) for score in scores):
        raise ValueError("评分必须是有限数值")
    if initial_score <= 0 or previous_score <=0 or candidate_score < 0:
        raise ValueError("初始评分和上次评分必须为正，候选评分不能为负")
    # 新评分不高于上次接受评分的 95%，拒绝。
    if candidate_score <= previous_score *0.95:
        return False
    # 新评分不高于起始评分的 95%，拒绝。
    if candidate_score <= initial_score*0.95:
        return False
    return True

# 为一条检索候选开启扩展会话，返回会话编号、当前窗口和前后两个候选窗口。
# candidate_id 来自 retrieve_pdf；seed_score 是模型给起始句打的相关度评分（0 到 1）。
# 页面原文从磁盘上的语料文件读取并逐项核对，保证扩展出来的文字确实来自这份 PDF。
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
    # 取回检索时保存的候选：原问题、原句和出处。服务重启后候选会失效。
    candidate = get_candidate(candidate_id)
    # 候选的出处：论文、附件、语料指纹、页序和句子编号。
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
    # 语料指纹必须是 64 位十六进制，防止被拼成任意文件路径。
    if len(corpus_id) != 64 or any(c not in "0123456789abcedf" for c in corpus_id):
        raise ValueError("corpus_id 必须是64位小写十六进制指纹")
    # 读出语料文件，并确认内容的指纹和文件名一致，即文件没有被改动过。
    content = (CORPUS_DIR / f"{corpus_id}.json").read_bytes()
    if sha256(content).hexdigest() != corpus_id:
        raise ValueError("语料内容与指纹不一致")
    corpus = json.loads(content)
    # 依次核对：语料格式版本、所属论文和附件、页数、页序范围。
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
    # 核对起始句：编号在范围内、字符位置合法、切出来的文字和候选原文完全一致。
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

# 根据会话当前的句子范围生成三个窗口：current（已接受）、previous（向前多一句）、next（向后多一句）。
# 只在同一页内扩展，到了页首或页尾就没有对应方向的候选。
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

# 模型为 previous 或 next 窗口打分后调用，由 Python 决定接受还是拒绝，并返回更新后的窗口。
# candidate_score：整个窗口对原问题的相关度；topic_relation：窗口是否仍在原主题上；
# added_value：新增的那一句有没有帮助。三项都通过才接受。
# expected_revision 是版本号：评分必须针对最新一版窗口，防止拿旧窗口的评分修改新状态。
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
    # 按会话编号取出保存的状态。
    session = expansion_session.get(session_id)
    if session is None:
        raise ValueError("会话不存在，请重新创建会话")
    # 版本号对不上，说明这次评分针对的不是当前窗口，拒绝。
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
    # 主题判断为 unrelated 就拒绝；unclear 暂时放行。
    topic_allowed = topic_relation != "unrelated"
    # 新增的句子是重复或无关的，拒绝。
    value_allowed = added_value not in ("redundant", "unrelated")
    accepted = score_passed and topic_allowed and value_allowed
    # 先在副本上修改状态，下面生成返回结果成功后，才写回会话。
    updated = dict(session)
    updated["stopped_directions"] = list(session["stopped_directions"])
    # 接受：窗口扩到新的句子范围，并把这次评分记为上一次接受的评分。
    if accepted:
        updated["start_sentence"] = candidate["start_sentence"]
        updated["end_sentence"] = candidate["end_sentence"]
        updated["previous_score"] = candidate_score
    # 拒绝：这个方向停止扩展，以后不再生成这个方向的候选。
    else:
        updated["stopped_directions"].append(kind)
    # 不论接受还是拒绝，都算用掉一步，版本号加 1。
    updated["revision"] += 1
    updated["steps_taken"] += 1
    # Build the response before committing the new state.
    result = {
        **get_expansion_windows(session_id, updated),
        # 本次评分的明细，便于核对每一项判断。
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
# 修改检索文本规则时递增版本号，让旧句子索引在首次使用时重新构建。
SENTENCE_TEXT_NORMALIZATION_VERSION = 1
class SentenceIndexUnavailableError(ValueError):
    """Signal that a saved sentence index cannot be reused."""


# 生成只给 BM25 打分用的检索文本：接收一句原文或查询词，返回处理后的字符串。
# 原文本身不改，返回给模型的证据和引用核对仍然用原文。
def normalize_sentence_text(text: str) -> str:
    """Expand Latin ligatures and line-end word variants for sentence search."""
    # 只展开这些拉丁排版连字，避免把数学字母、上下标等一起改写。
    # str.maketrans 生成"一个字符 → 一段字符串"的对照表，translate 按表一次替换全部。
    text = text.translate(str.maketrans({
        "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
        "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
    }))
    # 在函数里再定义一个小函数，只给下面的 re.sub 使用。
    # match.group() 是一整段命中的文字，例如 "recon-\nnection"。
    def expand_line_end_word(match: re.Match[str]) -> str:
        # 行尾连字符可能是排版断词，也可能属于复合词，单靠文字无法可靠区分。
        # 将连续的断行片段拆开，再追加合并形式，让两种查询都能参与匹配。
        # recon-\nnection → recon nection reconnection
        # field-\naligned → field aligned fieldaligned
        # re-\ncon-\nnection → re con nection reconnection
        parts = re.split(r"[-\u00ad][ \t]*\r?\n[ \t]*", match.group())
        return " ".join(parts + ["".join(parts)])
    # 只处理英文字母之间、下一行以小写字母开头的连字符断行。
    # 一次匹配整个连续断行单词，避免多次断行时只合并其中一部分。
    # 正则说明：\u00ad 是软连字符；[ \t]* 允许断行处前后有空格；\r?\n 兼容 Windows 换行；
    # (?:...)+ 表示"连字符 + 换行 + 下一段字母"可以连续出现一次或多次。
    # re.sub 的第二个参数传函数时，每命中一处就调用一次，用它的返回值替换这一处。
    return re.sub(
        r"[A-Za-z]+(?:[-\u00ad][ \t]*\r?\n[ \t]*[a-z][A-Za-z]*)+",
        expand_line_end_word,
        text,
    )


# 为一份语料建立句子级 BM25 索引，保存到 .runtime/zotero-rag/bm25/v1/<语料指纹>/。
# 每个非空句子是一条记录，记录里带着论文、附件、页序、句子编号和字符位置。
# 只有检索确认旧索引不可用后，才会使用恢复模式替换它。
def build_sentence_bm25(corpus_id: str, *, replace_incomplete: bool = False,) -> dict[str, object]:
    """Build a sentence index and publish it after persistence succeeds."""
    # 指纹必须是 64 位小写十六进制字符串，不能传入任意路径。
    if len(corpus_id) != 64 or any (c not in "0123456789abcdef" for c in corpus_id):
        raise ValueError("cirpus_id 必须是64位小写十六进制指纹")
    # 读取语料并核对指纹、格式版本和页数，和 start_expansion_session 的检查一致。
    corpus_path = CORPUS_DIR / f"{corpus_id}.json"
    content = corpus_path.read_bytes()
    if sha256(content).hexdigest() != corpus_id:
        raise ValueError("语料内容与指纹不一致")
    corpus = json.loads(content)
    if corpus["schema_version"] != 1:
        raise ValueError("不支持该语料结构版本")
    if corpus["page_count"] != len(corpus["pages"]):
        raise ValueError("语料页数与页面列表不一致")
    # 逐页、逐句生成检索记录。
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
            # 空白句子不参与检索。
            if not text.strip():
                continue
            # 记录句子的出处，检索命中后据此定位原文。
            metadata = {
                "corpus_id": corpus_id,
                "library": corpus["library"],
                "item_key": corpus["item_key"],
                "attachment_key": corpus["attachment_key"],
                "pdf_page":page_number,
                "sentence_number": sentence_number,
                "start_char": start,
                "end_char": end,
                # 保存未经改写的原句。偏移仍然指向 corpus 里的原文。
                "raw_text": text,
            }
            nodes.append(TextNode(
                # 同一份语料中的每句话都有稳定、唯一的编号。
                id_ = f"{corpus_id}:{page_number}:{sentence_number}",
                # BM25 只索引处理后的副本，返回证据时再取 raw_text。
                text = normalize_sentence_text(text),
                metadata = metadata,
                # 只用句子正文打分，来源字段不参与关键词检索。
                excluded_embed_metadata_keys = list(metadata),
            ))
    if not nodes:
        raise ValueError("语料中没有可检索的句子")
    # 在内存中建立英文关键词索引，无需调用模型。
    # similarity_top_k 是默认返回条数；language="en" 使用英文的停用词和词干规则。
    retriever = BM25Retriever.from_defaults(
        nodes = nodes,
        similarity_top_k = min(5, len(nodes)),
        language = "en",
    )
    # 先在同一文件系统的临时目录写完索引和清单，再发布正式目录。
    index_path = BM25_DIR / corpus_id
    BM25_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=BM25_DIR, prefix = f".{corpus_id}-") as directory:
        staging_root = Path(directory)
        staged_index = staging_root / "index"
        staged_index.mkdir()
        retriever.persist(str(staged_index))
        manifest = {
            "schema_version": 1,
            "corpus_id": corpus_id,
            "node_count": len(nodes),
            # 旧索引缺少此字段，首次检索时会自动走恢复流程。
            "text_normalization_version": SENTENCE_TEXT_NORMALIZATION_VERSION,
        }
        with (staged_index / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            # 恢复时才移走旧目录。此时新索引已写完，旧目录会随临时目录一起清理。
        if index_path.exists() or index_path.is_symlink():
            if not replace_incomplete:
                raise FileExistsError(index_path)
            index_path.rename(staging_root / "incomplete")
        staged_index.rename(index_path)
    return {
        "status": "created",
        "corpus_id": corpus_id,
        "index_path": str(index_path),
        "node_count": len(nodes),
    }
# 加载一份语料的句子索引，按关键词检索，返回得分大于 0 的原句和出处。
# 只读磁盘上的索引，不读取 Zotero 或 PDF。
def search_sentence_bm25(
    corpus_id: str,
    query: str,
    top_k: int = 5,
) ->dict[str, object]:
    """加载已保存的 BM25 索引，检索英文关键词并返回原始句子。"""
    if len(corpus_id) != 64 or any(c not in "0123456789abcdef" for c in corpus_id):
        raise ValueError("corpus_id必须是64位小写十六进制指纹")
    # 查询词和索引句子使用相同规则，兼容连字和断行写法。
    query_for_search = normalize_sentence_text(query).strip()
    if not query_for_search:
        raise ValueError("检索词不能为空")
    if top_k < 1:
        raise ValueError("top_k必须大于等于1")
    index_path = BM25_DIR / corpus_id
    # 目录存在只说明曾开始构建。清单必须可读、属于当前语料，并有有效句子数。
    try:
        manifest = json.loads((index_path /
                               "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise SentenceIndexUnavailableError("句子索引缺少可读的完成记录") from exc
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("corpus_id") != corpus_id
        or type(manifest.get("node_count")) is not int
        or manifest["node_count"] < 1
        # 检索文本规则的版本号也要一致。旧索引没有这个字段，在这里被判为不可用。
        or type(manifest.get("text_normalization_version")) is not int
        or manifest["text_normalization_version"] !=  SENTENCE_TEXT_NORMALIZATION_VERSION
    ):
        raise SentenceIndexUnavailableError("句子索引完成记录无效")
    # 清单写对了也要验证索引文件能加载，实际句子数要与清单一致。
    try:
        retriever = BM25Retriever.from_persist_dir(str(index_path))
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise SentenceIndexUnavailableError("句子索引文件缺失或无法加载") from exc
    indexed_corpus = retriever.corpus
    if indexed_corpus is None or len(indexed_corpus) != manifest["node_count"]:
        raise SentenceIndexUnavailableError("索引记录数量与完成记录不一致")
    node_count = len(indexed_corpus)
    # top_k 是最多返回多少条；记录不足时按实际数量取。
    retriever.similarity_top_k = min(top_k, node_count)
    matches = []
    # 逐条检查检索结果：得分必须是有效数值，来源必须属于这份语料。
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
        # 原句只在索引内部保存一份，返回前从元数据取出。
        # dict(...) 先复制一份；pop 取出 raw_text 并从副本中删掉，没有这个键时返回 None。
        metadata = dict(result.node.metadata)
        raw_text = metadata.pop("raw_text", None)
        # 取不到原文说明索引格式不对，按"索引不可用"处理，retrieve_pdf 会重建索引。
        if not isinstance(raw_text, str):
            raise SentenceIndexUnavailableError("句子索引缺少原文记录")
        matches.append({
            "rank": len(matches) + 1,
            "score": score,
            # 原文和字符下标一起返回，候选登记、扩窗与引用继续使用原文。
            "text":raw_text,
            "metadata": metadata,
        })
    return {
        "corpus_id": corpus_id,
        "query": query,
        "requested_top_k": top_k,
        "match_count": len(matches),
        "matches": matches,
    }

# 注册给 Harness 的第二级检索工具：在指定的一篇 PDF 里找可引用的原句。
# question 是用户的完整问题，保存下来供后续扩展评分使用；query 是用于 BM25 的英文关键词。
# 第一次检索某篇 PDF 时生成语料和句子索引，之后直接复用。
# 每条命中分配一个 candidate_id，回答时可直接用它引用，也可以用它开启扩展会话。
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
    # 生成或复用这篇 PDF 的逐页句子语料。
    corpus = build_pdf_corpus(item_key, attachment_key)
    corpus_id = corpus["corpus_id"]
    if not isinstance(corpus_id, str):
        raise ValueError("corpus_id必须是字符串")
    # 先尝试复用。只有索引不可用时，才在当前语料的锁内重新确认和构建。
    try:
        result = search_sentence_bm25(corpus_id, query, top_k)
        index_status = "reused"
    except SentenceIndexUnavailableError:
        BM25_DIR.mkdir(parents=True, exist_ok=True)
        lock_path = BM25_DIR / f".{corpus_id}.lock"
        with lock_path.open("a+b") as lock:
            # 锁文件留在目录中，后续请求仍锁住同一个文件。关闭文件就会释放锁。
            flock(lock, LOCK_EX)
            try:
                # 等待期间，其他请求可能已完成重建。
                result = search_sentence_bm25(corpus_id, query, top_k)
                index_status = "reused"
            except SentenceIndexUnavailableError:
                build_sentence_bm25(corpus_id, replace_incomplete = True)
                result = search_sentence_bm25(corpus_id, query, top_k)
                index_status = "created"
    matches = result["matches"]
    if not isinstance(matches, list):
        raise ValueError("检索匹配结果必须是列表")
    # 保存每条命中和原问题，得到对应的候选编号。
    candidate_ids = remember_candidates(question, result)
    # zip(..., strict=True) 把命中和编号一一配对，数量不一致时报错。
    for match,candidate_id in zip(matches, candidate_ids, strict=True):
        match["candidate_id"] = candidate_id
    # 返回检索结果，并附上论文标题、DOI、PDF 指纹，以及语料和索引是新建还是复用。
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