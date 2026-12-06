# 本文件定义运行数据的保存位置，并在内存中登记检索候选。
from copy import deepcopy
from typing import Any
from uuid import uuid4
from pathlib import Path

# 根据当前代码位置计算项目目录，不写死用户名。
# 此处只定义路径，调用构建工具时才创建目录。
CORPUS_DIR = (
    Path(__file__).resolve().parent.parent
    / ".runtime"
    / "zotero-rag"
    / "corpus"
)
# 索引与语料分别保存。
# v1 表示当前这套“每句一条记录”的索引方案。
BM25_DIR = CORPUS_DIR.parent / "bm25" / "v1"
# 仅保存当前 Python 进程中的候选；重启后编号失效。
_candidates: dict[str, dict[str, Any]] = {}

# 保存一次检索的全部命中，每条分配一个随机编号（candidate_id），返回编号列表。
# 同时保存用户的完整问题，后续扩展评分时据此判断窗口是否仍在回答这个问题。
def remember_candidates(
    question: str,
    retrieval: dict[str, Any]
) -> list[str]:
    """记录内部检索结果，返回候选编号，不做相关性判断。"""
    if not question.strip():
        raise ValueError("完整问题不能为空")
    candidate_ids = []
    for match in retrieval["matches"]:
        # uuid4().hex 生成 32 位随机十六进制字符串，几乎不可能重复。
        candidate_id = uuid4().hex
        # deepcopy 保存一份独立副本，之后调用方修改结果字典也不会影响已保存的候选。
        _candidates[candidate_id] = deepcopy({
            "question": question,
            "search_query": retrieval["query"],
            "text": match["text"],
            "bm25_score": match["score"],
            "source": match["metadata"],
        })
        candidate_ids.append(candidate_id)
    return candidate_ids
# 按编号取回保存的候选。
def get_candidate(candidate_id: str) -> dict[str, Any]:
    """返回副本，避免调用方意外改动已保存的来源。"""
    if candidate_id not in _candidates:
        raise ValueError("候选不存在或服务已重启，请重新检索")
    return{ 
        "candidate_id": candidate_id,
        **deepcopy(_candidates[candidate_id]),
    }