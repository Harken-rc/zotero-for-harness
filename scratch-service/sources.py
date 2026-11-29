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

def remember_candidates(
    question: str,
    retrieval: dict[str, Any]
) -> list[str]:
    """记录内部检索结果，返回候选编号，不做相关性判断。"""
    if not question.strip():
        raise ValueError("完整问题不能为空")
    candidate_ids = []
    for match in retrieval["matches"]:
        candidate_id = uuid4().hex
        _candidates[candidate_id] = deepcopy({
            "question": question,
            "search_query": retrieval["query"],
            "text": match["text"],
            "bm25_score": match["score"],
            "source": match["metadata"],
        })
        candidate_ids.append(candidate_id)
    return candidate_ids
def get_candidate(candidate_id: str) -> dict[str, Any]:
    """返回副本，避免调用方意外改动已保存的来源。"""
    if candidate_id not in _candidates:
        raise ValueError("候选不存在或服务已重启，请重新检索")
    return{ 
        "candidate_id": candidate_id,
        **deepcopy(_candidates[candidate_id]),
    }