# 从官方 MCP SDK 导入创建服务的类。
from mcp.server import MCPServer
from pyzotero import Zotero
# 创建 MCP 服务，服务名称为 zotero-rag。
mcp = MCPServer("zotero-rag")
# 连接正在运行的本机 Zotero。
# "0" 和 "user" 表示本机个人文库。
zot = Zotero("0","user",local=True)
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
# 当这个文件被直接运行时，启动服务。
# 当其他 Python 文件导入它时，仅加载定义。
if __name__ == "__main__":
    mcp.run(transport="stdio")