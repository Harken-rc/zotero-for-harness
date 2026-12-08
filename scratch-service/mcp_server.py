# 本文件是 Python MCP 服务的入口：导入各模块里的工具函数，注册后通过标准输入输出与 Harness 通信。
# MCPServer 是 MCP 官方 Python 库提供的服务类。
from mcp.server import MCPServer

# 题录检索（标题、摘要、标签、DOI）。
from library import search_library_metadata
# 摘要缩写术语库：单篇提取、全库构建、按缩写查询、按问题批量匹配。
from glossary import (
    extract_zotero_abstract_abbreviations,
    build_zotero_abstract_glossary,
    lookup_zotero_abstract_abbreviations,
    match_zotero_abstract_terms,
)
# 第二级检索和证据扩展。
from evidence import (
    retrieve_pdf,
    start_expansion_session,
    submit_expansion_score,
)
# PDF 页面渲染和视觉转写缓存。
from documents import (
    render_pdf_page,
    save_visual_page,
    find_visual_pages,
)
# 第一级检索：全库 PDF 关键词索引的建立和查询。
from keyword_index import (build_zotero_pdf_index, search_zotero_pdf_index)







# 创建 MCP 服务，服务名称为 zotero-rag。
mcp = MCPServer("zotero-rag")
# mcp.tool() 把函数注册成工具：函数名就是工具名，参数类型和英文 docstring 会作为工具说明发给模型。
# 在 Harness 里，工具名前会加上 mcp__zotero__ 前缀，例如 mcp__zotero__retrieve_pdf。
mcp.tool()(search_library_metadata)
mcp.tool()(start_expansion_session)
mcp.tool()(submit_expansion_score)
mcp.tool()(render_pdf_page)
mcp.tool()(save_visual_page)
mcp.tool()(find_visual_pages)
mcp.tool()(retrieve_pdf)
mcp.tool()(build_zotero_pdf_index)
mcp.tool()(search_zotero_pdf_index)
mcp.tool()(extract_zotero_abstract_abbreviations)
mcp.tool()(build_zotero_abstract_glossary)
mcp.tool()(lookup_zotero_abstract_abbreviations)
mcp.tool()(match_zotero_abstract_terms)


# 当这个文件被直接运行时，启动服务。
# 当其他 Python 文件导入它时，仅加载定义。
if __name__ == "__main__":
    mcp.run(transport="stdio")