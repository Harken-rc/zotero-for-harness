from mcp.server import MCPServer

from library import search_library_metadata
from glossary import extract_zotero_abstract_abbreviations
from evidence import (
    retrieve_pdf,
    start_expansion_session,
    submit_expansion_score,
)
from documents import (
    render_pdf_page,
    save_visual_page,
    find_visual_pages,
)
from keyword_index import (build_zotero_pdf_index, search_zotero_pdf_index)







# 创建 MCP 服务，服务名称为 zotero-rag。
mcp = MCPServer("zotero-rag")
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





# 当这个文件被直接运行时，启动服务。
# 当其他 Python 文件导入它时，仅加载定义。
if __name__ == "__main__":
    mcp.run(transport="stdio")