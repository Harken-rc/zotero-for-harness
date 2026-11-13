# 导入pyzotero提供的客户端类，复用它与zotero通信的能力
from pyzotero import Zotero
# PyMuPDF 用来打开 PDF，并提取页面文字。
import pymupdf
# Path 用来读取本地文件。
from pathlib import Path
# urlsplit 拆解地址，unquote 还原中文、空格等编码。
from urllib.parse import urlsplit, unquote
# LlamaIndex 用 Document 保存文本及其来源信息。
from llama_index.core import Document
# 创建一个连接本机 Zotero 的客户端。
# SentenceSplitter 尽量沿句子、段落边界切分文本。
from llama_index.core.node_parser import SentenceSplitter
# re 是 Python 自带的正则表达式模块。
import re







# "0"：本地个人文库的标识。
# "user"：访问个人文库。
# local=True：访问正在运行的本机 Zotero，本地读取不需要 API key。
zot = Zotero("0","user",local=True)
# 使用 LlamaIndex 已有的 BM25 检索组件。
from llama_index.retrievers.bm25 import BM25Retriever
# 读取最多 5 个顶层条目。
# 顶层条目不包括附属于论文的 PDF、笔记等子条目。
# 这里没有按分类筛选，也没有进行相关性排序。
items = zot.top(limit=1)

# print("读取到的条目数：",len(items))

# 逐个查看返回的条目。

for item in items:
    # item 是一个字典，data 中保存标题、作者、DOI 等条目字段。
    data = item["data"]
    # Key 用来标识 Zotero 条目，后面要用它关联附件和检索片段。
    # print("条目key：",item["key"])
    # print("条目类型：",data["itemType"])
    # # 并非每种条目都有标题或 DOI，使用 get() 读取可选字段。
    # print("标题：",data.get("title",""))
    # print("DOI：",data.get("DOI",""))
    # print("-"*50)
# 选择刚才读取到的第一篇论文。
# Key 用来定位条目，之后可以替换成其他论文的 Key。
paper_key = "CM2VIEXE"
# 获取这篇论文的子条目。
# 子条目可能包括 PDF 附件、网页快照、笔记等。
children = zot.children(paper_key)
# print("这篇论文的子条目数：",len(children))
for child in children:
    data = child["data"]
    # 这里只查看附件，跳过笔记等其他类型。
    if data["itemType"] != "attachment":
        continue
    # PDF 附件也有自己的 Key，与父论文的 Key 不同。
    # print("附件key：",child["key"])
    # print("附件标题：",data.get("title",""))
    # # application/pdf 表示 PDF 文件。
    # print("文件类型：",data.get("contentType",""))
    # # linkMode 说明附件是存储文件、链接文件还是链接网址。
    # print("附件连接方式：",data.get("linkMode",""))
    # # 打印 API 返回的文件名或路径信息。
    # # 某些附件可能没有这些字段。
    # print("文件名：",data.get("filename",""))
    # print("路径：",data.get("path",""))
    # print("-"*50)
attachment_key = "FG6W5T4C"
# zot.endpoint 是现有 Zotero 连接的 API 地址。
# 根据附件 Key，向 Zotero 询问文件在哪里。
client = zot.client
if client is None:
    raise RuntimeError("Zotero 客户端尚未创建")
# 类型声明允许 zot.client 为 None。
# 先取得客户端，再检查它是否已经创建。
# 经过上面的检查，Pylance 就能确定 client 可以调用 get()。
response = client.get(
    f"{zot.endpoint}/users/0/items/{attachment_key}/file",
    follow_redirects=False,
)
# Zotero 将真实文件地址放在 Location 响应头中。
# 例如 file:///某个目录/论文.pdf。
file_url = response.headers["Location"]
# 取出路径，并还原空格、中文等编码。
pdf_path = Path(unquote(urlsplit(file_url).path))
# 自动使用取得的路径读取 PDF，pdf_bytes 保存的是文件的二进制字节。
pdf_bytes = pdf_path.read_bytes()

# print("PDF 字节数：",len(pdf_bytes))
# stream 表示从内存中的字节打开文档。
# filetype 告诉 PyMuPDF，这些字节属于 PDF 文件。
# with 会在代码块执行结束后自动关闭文档
# with pymupdf.open(stream=pdf_bytes,filetype="pdf") as document:
#     print("PDF 总页数：",len(document))
#     # Python 从 0 开始计数，所以 document[0] 是第一页
#     first_page = document[0]
#     # 提取这一页的纯文本
#     text = first_page.get_text("text")
#     # [:800] 取前 800 个字符，方便先检查提取效果。
#     print("第一页文字，前 800 个字符：",text[:800])
# 读取父论文的元数据，取得标题和 DOI。
paper = zot.item(paper_key)["data"]
# abstractNote 是 Zotero 保存摘要的字段。
# get() 的第二个参数表示字段缺失时返回空字符串。
# 保存 Zotero 返回的原始摘要，方便回溯和核对。
abstract_raw = paper.get("abstractNote","")
# split() 不传参数时，按连续空白拆分。
# 空白包括空格、换行和制表符。
# join() 再用一个普通空格连接各部分。
abstract = " ".join(abstract_raw.split())
# 去掉英文标点前多余的空白。
# \s+ 匹配一个或多个空白。
# (...) 捕获后面的标点，\1 表示保留这个标点。
abstract = re.sub(r"\s+([,.;:!?])",r"\1",abstract)
if abstract:
    # 非空字符串在 if 判断中为 True。
    print("整理后的摘要：")
    print(abstract)
else:
    print("这个条目没有保存摘要")
# tags 保存这个条目的标签，是一个列表。
# 字段缺失时，返回空列表。
# tags = paper.get("tags",[])
# # 打印论文身份，确保查看的是我们选定的论文。
# print("术语来源论文 key：",paper_key)
# print("术语来源标题：",paper.get("title",""))
# print("摘要")
#     # 先观察标签的完整结构，保留它携带的信息。
# print("标签原始记录：",tags)
# print("-"*50)
# 将任务要求与摘要放在同一个提示词里。
# 三引号允许字符串跨多行，前面的 f 允许插入变量。
term_prompt = f"""
请从下面的论文摘要中提取专业术语，供文献检索使用。

提取要求：
1. 提取有检索价值的专业概念和词组，例如物理过程、区域、方法。
2. english 必须是摘要中实际出现的连续原文，保留原文拼写。
3. chinese 给出符合当前摘要语境的中文名称。
4. abbreviation 只记录摘要明确给出的缩写，没有则使用 null。
5. evidence 保存包含该术语的摘要原句，逐字复制。
6. 同一术语重复出现时合并，不同含义分别保留。
7. 仅输出合法 JSON 数组。

每条记录使用以下字段：
- english：英文术语
- chinese：候选中文名称
- abbreviation：原文给出的缩写
- evidence：包含术语的原句

论文标题：
{paper.get("title", "")}

<abstract>
{abstract}
</abstract>
"""
print("术语提取提示词：")
print(term_prompt)
# 列表用来保存各页对应的 Document。
documents = []
with pymupdf.open(stream=pdf_bytes,filetype="pdf") as pdf:
    # print("PDF 总页数：",len(pdf))
    # pages() 明确返回可迭代的页面序列。
    # enumerate 为每个页面附上从 1 开始的页序。
    # start=1 让记录的 PDF 页序从 1 开始。
    for page_number, page in enumerate (pdf.pages(), start=1):
        text = page.get_text("text")
        # 每页创建一个 Document。
        # text 保存正文，metadata 保存与正文关联的来源信息。
        document = Document(
            text = text,
            metadata = {
                "library": "0",
                "item_key": paper_key,
                "attachment_key": attachment_key,
                "title": paper.get("title",""),
                "doi": paper.get("DOI",""),
                "pdf_page": page_number,
            },
        )
        # 将这一页加入列表。
        documents.append(document)
        # 查看转换后的结果。
# print("Document 数量：", len(documents))
# print("第一页来源信息：", documents[0].metadata)
# print("第一页文字预览：", documents[0].text[:300])
# print("-"*50)
# 创建切分器。
# 这里先用 512 和 64 做学习实验，后续根据检索效果调整。
splitter = SentenceSplitter(
    # 每个片段的 token 预算，包含元数据占用的部分。
    # token 是分词单位，与字符数、单词数不同。
    chunk_size=512,
    # 相邻片段保留一定重叠，减少切分边界处的上下文丢失。
    # 这里的重叠预算为 64 个 token。
    chunk_overlap=64,
)
# 将已有的页面文档切成 Node。
# 每个片段会继承对应页面的来源信息。
nodes = splitter.get_nodes_from_documents(documents)
# print("切分前的页面文档数：",len(documents))
# print("切分后的片段数：", len(nodes))
# # 先查看前三个片段。
# # nodes[:3] 表示取列表中最前面的三个元素。
# for number, node in enumerate(nodes[:3], start=1):
#     print("片段序号：", number)
#     # node_id 是框架为片段分配的标识。
#     print("片段ID：",node.node_id)
#     # 检查论文标识和 PDF 页序是否随片段保留下来。
#     print("来源信息：", node.metadata)
#     # 打印完整片段，观察它从哪里开始、在哪里结束。
#     print("片段文字：")
#     print(node.get_content())
#     print("-"*50)
# 本次练习只根据片段正文计算检索分数。
# 元数据仍然保留，供结果展示和来源追溯使用。
for node in nodes:
    node.excluded_embed_metadata_keys = list(node.metadata)
# 为已有片段建立 BM25 索引。
retriever = BM25Retriever.from_defaults(
    nodes=nodes,
    # 取排名最靠前的 3 个片段。
    similarity_top_k=3,
    # 正文是英文，使用英文停用词规则。
    language="en",
)
# 先用英文关键词查询，便于观察与英文原文的匹配。
query = "北向行星际磁场条件下的等离子体混合"
results = retriever.retrieve(query)

# print("检索问题：", query)
# print("返回片段数：", len(results))

for rank, result in enumerate(results,start=1):

    node = result.node
    # print("检索问题：",query)
    # print("检索排名：",rank)
    # print("BM25 得分：",result.score)
    # print("论文标题：",node.metadata["title"])

    # print("PDF 页序：",node.metadata["pdf_page"])

    # print("命中原文：")
    # print(node.get_content())
    # print("-"*50)