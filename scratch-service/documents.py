# Path 用于读取本机文件。
from pathlib import Path
# urlsplit 拆解地址，unquote 还原中文、空格等编码。
from urllib.parse import urlsplit, unquote
# zot 是连接本机 Zotero 的客户端；read_abstract 读取论文的标题、DOI 等题录信息。
from library import zot, read_abstract
import json
# b64encode 把 PNG 图片的字节转成文本，MCP 用这种形式传送图片。
from base64 import b64encode
# sha256 计算内容指纹：内容完全相同，指纹才相同。
from hashlib import sha256
from math import isfinite
# PyMuPDF：读取 PDF 文字、把页面渲染成图片。
import pymupdf
# ImageContent、TextContent 是 MCP 返回图片和文字的两种内容块。
from mcp.types import ImageContent, TextContent
from sources import CORPUS_DIR
# files 用来定位已安装的 Python 包里附带的数据文件。
from importlib.resources import files
import nltk.data
from nltk.tokenize.punkt import PunktSentenceTokenizer, load_punkt_params
from mcp.types import ImageContent, TextContent
# ToolError 让错误信息以可读的形式返回给模型。
from mcp.server.mcpserver.exceptions import ToolError
# NamedTemporaryFile 用来先写临时文件、再整体替换目标文件，避免写到一半留下坏文件。
from tempfile import NamedTemporaryFile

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
# 核对附件确实是指定论文的 PDF，再向本机 Zotero 查询这个附件在磁盘上的路径。
# 返回 (来源信息, PDF 路径)。来源信息包括论文 Key、标题、DOI 和附件 Key，后续会写进证据。
# 这里只找路径、不读文件内容，调用方可以先检查缓存，确实需要时再读 PDF。
def resolve_pdf_attachment(
        item_key: str,
        attachment_key: str,
) -> tuple[dict[str, object], Path]:
    """Validate the attachment and return its source metadata and local PDF path."""
    # 读取附件条目。附件在 Zotero 里也是一个条目，有自己的 Key。
    attachment = zot.item(attachment_key)
    data = attachment["data"]
    # 只接受 PDF 附件，笔记、网页快照等其他附件直接报错。
    if (
        data.get("itemType") != "attachment"
        or data.get("contentType") != "application/pdf"
    ):
        raise TypeError("传入的key必须是PDF附件")
    # 附件挂在某篇论文下面时，parentItem 是那篇论文的 Key，要和传入的 item_key 一致。
    parent_key = data.get("parentItem")
    if parent_key:
        source = read_abstract(item_key)
        if parent_key != source["item_key"]:
            raise ValueError("该附件不属于指定论文")
    # 没有父条目的独立 PDF：论文 Key 就是附件自己的 Key。
    # 标题用附件标题，缺失时留空，不拿文件名充当论文题名。
    elif item_key == attachment["key"]:
        source = {
            "library": "0",
            "item_key": attachment["key"],
            "title": data.get("title") or "",
            "doi": data.get("DOI", ""),
        }
    # 其他情况说明附件和论文对不上。
    else:
        raise ValueError("该附件不属于指定论文")
    # 下面直接用 pyzotero 内部的 HTTP 客户端，向本机 Zotero 请求附件文件。
    client = zot.client
    if client is None:
        raise RuntimeError("zotero客户端未创建")
    canonical_key = attachment["key"]
    # 本机 Zotero 的 /file 接口不返回文件内容，而是用 302 跳转给出文件地址。
    # follow_redirects=False 表示不跟随跳转，只读取跳转地址。
    response = client.get(
        f"{zot.endpoint}/users/0/items/{canonical_key}/file",
        follow_redirects = False,
    )
    if response.status_code != 302:
        raise ValueError(f"zotero 未返回本机附件地址，HTTP{response.status_code}")
    # 跳转地址形如 file:///Users/.../storage/<附件 Key>/论文.pdf。
    # 只接受本机文件地址，拒绝指向网络的地址。
    file_url = urlsplit(response.headers["Location"])
    if file_url.scheme != "file" or file_url.netloc not in ("", "localhost"):
        raise ValueError("zotero返回的不是本机文件地址")
    # unquote 把地址里的 %20 等编码还原成空格、中文等原字符。
    path = Path(unquote(file_url.path))
    return {**source, "attachment_key": canonical_key}, path

# 在 resolve_pdf_attachment() 的基础上读出 PDF 的全部字节。
# 渲染页面、保存或查找视觉转写时需要 PDF 内容本身，用这个函数。
def read_pdf_attachment(
        item_key: str,
        attachment_key: str,
) -> tuple[dict[str, object], bytes]:
    """Read a local PDF attachment and return its source metadata and raw bytes."""
    source, path = resolve_pdf_attachment(item_key, attachment_key)
    return source, path.read_bytes()
    
# 把 PDF 的一整页或一个区域渲染成 PNG 图片，交给能看图的模型读公式和图表。
# 返回两个内容块：一段 JSON 文字（来源信息和图片尺寸）和一张图片。
# 参数列表里的 * 表示 bbox、pdf_sha256、dpi 只能按名字传入。
def render_pdf_page(
    item_key: str,
    attachment_key: str,
    pdf_page: int = 1,
    *,
    bbox: tuple[float, float,float, float] | None = None,
    pdf_sha256: str | None = None,
    dpi: int = 200,
) -> list[TextContent | ImageContent]:
    """Render a PDF page or crop as PNG; returns source metadata and image.

    Use this tool for figures, tables, formulas, or unreadable PDF text.
    When retrieve_pdf already provides a readable quote and its page number, use that text directly.
    pdf_page is 1-based PDF order, not a printed page label.
    Omit bbox for a full page; dpi affects crops only.
    For crops, use known (x0,y0,x1,y1) PDF-point coordinates and matching
    pdf_sha256. The region must be inside an unrotated page.
    Crop dpi >= 72; each output edge <= 2048 pixels.
    """
    # 复用已有函数，检查附件归属并读取本机 PDF。
    source, content = read_pdf_attachment(item_key, attachment_key)
    # 计算当前 PDF 的指纹，用来确认裁图坐标对应的是同一版 PDF。
    fingerprint = sha256(content).hexdigest()
    # 裁图坐标只对某一版 PDF 有效，所以裁图时必须同时给出指纹。
    if bbox is not None and pdf_sha256 is None:
        raise ToolError("截图时必须提供PDF指纹")
    if pdf_sha256 is not None and pdf_sha256 != fingerprint:
        raise ToolError("PDF指纹不一致，不能使用旧的截图坐标")
    # stream=content 表示从内存中的字节打开 PDF，不再读一次磁盘。
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ToolError("该PDF需要密码")
        if not 1 <= pdf_page <= document.page_count:
            raise ToolError("PDF页序超出范围")
        # 页序从 1 开始，列表下标从 0 开始，所以减 1。
        page = document[pdf_page - 1]
        # 整页渲染：按页面较长边缩放到约 1800 像素，最多放大 2 倍，兼顾清晰度和图片大小。
        # alpha=False 不要透明通道；annots=False 不画批注，只保留论文原始内容。
        if bbox is None:
            scale = min(2.0, 1800 / max(page.rect.width, page.rect.height))
            pixmap = page.get_pixmap(
                matrix = pymupdf.Matrix(scale, scale),
                alpha = False,
                annots = False,
            )
        # 局部裁图：bbox 是 PDF 坐标 (x0, y0, x1, y1)，单位是点（1/72 英寸）。
        else:
            if not all(isfinite(value) for value in bbox) or dpi < 72:
                raise ToolError("bbox坐标必须有限，dpi必须至少为72")
            # 旋转过的页面坐标系不同，暂不支持裁图。
            if page.rotation != 0:
                raise ToolError("暂不支持裁剪旋转页")
            clip = pymupdf.Rect(bbox)
            if clip.is_empty or not page.rect.contains(clip):
                raise ToolError("裁图区域必须非空且完全位于页面内")
            # 先算出裁图后的像素尺寸，任一边超过 2048 像素就拒绝，避免生成过大的图片。
            pixel_rect = (clip*pymupdf.Matrix(dpi/72, dpi/72)).irect
            if max(pixel_rect.width, pixel_rect.height) > 2048:
                raise ToolError("裁图任一边不能超过2048像素")
            pixmap = page.get_pixmap(
                clip = clip,
                dpi = dpi,
                alpha = False,
                annots = False,
            )
        # 转成 PNG 格式的字节。
        png = pixmap.tobytes("png")
        # 图片的来源信息和图片一起返回，便于核对它来自哪篇论文、哪一页、哪一版 PDF。
        metadata = {
            "item_key": source["item_key"],
            "attachment_key": source["attachment_key"],
            "pdf_sha256": fingerprint,
            "pdf_page": pdf_page,
            "image_width": pixmap.width,
            "image_height": pixmap.height,
        }
        if bbox is not None:
            metadata["bbox"] = bbox
    # MCP 图片要以 base64 文本传送；decode('ascii') 把编码结果从字节变成字符串。
    return [
        TextContent(type = "text", text = json.dumps(metadata, ensure_ascii = False)),
        ImageContent(
            type = "image",
            mime_type = "image/png",
            data = b64encode(png).decode("ascii"),
        ),
    ]

# 把模型看图得到的整页 Markdown 转写保存为缓存，下次同一页可直接读取，不必重新看图。
# 文件名是整条记录的指纹：内容相同就复用同一个文件，内容不同就另存，已有文件不会被覆盖。
def save_visual_page(
    item_key: str,
    attachment_key: str,
    pdf_sha256: str,
    pdf_page: int,
    model: str,
    markdown: str,
    note: str = "",
) -> dict[str, object]:
    """Save automatic full-page Markdown with source and error notes.

    Use the matching PDF hash and 1-based page. model identifies the actual
    transcription model; never invent it. Put known errors/unreadable passages
    in note. Crop-only text is not a full-page cache.
    Returns created/reused, visual_id and visual_path; existing files stay intact.
    """
    # 转写内容和模型名称都不能为空。
    if not markdown.strip() or not model.strip():
        raise ValueError("转写内容和模型名称不能为空")
    # 复用附件读取，并确认转写对应同一个 PDF 版本。
    source, content = read_pdf_attachment(item_key,attachment_key)
    if sha256(content).hexdigest() != pdf_sha256:
        raise ValueError("PDF指纹不一致，不能保存到这个来源")
    # 打开 PDF 只为检查密码和页数，不渲染。
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("该PDF需要密码")
        if not 1 <= pdf_page <= document.page_count:
            raise ValueError("PDF页序超出范围")
    # 一条转写记录：来源（论文、附件、PDF 指纹、页序）、转写用的模型、转写内容和备注。
    # parser 标明转写格式的版本，以后格式变了可以区分新旧记录。
    record = {
        "schema_version": 1,
        "source_kind": "visual_transcription",
        "parser": "dsh-page-markdown-v1",
        "library": source["library"],
        "item_key": source["item_key"],
        "attachment_key": source["attachment_key"],
        "pdf_sha256": pdf_sha256,
        "pdf_page": pdf_page,
        "model": model,
        "markdown": markdown,
        "note": note,
    }
    # 整份记录生成指纹：内容相同则文件名相同。
    serialized = json.dumps(record, ensure_ascii=False, indent=2)
    visual_id = sha256(serialized.encode("utf-8")).hexdigest()
    # 转写缓存保存在 .runtime/zotero-rag/visual_pages/。
    output_dir = CORPUS_DIR.parent / "visual_pages"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{visual_id}.json"
    try:
        # x 模式只允许新建，不覆盖已有文件。
        with output_path.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
        status = "created"
    # 同名文件已存在：内容一致就复用；不一致说明出了问题，报错而不是覆盖。
    except FileExistsError:
        if output_path.read_text(encoding="utf-8") != serialized:
            raise ValueError("已有转写文件内容不一致")
        status = "reused"
    return {
        "status": status,
        "visual_id": visual_id,
        "visual_path": str(output_path),
        "pdf_page": pdf_page,
    }

# 查找某页已保存的视觉转写，不调用任何模型。
# 论文、附件、PDF 指纹、页序、模型都对得上才算命中，所以 PDF 换过后旧转写自动失效。
def find_visual_pages(
    item_key: str,
    attachment_key: str,
    pdf_page: int,
    model: str,
) -> dict[str, object]:
    """Look up cached page transcriptions; does not call a model.

    pdf_page is 1-based PDF order. model selects a known transcription model ID.
    Returns hit/miss, current PDF hash, full Markdown, visual_id and notes.
    A cache hit is automatic transcription, not a new inspection of the image.
    """
    if not model.strip():
        raise ValueError("模型名称不能为空")
    # 读取当前附件，取得它现在的内容指纹。
    source, content = read_pdf_attachment(item_key, attachment_key)
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("该PDF需要密码")
        if not 1 <= pdf_page <= document.page_count:
            raise ValueError("PDF页序超出范围")
    # 当前 PDF 的指纹，用来排除对应旧版 PDF 的转写。
    fingerprint = sha256(content).hexdigest()
    matches = []
    folder = CORPUS_DIR.parent / "visual_pages"
    # 逐个检查缓存目录里的转写文件。sorted 保证每次的检查顺序相同。
    for path in sorted(folder.glob("*.json")):
        visual_id = path.stem
        # 文件名应是 64 位十六进制指纹，并且和文件内容的实际指纹一致，否则说明文件被改动过。
        if len(visual_id) != 64 or any(c not in "0123456789abcdef" for c in visual_id):
            raise ValueError("visual_id必须是64位小写十六进制指纹")
        cache_content = path.read_bytes()
        if sha256(cache_content).hexdigest() != visual_id:
            raise ValueError("转写文件内容与指纹不一致")
        # 解析记录并检查格式版本。
        record = json.loads(cache_content)
        if not isinstance(record, dict):
            raise ValueError("转写记录应为字典")
        if record.get("schema_version") != 1 or record.get("source_kind") != "visual_transcription":
            raise ValueError("不支持转写记录格式")
        markdown = record["markdown"]
        if not isinstance(markdown, str):
            raise ValueError("markdown应为字符串")
        # 来源、指纹、页序、模型、格式全部一致才算命中。
        if (
            record["library"] == source["library"]
            and record["item_key"] == source["item_key"]
            and record["attachment_key"] == source["attachment_key"]
            and record["pdf_sha256"] == fingerprint
            and record["pdf_page"] == pdf_page
            and record["model"] == model
            and record["parser"] == "dsh-page-markdown-v1"
        ):
            # 返回匹配记录的完整转写、来源和备注。
            matches.append({
                **record,
                "visual_id": visual_id,
                "markdown_chars": len(markdown),
            })
    # status 为 hit 表示至少找到一条，miss 表示没有。
    return {
        "status": "hit" if matches else "miss",
        "pdf_sha256": fingerprint,
        "pdf_page": pdf_page,
        "model": model,
        "matches": matches,
    }

# 把一篇 PDF 逐页提取文字并切成句子，保存为语料 JSON 文件，供句子级检索使用。
# 文件名是语料内容的指纹（corpus_id），同一份语料只存一份，已有文件不会被覆盖。
# PDF 文件没变时，直接复用上次的语料，不再重新解析。
def build_pdf_corpus(
    item_key: str,
    attachment_key: str,
) ->dict[str, object]:
    """保存整篇本机 PDF 的逐页原文和句子位置，不覆盖已有文件。"""
    # 整篇处理使用同一次读取取得的 PDF 字节。
    source, pdf_path = resolve_pdf_attachment(item_key, attachment_key)
    # 读取 PDF 的文件状态（不读内容），用来判断能否复用上次的语料。
    stat = pdf_path.stat()
    # 复用条件：文件状态、标题、DOI、PyMuPDF 和 NLTK 的版本都与上次相同。
    # 任何一项变化，提取或分句的结果都可能不同，就要重新生成语料。
    cache_key = {
        "version": 1,
        "file": [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns],
        "title": source["title"],
        "doi": source["doi"],
        "pymupdf": pymupdf.VersionBind,
        "nltk": nltk.__version__,
    }
    # 每个附件一个引用文件，记录上次的复用条件和语料摘要，保存在 corpus_refs/ 目录下。
    ref_path = CORPUS_DIR.parent / "corpus_refs" / (
        f'{source["item_key"]}--{source["attachment_key"]}.json'
    )
    # 读取引用文件；文件不存在或内容损坏时，当作没有记录。
    try:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        ref = None
    # 复用条件一致、而且语料文件还在，就直接返回上次的摘要。
    if isinstance(ref, dict) and ref.get("cache_key") == cache_key:
        summary = ref["summary"]
        corpus_path = CORPUS_DIR / f'{summary["corpus_id"]}.json'
        if corpus_path.is_file():
            return {**summary, "status": "reused", "corpus_path": str(corpus_path)}
    # 需要重新生成：读取 PDF 的全部字节。
    content = pdf_path.read_bytes()
    pages = []
    sentence_count = 0
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("该PDF需要密码")
        # 逐页处理，页序从 1 开始。
        for page_number, page in enumerate(document.pages(), start=1):
            # get_text("text") 取出这一页的纯文本，保留换行。
            text = page.get_text("text")
            if not isinstance(text, str):
                raise TypeError("PDF 页面必须是字符串")
            sentences = []
            # span_tokenize 返回每个句子在页面文本中的起止下标，而不是句子本身，
            # 这样每个句子都能用下标切回原文，引用时可以精确定位。
            for number, (start, end) in enumerate(
                sentence_tokenizer.span_tokenize(text), start=1
            ):
                sentences.append({
                    "sentence_number": number,
                    "start_char": start,
                    "end_char": end,
                    "text": text[start:end],
                })
            sentence_count += len(sentences)
            # 空白页也保留，保证 PDF 页序对应正确。
            pages.append({
                "pdf_page": page_number,
                "has_text": bool(text.strip()),
                "text": text,
                "sentences": sentences,
            })
    # 整篇语料：来源信息、PDF 指纹、所用工具的版本和逐页内容。
    corpus = {
        # 标记这份文件使用的数据结构版本。
        "schema_version": 1,
        "library": source["library"],
        "item_key": source["item_key"],
        "attachment_key": source["attachment_key"],
        "title": source["title"],
        "doi": source["doi"],
        # PDF 指纹用于识别原件内容。
        "pdf_sha256": sha256(content).hexdigest(),
        "pymupdf_version": pymupdf.VersionBind,
        "sentence_splitter": "nltk-punkt-english",
        "page_count": len(pages),
        "pages": pages,
        }
    # 先在内存中转换为 JSON，中文保持可读。
    serialized = json.dumps(corpus, ensure_ascii=False, indent=2)
    # 提取结果也有独立指纹，用它作为文件名。
    corpus_id = sha256(serialized.encode("utf-8")).hexdigest()
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = CORPUS_DIR / f"{corpus_id}.json"
    try:
        # x 模式仅创建新文件，不覆盖已有文件。
        with output_path.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
        status = "created"
    except FileExistsError:
        # 相同结果已保存时，核对内容后复用。
        if output_path.read_text(encoding="utf-8") != serialized:
            raise ValueError("已有语料文件内容不一致，请检查文件")
        status = "reused"
    # 只返回构建摘要，避免将整篇正文塞进对话。
    summary = {
        "status": status,
        "corpus_id": corpus_id,
        "corpus_path": str(output_path),
        "item_key": source["item_key"],
        "attachment_key": source["attachment_key"],
        "title": corpus["title"],
        "doi": corpus["doi"],
        "pdf_sha256": corpus["pdf_sha256"],
        "page_count": len(pages),
        "sentence_count": sentence_count,
    }
    # 更新引用文件：先写入同目录下的临时文件，写完再一次性替换旧文件。
    # 替换是原子操作，中途出错不会留下写了一半的引用文件。
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode = "w", encoding= "utf-8", dir = ref_path.parent, delete = False
    ) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump({"cache_key": cache_key, "summary": summary}, stream)
            stream.close()
            temp_path.replace(ref_path)
        # 替换成功后临时文件已经不存在；出错时在这里删掉残留的临时文件。
        finally:
            temp_path.unlink(missing_ok=True)
    return summary

