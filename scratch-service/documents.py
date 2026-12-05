# Path 用于读取本机文件。
from pathlib import Path
# urlsplit 拆解地址，unquote 还原中文、空格等编码。
from urllib.parse import urlsplit, unquote
from library import zot, read_abstract
import json
from base64 import b64encode
from hashlib import sha256
from math import isfinite
import pymupdf
from mcp.types import ImageContent, TextContent
from sources import CORPUS_DIR
from importlib.resources import files
import nltk.data
from nltk.tokenize.punkt import PunktSentenceTokenizer, load_punkt_params
from mcp.types import ImageContent, TextContent
from mcp.server.mcpserver.exceptions import ToolError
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
def resolve_pdf_attachment(
        item_key: str,
        attachment_key: str,
) -> tuple[dict[str, object], Path]:
    """Validate the attachment and return its source metadata and local PDF path."""
    attachment = zot.item(attachment_key)
    data = attachment["data"]
    if (
        data.get("itemType") != "attachment"
        or data.get("contentType") != "application/pdf"
    ):
        raise TypeError("传入的key必须是PDF附件")
    parent_key = data.get("parentItem")
    if parent_key:
        source = read_abstract(item_key)
        if parent_key != source["item_key"]:
            raise ValueError("该附件不属于指定论文")
    elif item_key == attachment["key"]:
        source = {
            "library": "0",
            "item_key": attachment["key"],
            "title": data.get("title") or "",
            "doi": data.get("DOI", ""),
        }
    else:
        raise ValueError("该附件不属于指定论文")
    client = zot.client
    if client is None:
        raise RuntimeError("zotero客户端未创建")
    canonical_key = attachment["key"]
    response = client.get(
        f"{zot.endpoint}/users/0/items/{canonical_key}/file",
        follow_redirects = False,
    )
    if response.status_code != 302:
        raise ValueError(f"zotero 未返回本机附件地址，HTTP{response.status_code}")
    file_url = urlsplit(response.headers["Location"])
    if file_url.scheme != "file" or file_url.netloc not in ("", "localhost"):
        raise ValueError("zotero返回的不是本机文件地址")
    path = Path(unquote(file_url.path))
    return {**source, "attachment_key": canonical_key}, path

def read_pdf_attachment(
        item_key: str,
        attachment_key: str,
) -> tuple[dict[str, object], bytes]:
    """Read a local PDF attachment and return its source metadata and raw bytes."""
    source, path = resolve_pdf_attachment(item_key, attachment_key)
    return source, path.read_bytes()
    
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
    fingerprint = sha256(content).hexdigest()
    if bbox is not None and pdf_sha256 is None:
        raise ToolError("截图时必须提供PDF指纹")
    if pdf_sha256 is not None and pdf_sha256 != fingerprint:
        raise ToolError("PDF指纹不一致，不能使用旧的截图坐标")
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ToolError("该PDF需要密码")
        if not 1 <= pdf_page <= document.page_count:
            raise ToolError("PDF页序超出范围")
        page = document[pdf_page - 1]
        if bbox is None:
            scale = min(2.0, 1800 / max(page.rect.width, page.rect.height))
            pixmap = page.get_pixmap(
                matrix = pymupdf.Matrix(scale, scale),
                alpha = False,
                annots = False,
            )
        else:
            if not all(isfinite(value) for value in bbox) or dpi < 72:
                raise ToolError("bbox坐标必须有限，dpi必须至少为72")
            if page.rotation != 0:
                raise ToolError("暂不支持裁剪旋转页")
            clip = pymupdf.Rect(bbox)
            if clip.is_empty or not page.rect.contains(clip):
                raise ToolError("裁图区域必须非空且完全位于页面内")
            pixel_rect = (clip*pymupdf.Matrix(dpi/72, dpi/72)).irect
            if max(pixel_rect.width, pixel_rect.height) > 2048:
                raise ToolError("裁图任一边不能超过2048像素")
            pixmap = page.get_pixmap(
                clip = clip,
                dpi = dpi,
                alpha = False,
                annots = False,
            )
        png = pixmap.tobytes("png")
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
    return [
        TextContent(type = "text", text = json.dumps(metadata, ensure_ascii = False)),
        ImageContent(
            type = "image",
            mime_type = "image/png",
            data = b64encode(png).decode("ascii"),
        ),
    ]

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
    if not markdown.strip() or not model.strip():
        raise ValueError("转写内容和模型名称不能为空")
    # 复用附件读取，并确认转写对应同一个 PDF 版本。
    source, content = read_pdf_attachment(item_key,attachment_key)
    if sha256(content).hexdigest() != pdf_sha256:
        raise ValueError("PDF指纹不一致，不能保存到这个来源")
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("该PDF需要密码")
        if not 1 <= pdf_page <= document.page_count:
            raise ValueError("PDF页序超出范围")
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
    output_dir = CORPUS_DIR.parent / "visual_pages"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{visual_id}.json"
    try:
        # x 模式只允许新建，不覆盖已有文件。
        with output_path.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
        status = "created"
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
    fingerprint = sha256(content).hexdigest()
    matches = []
    folder = CORPUS_DIR.parent / "visual_pages"
    for path in sorted(folder.glob("*.json")):
        visual_id = path.stem
        if len(visual_id) != 64 or any(c not in "0123456789abcdef" for c in visual_id):
            raise ValueError("visual_id必须是64位小写十六进制指纹")
        cache_content = path.read_bytes()
        if sha256(cache_content).hexdigest() != visual_id:
            raise ValueError("转写文件内容与指纹不一致")
        record = json.loads(cache_content)
        if not isinstance(record, dict):
            raise ValueError("转写记录应为字典")
        if record.get("schema_version") != 1 or record.get("source_kind") != "visual_transcription":
            raise ValueError("不支持转写记录格式")
        markdown = record["markdown"]
        if not isinstance(markdown, str):
            raise ValueError("markdown应为字符串")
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
    return {
        "status": "hit" if matches else "miss",
        "pdf_sha256": fingerprint,
        "pdf_page": pdf_page,
        "model": model,
        "matches": matches,
    }

def build_pdf_corpus(
    item_key: str,
    attachment_key: str,
) ->dict[str, object]:
    """保存整篇本机 PDF 的逐页原文和句子位置，不覆盖已有文件。"""
    # 整篇处理使用同一次读取取得的 PDF 字节。
    source, pdf_path = resolve_pdf_attachment(item_key, attachment_key)
    stat = pdf_path.stat()
    cache_key = {
        "version": 1,
        "file": [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns],
        "title": source["title"],
        "doi": source["doi"],
        "pymupdf": pymupdf.VersionBind,
        "nltk": nltk.__version__,
    }
    ref_path = CORPUS_DIR.parent / "corpus_refs" / (
        f'{source["item_key"]}--{source["attachment_key"]}.json'
    )
    try:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        ref = None
    if isinstance(ref, dict) and ref.get("cache_key") == cache_key:
        summary = ref["summary"]
        corpus_path = CORPUS_DIR / f'{summary["corpus_id"]}.json'
        if corpus_path.is_file():
            return {**summary, "status": "reused", "corpus_path": str(corpus_path)}
    content = pdf_path.read_bytes()
    pages = []
    sentence_count = 0
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("该PDF需要密码")
        for page_number, page in enumerate(document.pages(), start=1):
            text = page.get_text("text")
            if not isinstance(text, str):
                raise TypeError("PDF 页面必须是字符串")
            sentences = []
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
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode = "w", encoding= "utf-8", dir = ref_path.parent, delete = False
    ) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump({"cache_key": cache_key, "summary": summary}, stream)
            stream.close()
            temp_path.replace(ref_path)
        finally:
            temp_path.unlink(missing_ok=True)
    return summary

