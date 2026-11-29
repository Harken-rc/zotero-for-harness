# DeepSeek Harness × Zotero 文献 RAG 插件：完整改进方案与分步教学开发计划（纯 DSH 零外部模型版）

> **文档用途**：本文件是项目下一阶段的唯一架构蓝图与开发路线图，可直接交给教学 AI（如 GPT）严格按步骤引导开发与学习。
> **更新日期**：2026-11-20（已彻底取消 MinerU 方案，全面升级为“纯 DSH 自带多模态模型 + 零外部模型 + 零本地权重”超轻量插件架构）
> **运行环境**：macOS Apple M5（arm64，24 GB 统一内存） · 共享虚拟环境 `/Users/ruochen/Documents/GitHub/.venv`（Python 3.12.9 `arm64`，与 `env.sh`、`deepseek-harness/scratch-plugin/mcp.yml` 一致） · DeepSeek Harness (`dsh` 0.2.2-rc.1)

---

## 0. 给教学 AI（GPT）的强制约束与防跑偏红线

在辅导用户推进本项目时，**必须严格遵守以下 6 条不可妥协的架构与教学红线**：

1. **红线一（彻底淘汰裸文本硬提与单页手工画框）**：
   - **禁止**继续维护、扩展或调用 `read_pdf_page_blocks`、`order_pdf_body_blocks`、`read_pdf_page_boundary`。
   - **禁止**人工测量单篇 PDF 页面像素坐标，**禁止**把任何单篇论文的 `item_key`、`corpus_id`、`pdf_sha256` 或矩形框坐标硬编码进 `SKILL.md` 或代码中。
   - 跨页连续正文和页眉/页脚/水印/图注分离，必须用基于 `PyMuPDF get_text("dict")` 的**全文档通用几何排版清洗算法**解决，对任意期刊 PDF 通用。
2. **红线二（纯 DeepSeek Harness 插件，不是 Zotero 插件）**：
   - 全部功能都在 **DeepSeek Harness (`dsh`)** 内部以标准 `dsh.bundle` 插件 + 本地 Python MCP 服务的形式实现。
   - **不开发**任何 Zotero 客户端插件，也不依赖或修改第三方 Zotero 前端 UI 插件；对本地 Zotero 数据库与附件**严格只读，绝不修改原件**。
3. **红线三（彻底零外部模型、零本地权重、零外部 OCR API）**：
   - **放弃并卸载 MinerU**（不再安装或运行任何 1 GB+ 本地视觉/OCR 权重，也不依赖 MinerU 或其他第三方云端 OCR API）。
   - **禁止**内置任何本地 Embedding 模型（如 `bge-m3`）、本地 Reranker 模型（如 `bge-reranker`）、本地神经 NLP 模型（如 `scispaCy` / `KeyBERT` / `GLiNER`）或本地小语言模型。
   - **一切语义理解、缩写多义消歧、中英术语翻译、检索词改写、双重 5% 滚动相关性打分、公式与图表视觉识别、以及最终回答生成，100% 全部交由 DSH 当前配置的 DeepSeek 多模态模型完成**（用户已确认当前 DSH 模型支持图片输入）。
   - Python 仅负责确定性几何排版、字体/乱码探测、按需局部裁图、确定性索引/匹配与程序化校验，最终插件体积控制在几百 KB。
4. **红线四（沿用共享虚拟环境，保持极简依赖）**：
   - 统一使用现有共享虚拟环境 `/Users/ruochen/Documents/GitHub/.venv`（`source env.sh` 启用）。
   - 核心第三方依赖极简轻巧：`pymupdf`（已装）、`bm25s`、`pyahocorasick`、`rapidfuzz`、`jieba`、`mcp`、`pyzotero` 与 Python 内置 `sqlite3`。
5. **红线五（Zotero 读取必须保证 WAL 一致性且保留独立 PDF）**：
   - Step 4 读取本机 `zotero.sqlite` 时，**严禁**直接单文件复制正在运行的 `zotero.sqlite`（会漏掉 SQLite WAL 模式中 `-wal` 里的已提交事务）；必须使用一致快照方式（如只读连接配合 `sqlite3.Connection.backup()` 或同目录一致快照）。
   - **严禁**把所有 `attachment` 一刀切过滤：用户的 Zotero 文库（首批 201 条 → 后续几千篇）中包含无父书目条目的**独立顶层 PDF**，必须分别保留书目条目、子附件与独立 PDF。
6. **红线六（小步教学推进）**：
   - 严格遵守 `RAG_DESIGN.md` 第 11 节：按 **“小概念 → 清晰输入输出示例 → 用户亲手在终端运行 → 核对真实输出 → 进入下一步”** 推进。
   - 每次只落地 1 个小步骤，禁止一次堆出数百行未验证代码，禁止为了绕过单个样本写特判补丁。

---

## 1. 项目现状盘点、DSH 能力核实与历史 Bug 清单

### 1.1 已完成且应保留的资产

| 现有文件 | 已完成内容与价值 | 后续定位 |
| :--- | :--- | :--- |
| `RAG_DESIGN.md` | 完整的系统约束、反幻觉与引用核查原则、空间物理坐标系/条件分歧对照规则、18 项固定验收案例 | 保持为质量验收总纲 |
| `papers/` 与 `rag_corpus/nulls_fourspacecraft/manifest.json` | 12 篇“磁零点识别、四星方法与 MMS 基础”标准测试论文（共 219 页，覆盖 JGR、GRL、PoP、A&A、SSR 等多种期刊排版） | Phase 1–3 的固定多期刊回归测试集 |
| `deepseek-harness/scratch-plugin/mcp.yml` | 已跑通 DSH 通过 `@deepseek-ai/dsh-mcp-client`（`stdio`）挂载 Python MCP 服务（`mcp__zotero__*`） | Phase 4 正式迁移进 `dsh-zotero-rag/cordis.patch.yml` |
| `deepseek-harness/scratch-plugin/src/my-plugin.ts` | 已验证 DSH Cordis TypeScript 插件最小模板 | Phase 4 演进为 `agent/pre-step` 自动锁词钩子插件 |
| `scratch-service/mcp_server.py` | 已验证 `pyzotero` 读取、摘要术语逐字校验（`validate_term`）、SHA-256 不可变语料思想、句子级 BM25 索引，以及用户独创的**双重 5% 滚动评分状态机**（`accept_expansion` 及 session 机制） | 拆分为 `zotero_rag/` 模块化代码并清理旧 Bug |

### 1.2 已核实的 DSH 原生看图通道（来自本地 `deepseek-harness` 源码）

经核查本地源码，DeepSeek Harness **原生支持 Python MCP 工具直接返回图片给模型看**，无需任何第三方桥接：
1. **MCP 图片通道**：`deepseek-harness/packages/mcp/mcp-client/src/tools.ts`（L68–71、L342–454）原生接收标准 MCP `ImageContent`（`type: "image"`, `mimeType: "image/png"`, `data: <base64>`），并自动通过 `ctx.attachments` 持久化后送入模型上下文。
   - **严格格式要求（`tools.ts` L362–368）**：`data` 必须是**无换行的标准 canonical base64**（Python 中直接用 `base64.b64encode(png_bytes).decode("ascii")` 即可 100% 通过校验）。
2. **模型视觉能力声明**：`tools.ts` L394 会校验当前路由模型的 `inputModalities` 是否包含 `'image'`。
   - 查看 `.runtime/dsh/profiles/web/cordis.patch.yml`（L20–33），当前 `workbuddy` 提供方未声明 `defaultInput` 或 `input`，`llm-pi-ai` 默认将其视为纯文本 `[text]`。
   - 根据 `deepseek-harness/packages/llm/llm-pi-ai/src/config.ts`（L154–163、L339、L365），只需在 `workbuddy` 配置下补充 `defaultInput: [text, image]`（或为具体支持视觉的模型补充 `input: [text, image]`），DSH 就会正式放行 MCP 返回的图片！

### 1.3 为什么旧方案在 Takagi et al. (2006)（`CM2VIEXE` / `FG6W5T4C`）上失败

在 `.runtime/zotero-rag/corpus/d87b74872da5a41d540092b444d07a2b513ff8ea34ecb75882f0ca5fe0747aca.json` 中暴露了旧版裸 `page.get_text("text")` 的两个缺陷：
1. **文本连续性被破坏**：第 2 页末尾句 27 `"The magnetospheric density varies along the z axis (see Figure 1), as follows,"` 后面立刻被硬插了 `Figure 1. Schematic...`、页脚 `TAKAGI ET AL. 2 of 10` 和 Wiley 下载水印，直到第 3 页开头才接上 `"to create an unstable layer (plasma sheet) sandwiched by stable regions (lobes),"`（第 1→2 页的 `[Otto and` 同样被期刊版权脚切断）。
2. **老期刊自定义数学字体乱码**：早期 AGU/JGR PDF 采用非 Unicode 的自定义 Symbol/Math 字体编码，纯字符提取将分段密度公式提成乱码 `n z ð Þ ¼ 0:25N0 0 < jzj < H 0:25N0 1 þ 2a \u0007 0:5 ... 8 < :`，且把 $\theta \to q$、$\pi \to p$、$\lambda \to l$、$\approx \to \text{\u0001}$、$\times \to \text{\f}$。
   - **新解法直击要害**：`PyMuPDF` 的 `get_text("dict")` 能直接读出每个 span 的**字体名称与坐标**，自动识别这些数学字体/控制字符乱码并打标 `needs_visual = true`；命中时由 `page.get_pixmap(clip=rect, dpi=200)` 在 0.05 秒内局部裁成 PNG 交给 **DSH 自己的 DeepSeek 视觉模型**直接看懂并缓存 LaTeX！

### 1.4 `scratch-service/mcp_server.py` 中需在重构时一并修复的 5 个小 Bug

1. **L207**：`list_pdf__attachments` 函数名多了双下划线（统一改为单下划线）。
2. **L390–L433**：`read_pdf_page` 调用 `read_pdf_attachment()` 之后又重复执行了一遍 `zot.item` + HTTP 302 + `read_bytes()`；且 `L428` 在检查 `pdf_page > page_count`（`L430`）之前就执行了 `document[pdf_page-1].get_text("text")`，越界会直接抛 `IndexError`。
3. **L538–L556**：`search_pdf_page` 中 `nodes` 仅在 `if chunks:` 内定义，遇到空白页会导致 `L555` 触发 `UnboundLocalError`。
4. **L134**：`validate_term` 返回键名误写为 `"source_file"`（其余工具为 `"source_field"`）；**L768 / L785**：`start_expansion_session` 返回字典重复写了两次 `"corpus_id"`；**L706** 十六进制字符表顺序误写为 `"0123456789abcedf"`；**L1083** 报错信息拼写错误 `"cirpus_id"`。
5. **L57 / L689–L1000**：`expansion_session` 仅存在无上限内存字典中，且每扩 1 句需要 1 次完整 LLM 工具调用（单条命中需 6~8 轮往返），多文献场景下过慢，需升级为第 3.5 节的“批量梯子版”。

---

## 2. 最终超轻量技术栈（彻底零外部模型 · 零本地权重）

| 系统环节 | 选用开源库 / 算法 | 本地模型权重 | 承担职责 |
| :--- | :--- | :--- | :--- |
| **DSH 插件壳与自动触发** | `deepseek-harness` 原生 `dsh.bundle` + Cordis `agent/pre-step` 钩子 + `@deepseek-ai/dsh-mcp-client` | **0** | 提问时自动运行 Python 关键词与术语锁定并 `agent.inject()` 注入当轮上下文；托管 Python MCP Server 与全局 `SKILL.md` |
| **Zotero 只读高速同步** | Python 内置 `sqlite3`（WAL 一致快照，参考 `ZotPilot` / `zotero-mcp`）+ `pyzotero` 本地 API 兜底 | **0** | 毫秒级扫完几百~几千篇元数据、摘要、标签、分类、子附件与独立顶层 PDF，按 `dateModified` + `pdf_sha256` 增量更新 |
| **持久化与词法存储** | Python 内置 `sqlite3` + **SQLite FTS5** | **0** | 单文件 `.runtime/zotero-rag/zotero_rag.sqlite` 存储元数据、覆盖状态、多义术语对照库、术语共现表、摘要 FTS5 索引 |
| **PDF 连续正文与版面分离** | **`PyMuPDF` (`get_text("dict")`) 通用几何版面清洗器**（已安装，无需新装重依赖） | **0** | ① 跨页重复坐标带自动去页眉/页脚/水印；② X 轴投影自动双栏排序；③ 图注/表格剥离到独立 `assets`；④ 跨页断句与断词自动缝合；⑤ 数学字体/控制字符自动打标 `needs_visual` + 精确 `bbox` |
| **公式与图表视觉识别** | **`PyMuPDF` (`page.get_pixmap(clip=...)`) 局部裁图 + DSH 原生 MCP `ImageContent` → DSH 自带 DeepSeek 视觉模型** | **0** | 仅当命中 `needs_visual` 公式或需看 `Figure/Table` 原图时，0.05 秒裁出局部 PNG 交给 DSH 模型读出精准 LaTeX / 图表数据，并回写缓存（看一次、永久复用）；扫描版 PDF 按页兜底 |
| **摘要缩写抽取与术语建库** | **纯 Python Schwartz-Hearst 算法**（~80 行确定性括号对齐规则）+ **DSH DeepSeek 批处理** + `validate_term` | **0** | 安装建库时 1 秒抽全库摘要 `全称 (缩写)`；再由 DeepSeek 分批（10~15 篇一组）补无缩写专业词与中文译名，经逐字核验落库 |
| **每次提问关键词与关联词锁定** | **[`pyahocorasick`](https://github.com/WojciechMula/pyahocorasick)** + **[`rapidfuzz`](https://github.com/rapidfuzz/RapidFuzz)** + **`jieba`**（注入术语库词典）+ SQLite 共现表 | **0** | < 5 ms 完成：精确命中术语库中/英/缩写词 → 编辑距离模糊纠错（≤3 字符短缩写禁模糊）→ 拉取高频共现关联词 → 输出多义缩写候选与例句供 DeepSeek 消歧 |
| **跨库路由与单篇检索** | **SQLite FTS5** + **[`bm25s`](https://github.com/xhluca/bm25s)** + **RRF 倒数排名融合**（直接用 `bm25s`，去除 LlamaIndex 臃肿封装） | **0** | 阶段 1：术语来源倒排 + 摘要 FTS5 融合路由出 Top-K 篇候选 PDF；阶段 2：在单篇 `corpus_v2` 连续正文流上跑句子级 `bm25s` 命中种子句 |
| **单篇上下文滚动扩展** | **用户独创双重 5% 滚动评分机制（升级为批量梯子版）** | **0**（100% DeepSeek 打分） | 保持双重 5% 数学约束与 `topic_relation`/`added_value` 门控完全不变，将每条命中 6~8 轮工具往返压缩为 **1 轮批量递进打分 + Python 严格逐级截断** |
| **引文与证据核查** | 借鉴 **[`PaperQA2`](https://github.com/Future-House/paper-qa)** 思路，Python 确定性校验 | **0** | 核验回答引用的 `item_key`、起止页码、连续原文是否 100% 真实存在于对应 `corpus_v2` 缓存（区分原文文本与视觉校准结果） |

---

## 3. 核心架构与数据契约（开发前统一标准）

### 3.1 端到端数据流

```text
[安装建库 & 增量同步 — 秒~分钟级，彻底零本地模型权重]
  本机 zotero.sqlite (WAL 一致只读快照)
    ──► zotero_sync.py ──► zotero_rag.sqlite
          (书目条目 / 子附件 / 独立顶层PDF / 分类 / 标签 / 覆盖状态 / FTS5摘要索引)
    ──► glossary_builder.py:
          (1) 纯 Python Schwartz-Hearst 1 秒抽全库缩写对 (全称 ↔ 缩写 + 原句)
          (2) DSH DeepSeek 分批补全无缩写专业词与中文名 + validate_term 逐字核验
          (3) SQLite 统计摘要术语共现矩阵 (用于找关联关键词)
        ──► 术语多义对照库 (支持一缩多义、一词多译，关联来源 item_key 列表)

[每次向 DeepSeek 提问 — 纯 DSH 插件自动触发]
  用户问题 (中/英)
    ──► DSH agent/pre-step 钩子自动调 Python query_analyzer.py (<5ms):
          Aho-Corasick 精确匹配 + RapidFuzz 模糊纠错 + 共现关联词扩展
    ──► 将【锁定关键词 + 关联词 + 多义缩写各义项及例句】注入当轮上下文
    ──► DeepSeek 结合完整问题完成缩写消歧，生成最终英文检索词与可选范围过滤
    ──► retriever.py 跨库路由 (术语倒排命中 PDF + 摘要 FTS5/BM25，RRF 融合)
    ──► 锁定 Top-K 篇候选 PDF (例如 3~8 篇)

[毫秒级按需几何解析 + 连续正文滚动深挖 + 按需看图读公式]
  对每篇候选 PDF 查 pdf_sha256 缓存:
    - 未缓存 ──► PyMuPDF 通用几何清洗 (几十毫秒!) ──► 双轨 corpus_v2 落盘缓存
    - 已缓存 ──► 毫秒级直接读取 corpus_v2
  单篇检索与滚动扩展:
    - bm25s 在轨道 1（跨页连续正文句子流）命中种子句 s[i]
    - prepare_rolling_ladder 打包 s[i] 及前 3 句/后 3 句（含跨页页码、章节边界、needs_visual 标记、asset_refs）
    - DeepSeek 1 轮提交递进评分 ──► Python 严格按双重 5% 规则逐级截断，锁定最优连续证据窗
    - 若证据窗内有 needs_visual=true（乱码公式）或需核对 Figure/Table:
        ──► DeepSeek 调用 render_pdf_region 拿到局部高清 PNG，直接看图读出准确公式/图表
        ──► 可调用 save_visual_transcription 将核准 LaTeX 写回 corpus_v2 缓存，下次直接复用
    - citation_verifier.py 校验出处与连续引文 ──► DeepSeek 生成限库、标注条件与分歧的回答
```

### 3.2 双轨 PDF 语料契约（`corpus_v2`，按 `pdf_sha256` 缓存）

存储路径：`.runtime/zotero-rag/corpus_v2/<pdf_sha256>.json`

**由 `zotero_rag/pdf_parser.py`（纯 `PyMuPDF get_text("dict")` 通用几何算法）清洗生成：**
1. **跨页自动过滤噪声（零单页硬编码）**：
   - 收集整篇所有页的块级文本与归一化相对坐标 `(x0/W, y0/H, x1/W, y1/H)`；
   - 位于页面顶部/底部/侧边边缘带（如 `y < 0.08*H`、`y > 0.90*H` 或旋转 90° 侧边文字），且在多页重复出现或匹配页码/期刊页眉/下载版权模式（如 `Downloaded from ...`、`Copyright ...`、`X of Y`）的块自动归入 `discarded`，不进正文。
2. **自动分栏排序（支持单栏、双栏、首页通栏+双栏混排）**：
   - 将块分为**跨栏宽块**（宽度 > `0.62*W`，如标题、摘要、通栏图表）和**窄栏块**；
   - 窄栏块按 X 投影中缝划分为左栏与右栏，跨栏宽块自然切分上下区域，每区域内严格按“先左栏从上到下、再右栏从上到下”排序。
3. **轨道 2（独立图表旁白 `assets`）**：
   - 识别以 `Figure \d+` / `Fig\. \d+` / `Table \d+` 开头的图注/表注块，以及与 `page.get_images()` / 密集矢量绘图区重叠的图内标签文字，剥离出正文流并按编号存入 `assets`（保留精确 `pdf_page` 和 `bbox`，供后续 `render_pdf_region` 直接截原图给 DeepSeek 看！）。
4. **轨道 1（跨页连续正文流 `body_sentences`）**：
   - 行尾断词修复（`magneto-\npause` → `magnetopause`，保留合法复合词如 `3-D`、`four-point`、`field-aligned`）；
   - **跨页断句缝合**：页 $p$ 最后一个正文块若不以句末标点（`. ? !`）结尾且页 $p+1$ 第一个正文块为正文续接（如 Takagi 2006 第 2 页末尾 `"...as follows,"` 接第 3 页开头 `"to create an unstable layer..."`），合并为连续段落后再分句，**同时记录 `page_start`、`page_end` 和双页 `bboxes`**；
   - **数学字体与乱码自动探测**：检查每个 span 的 `font`（如 `Symbol`、`MT-Extra`、`CMMI`、`CMSY`、`Math` 等）及控制字符/私用区/异常高位拉丁符号比例（如 `\u0001`、`\u0007`、`\f`、`ð Þ ¼`），一旦触发则标记 `needs_visual: true`、`visual_reason`，并记录该句/公式块的精确合并 `bboxes`（可适当向外扩 8–12 pt 留白，确保截屏完整不切边！）；
   - **纯扫描页检测**：若某页 `has_text == false`（无可提取文字层但包含整页图片），记入 `scanned_pages`，提问时直接按页渲染 PNG 给 DSH 视觉模型读取。

```json
{
  "schema_version": 2,
  "parser": "pymupdf-geometric-v2",
  "pymupdf_version": "1.28.x",
  "pdf_sha256": "<64位hex>",
  "page_count": 10,
  "scanned_pages": [],
  "body_sentences": [
    {
      "sentence_id": 58,
      "section_title": "2. Simulation Model",
      "is_section_start": false,
      "page_start": 2,
      "page_end": 3,
      "text": "The magnetospheric density varies along the z axis (see Figure 1), as follows, to create an unstable layer (plasma sheet) sandwiched by stable regions (lobes), [formula_block_raw]",
      "needs_visual": true,
      "visual_reason": ["math_font:MTSY", "control_chars"],
      "visual_latex": null,
      "visual_verified_at": null,
      "asset_refs": ["Figure 1"],
      "bboxes": [
        {"pdf_page": 2, "bbox": [310, 710, 550, 746]},
        {"pdf_page": 3, "bbox": [55, 50, 305, 165]}
      ]
    }
  ],
  "assets": {
    "Figure 1": {
      "asset_type": "figure",
      "pdf_page": 2,
      "caption": "Figure 1. Schematic of the simulation system...",
      "caption_bbox": [60, 410, 301, 485],
      "region_bbox": [55, 45, 305, 490]
    }
  }
}
```

### 3.3 按需截屏与视觉校准缓存 MCP 工具契约

1. **`render_pdf_region(item_key, attachment_key, pdf_page, bbox, dpi=200)`**：
   - 安全只读打开对应 PDF（校验 `pdf_sha256` 与附件归属）；
   - 用 `page.get_pixmap(clip=pymupdf.Rect(bbox), dpi=dpi)` 渲染局部 PNG（限制最大单边像素如 `<= 2048` 避免浪费 token）；
   - 返回两块内容：`TextContent`（元信息：`item_key`、`pdf_sha256`、`pdf_page`、`bbox`）+ 标准 `ImageContent`（`mimeType="image/png"`, `data=base64.b64encode(png_bytes).decode("ascii")`）；
   - 也支持 `render_pdf_asset(item_key, attachment_key, asset_key)` 一键截取 `Figure 1` / `Table 1` 原图。
2. **`save_visual_transcription(pdf_sha256, sentence_id, latex_or_text, note="")`**：
   - 当 DeepSeek 看完公式截图并给出准确 LaTeX 后，写回 `corpus_v2` 对应句子的 `visual_latex` 字段，同时**永久保留原始 `text` 和 `bboxes` 不覆盖**，便于随时复核；下次检索命中同一句时直接返回已核准的 `visual_latex`，不再重复传图。

### 3.4 SQLite 主库表结构契约（`.runtime/zotero-rag/zotero_rag.sqlite`）

1. **`papers`**：`(library_id, item_key)` 联合主键；字段含 `item_kind`（`bibliographic` 书目条目 / `standalone_pdf` 无父条目的独立顶层 PDF）、`item_type`, `title`, `authors`, `year`, `journal`, `doi`, `abstract_raw`, `abstract_clean`, `author_keywords_json`, `user_tags_json`, `collections_json`, `date_modified`, `coverage_status`（`metadata_only` / `abstract_only` / `pdf_ready` / `pdf_cached` / `standalone_pdf` / `scanned_pdf` / `pdf_missing` / `parse_failed`）。
2. **`attachments`**：`attachment_key` 主键，关联 `(library_id, item_key)`（独立顶层 PDF 的 `item_key == attachment_key`）；字段含 `is_standalone`, `filename`, `link_mode`, `local_path`, `pdf_sha256`, `parse_status`, `parse_error`, `corpus_v2_path`, `parsed_at`。
3. **`glossary_terms`**：`term_id` 自增主键；字段含 `english`（规范英文原文）, `english_norm`（小写归一）, `abbr`（可空；**不设唯一约束，天然支持一缩多义**）, `abbr_norm`, `chinese_aliases_json`, `other_aliases_json`, `domain_hint`, `verified_status`（`rule_verified` / `llm_pending` / `user_verified`）, `glossary_version`。
4. **`term_occurrences`**：`(term_id, library_id, item_key, source_field)`；字段含 `evidence_sentence`（逐字验证过的摘要原句）。同一缩写多义时，通过此表精确回溯每种含义分别来自哪些论文。
5. **`term_cooccurrence`**：`(term_id_a, term_id_b, co_doc_count, pmi_score)`——统计摘要中共现的术语对，零模型实现“关联关键词”扩展。
6. **`papers_fts`**：SQLite FTS5 虚拟表，索引 `title` + `abstract_clean` + `author_keywords` + `user_tags`，用于跨几千篇毫秒级词法检索与 RRF 融合。

### 3.5 “批量梯子版”双重 5% 滚动评分工具契约（零小模型 · 1 轮完成）

完整保留用户的核心数学判据（`candidate_score > initial_score * 0.95` 且 `candidate_score > previous_score * 0.95`，且 `topic_relation != "unrelated"` 且 `added_value not in ("redundant", "unrelated")`），将每条命中的交互从 6~8 轮压缩为 **1 轮**：

1. **`prepare_rolling_ladder(pdf_sha256, seed_sentence_id, query, max_each_side=3)`**：
   - 创建带 `session_id`、`revision=0` 和自动过期时间（TTL）的会话；
   - 一次性返回：`seed`（中心句 `s[i]`）、`prev_ladder`（按近到远 `[s[i-1], s[i-2], s[i-3]]` 及累计拼接预览、章节切换标志）、`next_ladder`（按近到远 `[s[i+1], s[i+2], s[i+3]]` 及累计拼接预览、章节切换标志）。
2. **`commit_rolling_scores(session_id, expected_revision, seed_score, prev_evals, next_evals)`**：
   - DeepSeek 在 **1 次工具调用**中提交 `seed_score`，以及按步序排列的 `prev_evals`、`next_evals`（每步含 `candidate_score`, `topic_relation`, `added_value`）；
   - **Python 严格确定性执行滚动状态机**：沿 `previous`（1→2→3）和 `next`（1→2→3）逐步校验双重 5% 约束与语义门控，任一步失败即立刻截断该方向后续所有句子；
   - 返回最终批准的连续证据窗（`start_sentence_id`, `end_sentence_id`, `page_start`, `page_end`, `text`, `visual_targets`（所有 `needs_visual=true` 且尚未缓存 `visual_latex` 的句坐标），关联 `assets` 摘要，以及每步接受/拒绝审计记录）。
3. **`continue_rolling_ladder(session_id, direction, steps=3)`**：仅当某方向 3 步全过且 DeepSeek 判断推导尚未结束时按需续扩（受总步数上限保护）。

---

## 4. 分阶段详细教学与开发路线图（Step 1 – Step 12）

> **执行建议**：让 GPT 严格按以下 12 个小步逐一带你完成。每一步都有明确目标、改动文件和验收标准，前一步跑通后再进下一步。

### Phase 1：打通 DSH 原生看图 + 零模型通用 PDF 解析（Step 1 – Step 3）

#### Step 1：清理环境 + 打通 DSH 看图读公式（10 分钟验证整条路线的核心前提）
- **环境清理**：`source ./env.sh` 后先卸载刚才试装的 `mineru`（及多余无用大包，验证 `pip check` 通过），保持 `/Users/ruochen/Documents/GitHub/.venv` 轻量干净。
- **开启 DSH 视觉声明**：在 `.runtime/dsh/profiles/web/cordis.patch.yml` 的 `workbuddy` 提供方中补充 `defaultInput: [text, image]`（按 `llm-pi-ai/src/config.ts` 规范）。
- **最小验证工具**：编写一个最小 MCP 工具 `render_pdf_region(item_key, attachment_key, pdf_page, bbox, dpi=200)`，返回标准 canonical base64 PNG `ImageContent`。
- **验收标准**：在 DSH 中直接调用该工具截取 Takagi 2006（`CM2VIEXE` / `FG6W5T4C`）第 3 页左上方的分段密度公式 $n(z)$ 区域，**亲眼确认 DSH 里的 DeepSeek 模型能够直接收到图片并准确读出完整的分段 LaTeX 公式**（核对原 PDF 系数 `0.25 N_0`、`\alpha`、`\sin(\pi(z/H - 1.5))`、分段区间 `0 < |z| < H`、`H < |z| < 2H`、`2H < |z|` 全部无误）。

#### Step 2：编写 `zotero_rag/pdf_parser.py`（纯 `PyMuPDF get_text("dict")` 通用几何双轨解析）
- **目标**：用通用几何算法彻底替换裸 `get_text("text")`，生成第 3.2 节定义的 `corpus_v2` JSON 并按 `pdf_sha256` 永久缓存。
- **核心模块**：
  1. 跨页统计自动剔除页眉、页脚、页码与边缘下载水印；
  2. 跨栏宽块 + X 轴投影中缝自动双栏阅读顺序重排；
  3. 图注（`Figure/Fig.`）与表格（`Table`）剥离进轨道 2 `assets`（并保留 `region_bbox`）；
  4. 行尾连字符断词修复 + 跨页未完句自动缝合 + NLTK Punkt 分句（补充物理常见缩写 `e.g`, `i.e`, `Fig`, `Eq`, `et al`, `vs`, `approx`, `Ref`, `Sec`）；
  5. 数学字体/控制字符乱码自动探测（打标 `needs_visual` + 合并精确 `bboxes`）与扫描版无文字页探测（`scanned_pages`）。
- **验收标准**：用**同一份零硬编码代码**一次跑通 **Takagi 2006** + `papers/` 中至少 4 篇不同期刊论文（`Fu 2015` JGR、`Fu 2019` GRL、`Parnell 1996` PoP、`Burch 2016` SSR）：
  - Takagi 2006 第 2→3 页断句完整缝合，不再混入 Figure 1 图注与 Wiley 水印，`page_start=2, page_end=3`；
  - 第 3 页分段公式所在句自动被标为 `needs_visual=true` 且 `bboxes` 精确覆盖公式；
  - `assets["Figure 1"]` 独立可查；
  - 单篇解析耗时在百毫秒级。

#### Step 3：重构单篇检索、清理 `mcp_server.py` 5 处旧 Bug、跑通端到端跨页公式问答
- **目标**：将核心能力迁入模块化目录 `zotero_rag/`，彻底告别旧版 PyMuPDF 补丁。
- **核心改动**：
  1. 修复第 1.4 节列出的 5 个旧 Bug；
  2. **彻底删除** `read_pdf_page_blocks`、`order_pdf_body_blocks`、`read_pdf_page_boundary` 及 `.runtime/dsh/skills/zotero-paper-qa/SKILL.md` 中的所有单页手工坐标硬编码；
  3. 单篇句子级检索直接使用轻量化 `bm25s`（建索引于 `corpus_v2` 的 `body_sentences`，按 `pdf_sha256` 缓存）；
  4. 接入 `render_pdf_region`、`render_pdf_asset` 与 `save_visual_transcription`（看一次公式缓存一辈子）。
- **验收标准**：在 DSH 中问 Takagi 2006“磁层密度如何沿 z 轴设置？具体公式是什么？为什么要这样设置？”，**零手工坐标、零外部模型**，DSH 通过 BM25 命中跨页连续句 → 看到 `needs_visual=true` 自动截公式图读出准确 LaTeX 并写入缓存 → 给出完整答案与第 2–3 页精确出处；第二次再问同一问题时直接命中已缓存的 `visual_latex`，不再重复截屏。

---

### Phase 2：Zotero 一致快照只读同步 + 术语库对照 + 关键词锁定（Step 4 – Step 6）

#### Step 4：编写 `zotero_rag/db.py` 与 `zotero_rag/zotero_sync.py`
- **目标**：实现面向 Zotero 全库（首批 201 条 → 后续几千篇）的只读一致同步与增量状态管理。
- **核心逻辑**：
  1. **WAL 一致只读快照**：通过只读连接配合 `sqlite3.Connection.backup()` 导出临时一致快照（或同目录完整处理 WAL），确保正在运行 Zotero 桌面端时既不锁库也不丢最新事务，100% 不改动原库；
  2. **完整区分三类条目**：排除回收站、`note` 和 `annotation`，分别保留 ① 普通书目条目（标题、作者、年份、DOI、摘要、区分作者关键词与用户标签、所属分类树）；② 子 PDF 附件；③ **无父条目的顶层独立 PDF（`standalone_pdf`）**；
  3. 写入 `zotero_rag.sqlite` 并增量刷新 `papers_fts`（FTS5 索引），准确标注每条文献的 `coverage_status`。
- **验收标准**：在你的真实 Zotero 201 条文库上运行全量同步 + 无改动增量同步，验证全量耗时 < 1 秒、增量零冗余重写、独立顶层 PDF 完整保留、多分类条目不重复入库、回收站条目正确排除。

#### Step 5：编写 `zotero_rag/glossary_builder.py`（零本地模型的术语库与多义缩写对照）
- **目标**：基于全库摘要与作者关键词建立可溯源、支持一缩多义的术语对照库。
- **核心逻辑**：
  1. **第一遍（纯 Python Schwartz-Hearst 算法，0 费用）**：1 秒扫完全库摘要，提取所有显式 `Long Form (SF)` / `SF (Long Form)` 对及原文例句，落库标记 `rule_verified`；
  2. **第二遍（DSH DeepSeek 批处理补全）**：暴露批处理 MCP 工具 `get_unprocessed_abstract_batch(batch_size=12)` 与 `save_validated_terms(batch_results)`，由 DeepSeek 补全无缩写核心专业词组与语境中文译名，Python 强制跑 `validate_term` 逐字核验后落库，支持断点续建；
  3. **多义缩写归并**：同一 `abbr` 对应不同 `english_norm` 时绝不合并（例如 `NS` → `Neutral Sheet` 与 `Navier-Stokes` 分别建独立 `term_id` 并关联各自来源论文）；
  4. **共现关联表计算**：统计同一摘要中共现的术语对，写入 `term_cooccurrence`。
- **验收标准**：先在 12 篇测试集 + 真实文库子集跑通，确认 `FOTE`、`PI`、`EDR`、`KHI`、`MRA`、`NS` 等全量入库，且故意构造的一缩多义样例能清晰分离不同义项和来源论文。

#### Step 6：编写 `zotero_rag/query_analyzer.py`（每次提问 < 5ms 锁定关键词与关联词）
- **目标**：实现每次提问必跑的确定性关键词锁定与多义消歧准备引擎。
- **核心逻辑**：安装极轻量纯算法库 `pyahocorasick`、`rapidfuzz`、`jieba`：
  1. 从 `zotero_rag.sqlite` 加载术语表，构建中/英/缩写 `Aho-Corasick` 自动机，并把术语中文名注入 `jieba` 词典；
  2. 收到问题后 < 5 ms 完成：精确匹配 → 对长度 ≥ 4 未命中词用 `rapidfuzz` 做拼写模糊匹配（**≤ 3 字符短缩写禁止模糊匹配**）→ 查 `term_cooccurrence` 拉取 Top-N 关联关键词 → 若缩写命中多个 `term_id`，打包全部候选义项（全称、中文名、例句、来源论文数）交由 DeepSeek 消歧。
- **验收标准**：测试中文提问、英文提问、拼写错误提问、含多义缩写提问，确认耗时 < 10 ms、结果可追溯、短缩写不误撞。

---

### Phase 3：跨库路由 + 批量梯子滚动评分 + 引文核查（Step 7 – Step 9）

#### Step 7：编写 `zotero_rag/retriever.py`（跨库 RRF 路由 + 毫秒级按需解析）
- **目标**：根据 DeepSeek 消歧后的术语与检索词，精准锁定 Top-K 篇候选 PDF 并按需完成几何解析与种子句初筛。
- **核心逻辑**：
  1. **双路召回 + RRF 融合**：路 A（术语倒排 `term_occurrences`，按核心术语权重计分）+ 路 B（摘要与标题 `papers_fts` FTS5 BM25 兜底），经 RRF（$k=60$）融合输出 Top-K 篇候选论文（默认 K=5~8），支持按 Zotero 分类/标签/指定条目过滤，并如实报告每篇的 `coverage_status`；
  2. **按需毫秒级解析与单篇初筛**：对命中的候选 PDF 检查 `pdf_sha256` 缓存，未缓存的现场跑 `pdf_parser.py`（几十毫秒完成！）并落盘，随后用 `bm25s` 返回各篇 Top-M 种子句命中。
- **验收标准**：在完整多方向文库中提问空间物理问题（如“如何用 FOTE 方法量化磁零点识别质量？”），准确将 Fu (2015) / Fu (2019) / Olshevsky (2020) 排进 Top 5，耗时 < 1 秒。

#### Step 8：编写 `zotero_rag/rolling_expander.py`（批量梯子版双重 5% 滚动评分）
- **目标**：将原 `mcp_server.py` 的单页逐句滚动升级为**跨页连续 + 单轮批量梯子提交**。
- **核心逻辑**：按第 3.5 节契约实现 `prepare_rolling_ladder`、`commit_rolling_scores`、`continue_rolling_ladder`：
  - 直接在 `corpus_v2.body_sentences` 跨页连续序列上滑动；
  - Python 严格执行双重 5% 约束 + `topic_relation`/`added_value` 门控与单向截断；
  - 返回最终连续证据窗时，自动附带涉及的 `asset_refs` 图注摘要及 `visual_targets`（提示哪些句子含乱码公式可调用 `render_pdf_region` 看原图）；
  - 增加会话 TTL 自动清理防止内存增长。
- **验收标准**：对跨页种子句与长推导段落，验证 1 轮提交即可完成双向滚动扩窗；故意传入跌超 5% 或 `redundant`/`unrelated` 评分时，Python 准确在对应步数截断。

#### Step 9：编写 `zotero_rag/citation_verifier.py` 与 18 项回归验收
- **目标**：把 `RAG_DESIGN.md` 第 3、4、10 节的防幻觉与文献分歧对照要求程序化落地。
- **核心逻辑**：
  1. `verify_citations(citations)` 核查每条引用的 `(item_key, pdf_sha256, page_start, page_end, quote)` 是否真实匹配 `corpus_v2` 原文（或已登记的 `visual_latex`）；
  2. 编写 `tests/eval_12papers.py`，实跑 `RAG_DESIGN.md` 第 10.1 节的全部 18 个验收案例并保存可复现评测报告。
- **验收标准**：18 项案例均有实际运行结果记录，无硬编码作弊。

---

### Phase 4：封装为纯 DeepSeek Harness 组合包插件（Step 10 – Step 12）

#### Step 10：创建标准 DSH 组合包 `dsh-zotero-rag/`
- **参考文档**：`deepseek-harness/docs/user/develop/basic/publish.zh.md` 与 `deepseek-harness/docs/cookbook/extension-cookbook.zh.md`。
- **包结构**：
  - `dsh-zotero-rag/package.json`：声明 `"dsh": { "bundle": { "patch": "./cordis.patch.yml" } }`；
  - `dsh-zotero-rag/cordis.patch.yml`：自动挂载 `@deepseek-ai/dsh-mcp-client`（运行 `/Users/ruochen/Documents/GitHub/.venv/bin/python -m zotero_rag.mcp_server`）与本包 Cordis TS 插件；
  - `dsh-zotero-rag/skills/zotero-rag/SKILL.md`：通用多文献检索、消歧、批量梯子滚动扩窗、按需看公式/图表图、引文核查与冲突对照规范（**零硬编码**）。

#### Step 11：编写 `dsh-zotero-rag/src/index.ts`（`agent/pre-step` 自动锁词钩子 + 命令）
- **目标**：实现“每次向 DeepSeek 提问，插件自动先跑 Python 锁定关键词并查术语库”。
- **核心逻辑**：
  1. 监听 Cordis `agent/pre-step`（遵守 waterfall 协议并调用 `next()`），在用户新问题进入模型前毫秒级调用 `query_analyzer`，将“锁定关键词 + 关联词 + 多义候选表”通过 `agent.inject()` 注入当轮上下文；
  2. 注册 `/zotero-sync`（增量同步 Zotero）、`/zotero-glossary`（继续分批补充术语库）、`/zotero-status`（查看文库覆盖率、缓存数与视觉公式校准统计）用户命令。

#### Step 12：通过 `dsh plugin add` 安装并完成全流程验收
- **操作**：运行 `dsh plugin --profile web add ./dsh-zotero-rag` 装入 DSH profile，检查 `dsh --profile web --dump-config`；归档旧调试目录（`scratch-service/`、`deepseek-harness/scratch-plugin/`）。
- **最终验收**：在 DSH Web 界面中用中文直接提出 3 个真实空间物理研究问题（① 单篇跨页公式细节；② 多篇四星方法对比与条件分歧；③ 库内无支持问题），不手输任何 `item_key` 或 `corpus_id`，验收“提问 → 自动锁词 → 术语对照消歧 → 文库路由 PDF → 按需几何解析 → BM25 + 批量梯子滚动扩窗 → 按需看图读公式 → 校验出处后作答”完整闭环，且整个插件零外部模型权重、总代码体积仅几百 KB。

---

## 5. 目标项目目录结构（重构后）

```text
空间物理agent/
├── RAG_DESIGN.md                    # 既有设计原则与 18 项验收标准
├── IMPLEMENTATION_PLAN.md           # 本文档（唯一架构蓝图与 12 步开发路线图）
├── env.sh                           # 共享环境激活脚本（/Users/ruochen/Documents/GitHub/.venv）
├── papers/                          # 12 篇多期刊固定回归测试论文
├── deepseek-harness/                # DSH 源码（不改动内核）
├── dsh-zotero-rag/                  # 【新增】纯 DSH 插件组合包 (dsh.bundle，几百 KB)
│   ├── package.json
│   ├── cordis.patch.yml
│   ├── src/
│   │   ├── index.ts                 # Cordis 插件：agent/pre-step 自动锁词 + /zotero-* 命令
│   │   └── analyzer-bridge.ts       # 轻量调用 Python query_analyzer
│   └── skills/
│       └── zotero-rag/SKILL.md      # 通用检索、滚动扩窗、看图读公式与引用核查规范
├── zotero_rag/                      # 【重构】模块化 Python 核心引擎（零模型权重）
│   ├── __init__.py
│   ├── config.py                    # 路径（Zotero 目录、.runtime 缓存、SQLite）与参数配置
│   ├── db.py                        # SQLite + FTS5 建表与访问层
│   ├── zotero_sync.py               # WAL 一致只读快照同步（书目/子附件/独立PDF）
│   ├── glossary_builder.py          # 纯 Python Schwartz-Hearst + DeepSeek 批处理术语建库
│   ├── query_analyzer.py            # pyahocorasick + RapidFuzz + jieba + 共现关联词锁定
│   ├── pdf_parser.py                # PyMuPDF 通用几何双轨解析 + 数学字体/乱码探测
│   ├── visual_reader.py             # 按需局部裁图 PNG（canonical base64）+ 视觉校准缓存
│   ├── retriever.py                 # 跨库 RRF 路由 + 毫秒按需解析 + 单篇 bm25s 种子召回
│   ├── rolling_expander.py          # 批量梯子版双重 5% 滚动评分状态机
│   ├── citation_verifier.py         # 引文出处、页序、连续原文程序化核查
│   └── mcp_server.py                # 干净的 MCP 服务入口（暴露上述能力给 DSH）
└── tests/
    ├── test_pdf_parser.py           # Takagi 2006 + 4 篇多期刊论文跨页与乱码探测单测
    ├── test_glossary_query.py       # 多义缩写与模糊匹配单测
    ├── test_rolling_expander.py     # 双重 5% 截断边界单测
    └── eval_12papers.py             # RAG_DESIGN.md 18 项验收自动化评测
```

---

## 6. 附：交给 GPT 开始教学时可直接复制的开场指令

> 把更新后的 `IMPLEMENTATION_PLAN.md` 发给 GPT 时，直接附上下面这段话：
>
> ```text
> 我已经更新了 `IMPLEMENTATION_PLAN.md`，请重新完整阅读最新版（特别是第 0、1、3、4 节）。
> 架构已最终敲定：因为我当前 DSH 配置的 DeepSeek 模型支持传图，我决定彻底放弃 MinerU（不需要 1G+ 本地权重，也不接外部 OCR API），坚持纯 DSH 轻量插件路线——用 PyMuPDF 通用几何清洗解决跨页断句与图注/页脚分离，用字体/乱码探测 + 局部截屏 PNG 直接走 DSH 原生 MCP 图片通道交由 DSH 自带模型读公式并缓存 LaTeX。
> 另外，你的两条关于 Step 4（SQLite WAL 一致快照 + 保留独立顶层 PDF）的建议也已全部写进计划书。
> 现在请严格从最新版 Phase 1 的 Step 1 开始教我：先帮我安全卸载刚装进共享环境 `/Users/ruochen/Documents/GitHub/.venv` 的 `mineru`（清理多余依赖），然后修改 `.runtime/dsh/profiles/web/cordis.patch.yml` 开启 `defaultInput: [text, image]`，并带我写出最小的 `render_pdf_region` 工具实测 DSH 直接看图读懂 Takagi 2006 第 3 页分段密度公式。每次只给一小步，等我运行完贴回输出再继续！
> ```
