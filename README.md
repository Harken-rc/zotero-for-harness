# Zotero for Harness

为 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) 接入本机 Zotero 个人文库的实验性 RAG 插件。通过 MCP 检索 PDF、定位原文，并用 Harness 插件管理证据扩展、工具调用预算和回答引用。

## 已实现

- Zotero 标题、摘要、标签检索及 DOI 精确匹配。
- SQLite FTS5 全库 PDF 关键词索引；优先读取有效的 Zotero 文本缓存，支持增量刷新、条目/集合/标签筛选、正文预览，以及把已确认的全称作为完整短语检索。
- 单篇 PDF 句子级 BM25 检索，返回附件、PDF 指纹、页序、句子和字符位置；检索兼容 PDF 连字和行尾断词，返回的仍是原文，中断留下的半成品索引会自动重建。
- 相邻证据扩展、引用字段校验（兼容 PDF 连字和行尾断词）、按需渲染 PNG 页面或裁图、缓存页面转写。
- 从摘要提取明确写出的英文全称与缩写，保存为本地缩写库，可按缩写查全称，也可按整句问题匹配缩写和全称，保留原文证据和字符下标。
- 接入 Harness 后，每个有用户文字的回合在第一步自动查一次缩写库；查到术语时，把精简候选（缩写、全称、最多两条摘要例句）作为一条上下文消息交给模型。完整回执留在插件内部，注入的文字写入会话日志，可从日志原样重建。

关键词候选和摘要缩写候选都需要进一步核实；缩写候选由模型结合问题选用，程序尚未校验模型最终采用了哪条对应关系。引用校验检查来源与原文是否对应，不能代替对科学结论的判断。向量/混合检索、中英术语映射、扫描件 OCR 和长期会话持久化尚未实现。

## 环境与安装

当前开发环境为 macOS、Python 3.12.9、Node.js 24 和 DeepSeek Harness `0.2.2-rc.1`。其他平台尚未验证。Python 依赖固定在 [requirements.txt](requirements.txt)，需要支持 FTS5 和 JSON 函数的 SQLite。

先打开 Zotero，在设置的 Advanced → General 中启用 **Allow other applications on this computer to communicate with Zotero**，并确保 PDF 已下载到本机。服务使用 `Zotero("0", "user", local=True)`，无需 Zotero 云端 API 密钥；目前面向本机个人文库。

在已有 Python 环境中执行：

```sh
git clone https://github.com/Harken-rc/zotero-for-harness.git
cd zotero-for-harness
python -m pip install -r requirements.txt
```

只连接 MCP 时，客户端配置为 stdio，命令使用安装上述依赖的 Python 绝对路径，参数使用本仓库 `scratch-service/mcp_server.py` 的绝对路径。也可以在仓库根目录手动启动：

```sh
python scratch-service/mcp_server.py
```

该命令等待 MCP 客户端通过标准输入输出通信，不会打开网页。独立 MCP 客户端仅获得 Python 工具；Harness 的回合预算和回答引用钩子需要下一节的 TypeScript 插件。

## 接入 Harness

当前插件仍依赖相邻的 Harness 源码目录，包括 `scratch-plugin/src/my-plugin.ts` 的源码导入。`dsh-zotero-rag/` 是本仓库内的组合包入口，尚未作为独立 npm 包发布，不能只复制这个子目录使用。

以下命令在本仓库根目录执行。首次准备 Harness 时，按上游源码构建流程安装依赖并构建；当前验证的上游提交为 `fcc0ad462172522aaf5c93a7b2e01f6b9f0b0159`。

```sh
git clone https://github.com/deepseek-ai/deepseek-harness.git deepseek-harness
git -C deepseek-harness checkout fcc0ad462172522aaf5c93a7b2e01f6b9f0b0159
pnpm --dir deepseek-harness install
pnpm --dir deepseek-harness run build

export ZOTERO_RAG_ROOT="$PWD"
export ZOTERO_RAG_PYTHON="$(command -v python)"
pnpm --dir deepseek-harness dsh web \
  --patch "$ZOTERO_RAG_ROOT/scratch-plugin/cordis.yml" \
  --patch "$ZOTERO_RAG_ROOT/scratch-plugin/mcp.yml"
```

不要在已经存在的 Harness 目录上重复执行 clone。上游需要的 pnpm 版本以其 `package.json` 为准。模型提供方及凭据在 Harness 中配置，勿写入本仓库。若 profile 已经启用了 `dsh-zotero-rag` 组合包，不要再叠加上面的两个 patch，以免重复注册。

## 首次使用

1. 明确要求调用 `build_zotero_pdf_index` 建立全库关键词索引；以后文库发生变化时再次调用以增量刷新。
2. 用 `search_zotero_pdf_index` 选择 PDF 候选；`item_keys`、`collection_key`、`tag` 同时提供时取交集，空条目列表不匹配任何论文。集合筛选只匹配直接成员，标签匹配完整标签。
3. 对候选调用 `retrieve_pdf` 获取可引用原句。只有需要更多上下文时才扩展证据；图表、公式或不可读文本可用 `render_pdf_page` 查看。

首次使用时还应明确要求调用 `build_zotero_abstract_glossary` 建立摘要缩写库，文库变化后重新调用。接入 Harness 后，插件每回合按问题自动匹配缩写库，模型可把选定的全称通过 `phrases` 传给 `search_zotero_pdf_index`。只连接 MCP 时，可用 `match_zotero_abstract_terms` 按整句问题匹配，或用 `lookup_zotero_abstract_abbreviations` 按缩写查询。

## 数据与隐私

本项目不分发论文 PDF、Zotero 数据库、检索索引或模型凭据。服务通过本机 Zotero API 读取题录和附件，生成的语料、索引及页面转写保存在 `.runtime/zotero-rag/`。这些目录以及 `papers/`、`rag_corpus/`、`env.sh`、`.env` 和依赖目录均被 Git 忽略。

Python 服务不调用语言模型；连接 Harness 后，工具返回的题录、原文片段和页面图像可能发送给所选模型提供方。请只处理你有权读取和发送的文献。不要将本机 Zotero API 或 MCP 服务直接暴露到公网。

## 验证与贡献

离线回归使用合成题录、临时 PDF 和临时 SQLite 索引，不需要打开 Zotero，也不调用模型：

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q -p no:cacheprovider tests/test_zotero_service.py
node deepseek-harness/node_modules/typescript/bin/tsc -p scratch-plugin/tsconfig.json
node --test tests/test_citations.mts tests/test_glossary_context.mts tests/test_glossary_precheck.mts
pnpm --dir deepseek-harness exec node --import tsx/esm --test --test-timeout=10000 ../tests/test_glossary_replay.mts
```

TypeScript 检查和后两条命令需要已安装依赖的 Harness 源码目录。最后一条在内存中运行真实的 Harness 循环，模型和工具都用脚本数据代替，核对注入的术语消息在模型请求、会话日志和日志重建三处一致；不连接 Zotero，也不调用模型。离线测试不能证明真实文库召回质量或模型回答正确性。提交问题或 PR 时，请提供版本、脱敏后的最小复现和相关测试结果；勿附带真实凭据、完整文库或无权分享的论文全文。

## 目录与许可

- `scratch-service/`：Python MCP、PDF 处理、关键词索引和证据管理。
- `scratch-plugin/`：Harness 工作流、调用预算、引用校验及术语预查注入。
- `dsh-zotero-rag/`：组合包元数据和工作流入口，依赖上述目录。
- `RAG_DESIGN.md`：设计及历史验证记录。
- `IMPLEMENTATION_PLAN.md`：开发路线和学习记录，包含未实现方案，不代表当前功能清单。
- `read_pdf.py`、`zotero_rag/read_zotero.py`：早期本机实验脚本，包含样本路径或条目 Key，不属于服务启动入口。

本仓库代码按 [MIT License](LICENSE) 许可。DeepSeek Harness 和 Python/JavaScript 依赖分别遵循各自许可证；文献内容的权利不随本代码许可证授予。
