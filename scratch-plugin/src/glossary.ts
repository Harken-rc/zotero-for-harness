// 本文件只整理术语工具的结构化回执，不执行工具，也不修改消息或回合状态。
// 调用方下一步把返回值保存到当前 agent 的回合状态，再决定是否追加 text。
// 试验上限按 JavaScript 字符串长度计数，不是 token 数；包含说明文字和 JSON。
// export 让测试文件也能导入这个常量来检查边界；以后调整上限只改这一处。
export const GLOSSARY_CONTEXT_MAX_CHARS = 6000

// interface 只描述对象有哪些字段和类型，运行时不存在；export 让 my-plugin.ts 能导入它。
// readonly 表示字段创建后不能再赋值，防止调用方改动已登记的回执。
export interface GlossaryContext {
    readonly turn: number
    // 竖线表示“三选一”：status 只能是这三个字符串之一。
    readonly status: 'matched' | 'no_match' | 'missing'
    readonly reason: string
    // 完整回执和编号对应的完整候选只用于追溯，不直接序列化给模型。
    // Record<string, unknown> 是键为字符串、值类型未知的对象；Readonly<...> 让它的字段都不能改。
    // ReadonlyMap 是不能增删的 Map，键是候选编号，值是对应的完整候选。
    readonly receipt: Readonly<Record<string, unknown>>
    readonly candidatesById: ReadonlyMap<string, Readonly<Record<string, unknown>>>
    // 精简文字实际列出的编号；完整登记表仍保留全部候选，后续采用校验需检查此集合。
    // ReadonlySet 是不能增删的 Set：Set 里每个值只出现一次，用 has 判断某个编号在不在里面。
    readonly shownCandidateIds: ReadonlySet<string>
    // 没命中或缺库时为 undefined，调用方不能为它创建注入消息。
    readonly text: string | undefined
}

// 接收任意值，确认它是普通对象（不是 null、不是数组）后原样返回；否则抛出 TypeError。
/** Read an object from a structured glossary receipt. */
function readGlossaryObject(value: unknown): Record<string, unknown> {
    if (value === null || typeof value !== 'object' || Array.isArray(value)) {
        throw new TypeError('Glossary receipt must contain objects.')
    }
    // as 只告诉 TypeScript 按对象读取它，运行时不做任何转换。
    return value as Record<string, unknown>
}

// 接收 Python 工具的结构化回执和当前回合号，返回上面的 GlossaryContext。
/** Prepare a compact model context and a turn-scoped candidate registry. */
export function prepareGlossaryContext(value: unknown, turn: number): GlossaryContext {
    // 接收 Python 的 structuredContent，不接收 MCP 外层包装或错误文本。
    // 校验失败交给下一步调用方记录为工具结果错误，不冒充 no_match。
    // Number.isSafeInteger 排除小数、NaN 和过大的数；Harness 的回合号从 1 开始。
    if (!Number.isSafeInteger(turn) || turn < 1) {
        throw new TypeError('Glossary turn must be a positive safe integer.')
    }
    const receipt = readGlossaryObject(value)
    // 解构赋值：一次取出 receipt 的三个字段，等价于 const status = receipt.status 等三行。
    const { status, reason, matches } = receipt
    if (
        receipt.source_kind !== 'zotero_abstract_terms' || receipt.source_field !== 'abstract'
        || typeof receipt.question !== 'string' || typeof reason !== 'string'
        || !Array.isArray(matches) || receipt.match_count !== matches.length
        || (status !== 'matched' && status !== 'no_match' && status !== 'missing')
    ) throw new TypeError('Invalid glossary receipt.')
    if (
        // 三种状态各自的组合必须一致：matched 必须有候选，其余两种必须没有候选。
        (status === 'matched' && (matches.length === 0 || reason !== ''))
        || (status === 'no_match' && (matches.length !== 0 || reason !== ''))
        || (status === 'missing' && (
            // includes 判断数组里是否有这个值；前面的 ! 取反，表示 reason 不在允许的两种原因里。
            matches.length !== 0 || !['database_missing', 'table_missing'].includes(reason)
        ))
    ) throw new TypeError('Inconsistent glossary status.')
    // 尖括号里写 Map 的键和值类型：键是编号字符串，值是完整候选对象。
    const candidatesById = new Map<string, Readonly<Record<string, unknown>>>()
    // 即使不注入，仍返回完整回执和 status/reason，供回合状态记录。
    // 没有候选时展示集合为空；new Set<string>() 创建一个空的字符串集合。
    if (status !== 'matched') {
        return {
            turn, status, reason, receipt, candidatesById,
            shownCandidateIds: new Set<string>(), text: undefined,
        }
    }
    // map 对每个候选调用一次箭头函数，返回值组成新数组；index 是从 0 开始的序号。
    const candidates = matches.map((value, index) => {
        const candidate = readGlossaryObject(value)
        if (
            typeof candidate.short_form !== 'string' || !candidate.short_form.trim()
            || typeof candidate.long_form !== 'string' || !candidate.long_form.trim()
            || !Array.isArray(candidate.mentions) || candidate.mentions.length === 0
            || !Array.isArray(candidate.sources) || candidate.sources.length === 0
        ) throw new TypeError('Invalid glossary candidate.')
        // 编号只在当前 agent 的这个回合有效，不是 PDF 证据编号。
        // 同一输入和回合得到相同编号；这里不使用跨调用递增的全局计数器。
        // 例如第 7 回合的第 1 个候选得到 glossary:7:1；index + 1 让编号从 1 开始。
        const mappingId = 'glossary:' + turn + ':' + (index + 1)
        candidatesById.set(mappingId, candidate)
        const mentions = candidate.mentions.map(value => {
            const mention = readGlossaryObject(value)
            if (
                (mention.matched_field !== 'short_form' && mention.matched_field !== 'long_form')
                || typeof mention.matched_text !== 'string' || !mention.matched_text.trim()
                || typeof mention.case_exact !== 'boolean'
            ) throw new TypeError('Invalid glossary mention.')
            // 白名单投影：问题位置等字段仍在完整回执中，不重复放入模型上下文。
            return {
                matched_field: mention.matched_field,
                matched_text: mention.matched_text,
                case_exact: mention.case_exact,
            }
        })
        // 每个候选最多展示两条题名和摘要片段，帮助选义。
        // 片段可能只包含“全称（缩写）”，不能声称它是完整摘要或 PDF 回答证据。
        // slice(0, 2) 取前两条出处，不改原数组；完整出处仍在 receipt 和 candidatesById 中。
        const examples = candidate.sources.slice(0, 2).map(value => {
            const source = readGlossaryObject(value)
            if (
                typeof source.title !== 'string'
                || typeof source.evidence !== 'string' || !source.evidence.trim()
            ) throw new TypeError('Invalid glossary example.')
            return { title: source.title, evidence: source.evidence }
        })
        // 不展开完整 candidate，防止哈希、DOI、字符位置或新增字段进入注入文字。
        return {
            mapping_id: mappingId,
            short_form: candidate.short_form,
            long_form: candidate.long_form,
            mentions,
            examples,
        }
    })
    // 说明文字和 JSON 一起计入上限；截断只移除完整候选，不切字符串或破坏 JSON。
    // render 是箭头函数：接收要展示的候选数组，返回给模型的完整文字。
    // typeof candidates 取上面 candidates 变量的类型，不用手写候选的字段。
    // 参数名 shown 和下面的变量 shown 同名；函数内部用的是参数，也就是传进来的那个数组。
    const render = (shown: typeof candidates) => [
        // 前四行是给模型的英文说明，最后一行是候选的 JSON；join('\n') 用换行把它们连成一段文字。
        'mapping_id labels a glossary candidate, not a confirmed meaning or PDF evidence. Use relevant mappings; keep unresolved meanings separate.',
        'case_exact=false: letter case differs; may be a lowercase acronym or ordinary word/unit. true does not confirm meaning.',
        'For document-search expansion, keep the original query and put selected long forms in phrases. Examples are partial abstract excerpts.',
        'truncated=true means some candidates were omitted; the list does not cover every matched meaning.',
        // JSON.stringify 把对象转成 JSON 字符串，只包含白名单字段和三个计数字段。
        // total_candidates 是回执里的候选总数，shown_candidates 是实际列出的个数。
        JSON.stringify({
            turn, total_candidates: candidates.length, shown_candidates: shown.length,
            truncated: shown.length < candidates.length, candidates: shown,
        }),
    ].join('\n')
    // 从空列表开始，按回执顺序逐个尝试加入候选。
    const shown: typeof candidates = []
    // for...of 依次取出数组里的每个元素。
    for (const candidate of candidates) {
        // [...shown, candidate] 复制已选列表再加上当前候选，先试算长度，不改动 shown 本身。
        const proposed = [...shown, candidate]
        // 加上这个候选就超限时停止；break 跳出整个循环，后面的候选都不再尝试。
        if (render(proposed).length > GLOSSARY_CONTEXT_MAX_CHARS) break
        // 没超限才真正加入；push 在数组末尾追加一个元素。
        shown.push(candidate)
    }
    // 使用回执顺序的最长前缀，不把这个顺序称为相关性排序。
    // 第一个候选就超限时 shown 为空，但文字里 truncated 为 true，不会被误认为库里没有匹配。
    // 完整登记表仍保留全部候选；第 4 步只能采用本次实际展示过的编号。
    // map 取出每个已展示候选的编号，new Set(...) 把这些编号放进集合。
    const shownCandidateIds = new Set(shown.map(candidate => candidate.mapping_id))
    // 用最终选定的候选生成文字；没超限时就是全部候选。
    const text = render(shown)
    return { turn, status, reason, receipt, candidatesById, shownCandidateIds, text }
}
