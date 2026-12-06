// 本文件校验回答末尾的引用 JSON：证据编号、页序、句子范围和引文是否与已登记的证据一致。
// 只检查引文是否出自登记的原文，不判断原文能否支持回答的结论。
// 只展开拉丁排版连字，保留大小写、数学符号和其他标点。
function expandCitationLigatures(text: string): string {
    // Record<string, string> 表示键和值都是字符串的对象，这里当作对照表使用。
    const ligatures: Record<string, string> = {
        'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi',
        'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st',
    }
    // replace 的第二个参数是函数时，每命中一个连字就调用一次，用返回值替换它。
    // ?? 表示左边是 undefined 时改用右边的值，这里查不到就保留原字符。
    return text.replace(/[ﬀﬁﬂﬃﬄﬅﬆ]/g, character => ligatures[character] ?? character)
}

// Match a quote against consecutive source characters with PDF spelling variants.
function containCitationText(text: string, quote: string): boolean {
    // 先保留旧版规则：只压缩空白，不改连字或连字符。
    // 旧版已经接受的任何连续引文，都会从这里直接通过。
    const originalText = text.replace(/\s+/g, ' ').trim()
    const originalQuote = quote.replace(/\s+/g, ' ').trim()
    if (originalQuote && originalText.includes(originalQuote)) return true
    // 仅把原文里真实存在的英文连字符断行标为可变边界。
    // 每段文字仍按原顺序逐字读取，段与段之间才允许选择连接方式。
    const lineBreak = /(?<=[A-Za-z])[-\u00ad][ \t]*\r?\n[ \t]*(?=[a-z])/g
    // split 按真实断行把原文切成几段，断行处的连字符和换行本身不保留。
    const parts = expandCitationLigatures(text).split(lineBreak)

    // 引文中的排版断词先合并，连续空白按已有规则压成一个空格。
    // 转成字符数组，让数学字母等 Unicode 字符也按完整字符比较。
    const characters = [...expandCitationLigatures(quote)
        .replace(lineBreak, '')
        .replace(/\s+/g, ' ')
        .trim()]
    if (characters.length === 0) return false

    // positions 记录已经连续匹配了多少个引文字符。
    // 0 表示允许从原文当前位置开始新的子串匹配。
    // Set 是不重复的集合，同一个进度只记一次。
    let positions = new Set([0])
    // entries() 同时给出序号和内容，[partIndex, part] 把两者分别取出。
    for (const [partIndex, part] of parts.entries()) {
        for (const character of part.replace(/\s+/g, ' ')) {
            const next = new Set([0])
            for (const position of positions) {
                if (characters[position] === character) {
                    if (position + 1 === characters.length) return true
                    next.add(position + 1)
                }
            }
            positions = next
        }

        if (partIndex < parts.length - 1) {
            // 不消耗引文字符，表示把断行处直接连接。
            const next = new Set(positions)
            for (const position of positions) {
                // 也接受连字符、空格、连字符加空格这几种抄写方式。
                // 软连字符同样保留原样抄写的路径，也允许模型改成普通连字符。
                // 这些替代只发生在原文真实的连字符断行处，不改普通词间空格。
                for (const separator of ['-', ' ', '- ', '\u00ad', '\u00ad ']) {
                    // slice 取出引文接下来的几个字符，join('') 拼回字符串，再和这种写法比较。
                    const end = position + separator.length
                    if (characters.slice(position, end).join('') === separator) {
                        if (end === characters.length) return true
                        next.add(end)
                    }
                }
            }
            positions = next
        }
    }
    return false
}


// checkCitation：校验一条引用，通过返回 undefined，不通过返回错误说明。
export function checkCitation(
    citation: unknown,
    sources: readonly unknown[],
): string | undefined {
    // 引用必须是一个对象。
    if (citation === null || typeof citation !== 'object' || Array.isArray(citation)){
        return 'Citation must be an object.'
    }
    // as 告诉 TypeScript：按“键是字符串、值类型未知”的对象来读取它的字段。
    const item = citation as Record<string, unknown>
    // evidence_id 和 quote 都必须是非空字符串。
    if (
        typeof item.evidence_id !== 'string' || !item.evidence_id.trim() || typeof item.quote !== 'string' || !item.quote.trim()
    ) return 'Citation must contain a nonempty evidence_id and quote.'
    // 在已登记的证据里找编号相同的那一条。
    for (const value of sources.values()){
        if (value === null || typeof value !=='object' || Array.isArray(value)) continue
        const evidence = value as Record<string, unknown>
        if (evidence.evidence_id !== item.evidence_id) continue
        // 只接受两类证据：candidate（检索直接命中的句子）和 current（扩展会话的最新窗口）。
        if ((evidence.kind !== 'current' && evidence.kind !== 'candidate') || typeof evidence.text !== 'string') {
            return 'Stored evidence is not a valid retained record.'
        }
        // 页序、起始句、结束句必须是正整数，并且和登记的证据完全一致。
        // as const 让数组里的三个字符串保持字面量类型，item[field] 才能通过类型检查。
        for (const field of ['pdf_page', 'start_sentence', 'end_sentence'] as const) {
            if (
                typeof item[field] !== 'number' || !Number.isInteger(item[field]) || item[field] < 1 || item[field] !== evidence[field]
            ) return 'Citation ' + field + ' does not match the retained window.'
        }
        // 在同一条原文中连续匹配，允许连字和真实连字符断行的排版差异。
        return containCitationText(evidence.text, item.quote)
            ? undefined
            : 'Quote is not a contiguous part of the retained evidence.'
    }
    // 找不到编号：编号写错，或者引用了已被新版本替代的扩展窗口。
    return 'Unknown or outdated evidence_id.'
}
// checkAnswerCitations：校验整条回答。answer 是回答全文；context.sources 是本回合登记的证据；
// context.observed 是本回合出现过的来源类型。通过返回 undefined，不通过返回错误说明。
export function checkAnswerCitations(
    answer: string,
    context:{
        sources: readonly unknown[]
        observed: ReadonlySet<string>
    }
): string | undefined {
    // 取回答里最后一个 json 代码块，它后面不能再有其他文字，也就是引用块必须在回答末尾。
    // 正则中间那段匹配包括换行在内的任意内容，问号表示尽量少匹配，到第一个结束的三个反引号为止。
    const block = [...answer.matchAll(/```json\s*([\s\S]*?)```/gi)].at(-1)
    if (block === undefined || answer.slice(block?.index + block[0].length).trim()) {
        return 'Answer must end with JSON citation block.'
    }
    // 解析 JSON，格式错误时返回错误说明。
    let data: unknown
    try {
        data = JSON.parse(block[1] ?? '')
    } catch {
        return 'Citation block contains invalid JSON.'
    }
    // 必须有 citations 数组。
    if (
        data === null || typeof data !== 'object' || Array.isArray(data) || !('citations' in data) || !Array.isArray(data.citations)
    ) return 'Citation block must contain a citations array.'
    // basis 声明回答依据：text 正文、visual 图片、mixed 两者都有、metadata 题录、none 证据不足。
    if (
        !('basis' in data) || typeof data.basis !== 'string' || !['text', 'visual', 'mixed', 'metadata', 'none'].includes(data.basis)
    ) return 'Answer must declare a valid basis.'
    // 声明用了图片，本回合就必须真的看过图片或视觉缓存。
    if (
        (data.basis === 'visual' || data.basis === 'mixed') && !context.observed.has('visual')
    ) return 'Visual basis requires an available image or nonempty visual cache.'
    // 声明依据题录，本回合必须拿到过题录信息（题录检索结果，或带标题的正文证据）。
    const hasMetadata = context.observed.has('metadata') || context.sources.some(source => source !== null && typeof source === 'object' && !Array.isArray(source) && 'title' in source && typeof source.title === 'string')
    if (data.basis === 'metadata' && !hasMetadata) {
        return 'Metadata basis requires recorded metadata.'
    }
    // 只有 text 和 mixed 需要逐条核对正文引用；其他依据要求 citations 为空。
    const usesText = data.basis === 'text' || data.basis == 'mixed'
    if (!usesText) {
        return data.citations.length === 0
            ? undefined
            : 'This basis requires an empty citations array.'
    }
    // 依据正文时至少要有一条引用。
    if (data.citations.length === 0) {
        return 'Text or mixed basis requires at least one text citation.'
    }
    // 逐条校验，遇到第一处错误就返回。
    for (const citation of data.citations) {
        const error = checkCitation(citation, context.sources)
        if (error !== undefined) return error
    }
    return undefined
}