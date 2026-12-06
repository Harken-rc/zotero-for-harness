// 本文件校验回答末尾的引用 JSON：证据编号、页序、句子范围和引文是否与已登记的证据一致。
// 只检查引文是否出自登记的原文，不判断原文能否支持回答的结论。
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
            ) return 'Citation' + field + 'does not match the retained window.'
        }
        // 把连续空白（包括换行）压成一个空格后比较，引文必须是证据原文中连续的一段。
        const text = evidence.text.replace(/\s+/g, ' ').trim()
        const quote = item.quote.replace(/\s+/g, ' ').trim()
        return text.includes(quote)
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