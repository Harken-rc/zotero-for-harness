export function checkCitation(
    citation: unknown,
    sources: readonly unknown[],
): string | undefined {
    if (citation === null || typeof citation !== 'object' || Array.isArray(citation)){
        return 'Citation must be an object.'
    }
    const item = citation as Record<string, unknown>
    if (
        typeof item.evidence_id !== 'string' || !item.evidence_id.trim() || typeof item.quote !== 'string' || !item.quote.trim()
    ) return 'Citation must contain a nonempty evidence_id and quote.'
    for (const value of sources.values()){
        if (value === null || typeof value !=='object' || Array.isArray(value)) continue
        const evidence = value as Record<string, unknown>
        if (evidence.evidence_id !== item.evidence_id) continue
        if ((evidence.kind !== 'current' && evidence.kind !== 'candidate') || typeof evidence.text !== 'string') {
            return 'Stored evidence is not a valid retained record.'
        }
        for (const field of ['pdf_page', 'start_sentence', 'end_sentence'] as const) {
            if (
                typeof item[field] !== 'number' || !Number.isInteger(item[field]) || item[field] < 1 || item[field] !== evidence[field]
            ) return 'Citation' + field + 'does not match the retained window.'
        }
        const text = evidence.text.replace(/\s+/g, ' ').trim()
        const quote = item.quote.replace(/\s+/g, ' ').trim()
        return text.includes(quote)
            ? undefined
            : 'Quote is not a contiguous part of the retained evidence.'
    }
    return 'Unknown or outdated evidence_id.'
}
export function checkAnswerCitations(
    answer: string,
    context:{
        sources: readonly unknown[]
        observed: ReadonlySet<string>
    }
): string | undefined {
    const block = [...answer.matchAll(/```json\s*([\s\S]*?)```/gi)].at(-1)
    if (block === undefined || answer.slice(block?.index + block[0].length).trim()) {
        return 'Answer must end with JSON citation block.'
    }
    let data: unknown
    try {
        data = JSON.parse(block[1] ?? '')
    } catch {
        return 'Citation block contains invalid JSON.'
    }
    if (
        data === null || typeof data !== 'object' || Array.isArray(data) || !('citations' in data) || !Array.isArray(data.citations)
    ) return 'Citation block must contain a citations array.'
    if (
        !('basis' in data) || typeof data.basis !== 'string' || !['text', 'visual', 'mixed', 'metadata', 'none'].includes(data.basis)
    ) return 'Answer must declare a valid basis.'
    if (
        (data.basis === 'visual' || data.basis === 'mixed') && !context.observed.has('visual')
    ) return 'Visual basis requires an available image or nonempty visual cache.'
    const hasMetadata = context.observed.has('metadata') || context.sources.some(source => source !== null && typeof source === 'object' && !Array.isArray(source) && 'title' in source && typeof source.title === 'string')
    if (data.basis === 'metadata' && !hasMetadata) {
        return 'Metadata basis requires recorded metadata.'
    }
    const usesText = data.basis === 'text' || data.basis == 'mixed'
    if (!usesText) {
        return data.citations.length === 0
            ? undefined
            : 'This basis requires an empty citations array.'
    }
    if (data.citations.length === 0) {
        return 'Text or mixed basis requires at least one text citation.'
    }
    for (const citation of data.citations) {
        const error = checkCitation(citation, context.sources)
        if (error !== undefined) return error
    }
    return undefined
}