import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/dsh-agent'
export const name = 'zotero-rag';
export const inject = ["tools", "systemPrompt"];
export function apply(ctx: Context) {
    // 同一个 agent 的同一回合共用预算，新回合才重置。
    const budgets = new WeakMap<object, {
        turn: number
        retrievals: number
        sessions: number
        renders: number
    }>()

    ctx.on('agent/pre-step',({agent, turn},next) => {
        if (budgets.get(agent)?.turn !== turn) {
            budgets.set(agent, {turn, retrievals: 0, sessions: 0, renders: 0})
        }
        return next()
    })
    ctx.on('tools/pre-execute', async (exec, next) => {
        // 只数底层调用，避免插件入口与内部调用重复计数。
        const field = exec.name === 'mcp__zotero__retrieve_pdf'
        ? 'retrievals'
        : exec.name === 'mcp__zotero__start_expansion_session'
            ? 'sessions'
            :exec.name === 'mcp__zotero__render_pdf_page'
                ? 'renders'
                : undefined
        if (field === undefined || exec.agent === undefined) return next()
        const budget = budgets.get(exec.agent)
        if (budget === undefined) {
            return {kind: 'deny', reason: 'RAG turn budget is not initialized.'}
        }
        const limit = field === 'retrievals' ? 3 : 2
        if (budget[field] >= limit) {
            return {
                kind: 'deny',
                reason: 'RAG' + field + 'limit reached for this turn.' + 'Use already accepted evidence or insufficient evidence.' + 'Do not retry or bypass this limit through other tools.'
            }
        }
        // 等待下一层前占用次数；调用失败也计数。
        budget[field] += 1
        return next()
    })
    ctx.systemPrompt.section({
        name: 'zotero-rag: workflow',
        order: 100,
        interpolate: false,
        text: [
            'For questions that require evidence from the user\'s Zotero papers, use this workflow when the RAG tools are available. Respect explicit user limits and stop request.',
            'USE mcp__zotero__search_library_metadata with suitable English keywords or the supplied paper title to identify relevant papers, then mcp__zotero__retrieve_pdf to recall sentence candidates.',
            'Assess candidates against the full user question. Select useful body evidence; exclude title-only text and standalone citation or reference entries. Inline citations do not disqualify body text.',
            'Score the selected seed against the full user question on a 0-to-1 relevance scale, separate from BM25. Do not start expansion if the seed is irrelevant.',
            'Call mcp__zotero__start_expansion_session with candidate_id and seed_score only. The result includes the initial score, current window, and adjancent candidate; no separate initial-score submission is needed.',
            'Evaluate one previous or next candidate window against the full question on the same relevance scale. Call mcp__zotero__submit_expansion_score with session_id, the latest revision as expected_revision, kind, candidate_score, topic_relation, and added_value.',
            'Read decision for the acceptance result and windows for the updated context. windows[0] is the accepted current window; the remaining windows are unaccpeted candidates. Use the returned windows dorectly; no separate window-fetch call is needed.',
            'Stop at finished, no_candidates or step_limit_reached. A budget stop does not establish an optimal window.',
            'Answer from the final accepted current window, citing paper title, DOI, PDF page page and sentence range with supporting source text. Do not count unaccepted candidates or neighboring sentences as retained evidence. Label ant separately sourced evidence explicitly.',
            'Report insufficient evidence when needed. Do not claim to have inspected figures unless actually returned them.',
            'Use visual reading only when the question requires exact symbols, figures or layout that extracted text cannot reliably provide.',
            'Before rendering, call mcp__zotero__find_visual_pages if a transcription model identifier is explicitly available. Use that identifier; never invent one. On a usable cache hit, reuse the returned Markdown and preserve its provenance and notes.',
            'Cached transcriptions are automatic readings, not verified originals. Apply error notes to the affected passages. Never describe a recorded transcription error as equivalent notation.',
            'If cached text answers the question and the required passages are not marked incorrect or unreadable, answer from the cache without rendering. State that the original image was not checked again. Render only when required details are missing, affected by an error note, or the user expalicitly requests image verification; specify the intened pdf_page.',
            'For crops, use PDF-point coordinates from an available source and the matching PDF fingerprint; do not guess coordinates. Otherwise render the full page. Do not save a crop-only transcription as a full-page cache.'
        ].join('\n')
    })
}