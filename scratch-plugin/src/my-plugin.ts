import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/dsh-agent'
import { createUserMessage } from '../../deepseek-harness/packages/llm/llm/src/message.ts'
import { checkAnswerCitations} from './citations.ts'
declare module '@deepseek-ai/dsh-llm' {
    interface MessageSourceMap {
        'zotero-rag': {kind: 'zotero-rag'}
    }
}
export const name = 'zotero-rag';
export const inject = ["tools", "systemPrompt"];
export function apply(ctx: Context) {
    // 同一个 agent 的同一回合共用预算，新回合才重置。
    const budgets = new WeakMap<object, {
        turn: number
        retrievals: number
        sessions: number
        renders: number
        answerCheckSent: boolean
        candidatesById: Map<string, unknown>,
        evidenceBySession: Map<string, unknown>,
        answerText: string,
        observed: Set<'zotero' | 'metadata' | 'visual'>,
    }>()

    ctx.on('agent/pre-step',({agent, turn,},next) => {
        if (budgets.get(agent)?.turn !== turn) {
            budgets.set(agent, {turn, retrievals: 0, sessions: 0, renders: 0, answerCheckSent: false, observed: new Set(), candidatesById: new Map(), evidenceBySession: new Map(), answerText: '',})
        }
        return next()
    })
    ctx.on('agent/assistant-stream', ({agent, frame}) => {
        const budget = budgets.get(agent)
        if (budget === undefined) return
        if (frame.type === 'start') {
            budget.answerText = ''
            return
        }
        if (
            frame.type == 'chunk' && frame.chunk.type === 'block-end' && frame.chunk.block.type === 'text'
        ) {
            budget.answerText += (budget.answerText ? '\n' : '') + frame.chunk.block.text
        }
    })
    ctx.on('tools/pre-execute', async (exec, next) => {
        const budget = exec.agent ===undefined
        ? undefined
        :budgets.get(exec.agent)
        if (budget !== undefined && exec.name.startsWith('mcp__zotero__')) {
            budget.observed.add('zotero')
        }
        // 只数底层调用，避免插件入口与内部调用重复计数。
        const field = exec.name === 'mcp__zotero__retrieve_pdf'
        ? 'retrievals'
        : exec.name === 'mcp__zotero__start_expansion_session'
            ? 'sessions'
            :exec.name === 'mcp__zotero__render_pdf_page'
                ? 'renders'
                : undefined
        if (field === undefined || exec.agent === undefined) return next()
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
    ctx.on('tools/result', (exec, result) => {
        if (exec.agent === undefined || result.isError) return
        if (
            exec.name !== 'mcp__zotero__retrieve_pdf' && exec.name !== 'mcp__zotero__start_expansion_session' && exec.name !== 'mcp__zotero__submit_expansion_score' && exec.name !== 'mcp__zotero__search_library_metadata' && exec.name !== 'mcp__zotero__render_pdf_page' && exec.name !== 'mcp__zotero__find_visual_pages'
        ) return
        const budget = budgets.get(exec.agent)
        if (budget === undefined) return
        const value = result.value
        if (value === null || typeof value !== 'object' || Array.isArray(value)) return
        if (exec.name === 'mcp__zotero__render_pdf_page') {
            if (result.content.some(block => block.type === 'image' && block.offloaded !== true)) {
                budget.observed.add('visual')
            }
            return
        }
        const data = value.structuredContent
        if (data === null ||typeof data !== 'object' || Array.isArray(data)) return
        if (exec.name === 'mcp__zotero__search_library_metadata') {
            if (data.source_kind === 'zotero_metadata') {
                budget.observed.add('metadata')
            }
            return
        }
        if (exec.name === 'mcp__zotero__find_visual_pages') {
            if (data.status === 'hit' && Array.isArray(data.matches) && data.matches.some(match => match !== null && typeof match === 'object' && !Array.isArray(match) && typeof match.markdown === 'string' && match.markdown.trim().length > 0)){
                budget.observed.add('visual')
            }
            return            
        }
        if (exec.name === 'mcp__zotero__retrieve_pdf') {
            if (!Array.isArray(data.matches)) return 
            for (const match of data.matches) {
                if (match === null || typeof match !== 'object' || Array.isArray(match)) continue
                if (typeof match.candidate_id !== 'string' || typeof match.text !== 'string') continue
                const metadata = match.metadata
                if (metadata === null || typeof metadata !== 'object' || Array.isArray(metadata)) continue
                budget.candidatesById.set(match.candidate_id, {
                    ...metadata,
                    kind: 'candidate',
                    evidence_id: match.candidate_id,
                    text: match.text,
                    title: data.title,
                    doi: data.doi,
                    pdf_sha256: data.pdf_sha256,
                    start_sentence: metadata.sentence_number,
                    end_sentence: metadata.sentence_number,
                })
            }
            return
        }
        
        if (typeof data.session_id !== 'string' || data.evidence == undefined) return
        budget.evidenceBySession.set(data.session_id, data.evidence) 
    })
    ctx.on('agent/turn-stopping', ({agent, turn, signal}) => {
        const budget = budgets.get(agent)
        if (signal.aborted || budget === undefined || budget.turn !== turn) return
        if (!budget.observed.has('zotero')) return
        const sources = [
            ...budget.candidatesById.values(),
            ...budget.evidenceBySession.values(),
        ]
        const error = checkAnswerCitations(budget.answerText, {sources, observed: budget.observed,})
        if (error === undefined) {
            ctx.logger.info('RAG source declaration andtext citation checks passed.')
            return
        }
        if (budget.answerCheckSent) {
            ctx.logger.warn('RAG citation check did not pass after one correction: '+ error)
            return
        }
        budget.answerCheckSent = true
        ctx.logger.warn('RAG answer check requested one correction: ' + error)
        agent.steer(createUserMessage({
            source: {kind: 'zotero-rag'},
            content: [{
                type: 'text',
                text: [error,
                    'Correct the answer using only already returned sources. Answer only what the user asked. End with a fenced json block.',
                    'For PDF text, use {"basis": "text", "citations": [{"evidence_id": "<actual ID>", "quote": "<short verbatim excerpt>", "pdf_page": 1, "start_sentence": 1, "end_sentence": 1}]}.',
                    'Copy the actual page and sentence range. For a direct sentence, put its candidate_id in evidence_id. For expanded text, use the latest evidence_id. Copy a short contiguous quote verbatim.',
                    'For text plus visual evidence, use basis "mixed" with the same citation fields. For visual-only, metadata-only, or insufficient evidence, use basis "visual", "metadata", or "none", respectively, with an empty citations array.',
                    'Do not run new searches or bypass budgets. This is the only automatic correction for this turn.',
                ].join(' ')
            }],
        }))
    })
    ctx.systemPrompt.section({
        name: 'zotero-rag: workflow',
        order: 100,
        interpolate: false,
        text: [
           'Task: For Zotero questions, use this loaded workflow. Resolve references and keep the user\'s scope fixed. Pursue dependencies only to answer that scope. Follow tool descriptions for operation details.',
           'Decisions: For topic or keyword questions about the Zotero library, start with search_zotero_pdf_index using a short keyword query. If the exact attachment is already known, retrieve it directly. Start with the strongest candidate and use retrieve_pdf for citable text. Retrieve another PDF, expand a window, or render a page only to answer a specific remaining question. Stop when the evidence covers what the user asked. Shell may supplement calculations or diagnosis. For needed visual details, check the cache when its model ID is known, then render if needed.',
           'Assessment: Continuous coverage anchors: 0 unrelated; .25 topic only; .5 partial answer; .75 main points with important gaps; 1 covers requested points. Scores are not truth probabilities.Finish when a scoped answer is supported, no useful next step remains, or budgets end. Separate supported and unresolved parts. Report search limits rather than asserting that the paper or literature has no answer.',
           'Answer: Give source titles and available DOIs. Map [1], [2] to citations array order. Identify visual sources and interpretations. End Zotero-tool answers with a fenced json block:{"basis":"text","citations":[{"evidence_id":"...","quote":"...","pdf_page":1,"start_sentence":1,"end_sentence":1}]} basis: text=PDF text, visual=images/cache, mixed=both, metadata=bibliographic facts, none=insufficient content evidence. text/mixed require citations; others use [].For direct text, evidence_id is candidate_id and the range is that sentence. For expanded text, use latest evidence_id and full current range. Use one entry per source window/page and a short contiguous quote. Copy actual source values; end at this block.', 
        ].join('\n')
    })
}