// 本文件是 DeepSeek Harness 插件，负责 RAG 工作流里 Python 做不了的部分：
// 1. 按回合限制检索、扩展、渲染的调用次数；
// 2. 登记 Python 工具返回的证据，供引用校验使用；
// 3. 回合结束前校验回答末尾的引用 JSON，不通过时要求模型纠正一次；
// 4. 向系统提示加入 Zotero 问答的工作流说明。
// import type 只导入类型，运行时不加载模块；import type {} 用来加载这些包对 Context 的类型扩展。
import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/dsh-agent'
// createUserMessage 构造一条用户消息，自动纠正时注入给模型。目前从相邻的 Harness 源码目录直接导入。
import { createUserMessage } from '../../deepseek-harness/packages/llm/llm/src/message.ts'
// 引用校验逻辑在 citations.ts。
import { checkAnswerCitations} from './citations.ts'
// 声明本插件注入的消息来源类型 'zotero-rag'，让 TypeScript 接受 createUserMessage 里的 source 字段。
declare module '@deepseek-ai/dsh-llm' {
    interface MessageSourceMap {
        'zotero-rag': {kind: 'zotero-rag'}
    }
}
// 插件名称；inject 声明本插件要用 Harness 的 tools（工具钩子）和 systemPrompt（系统提示）服务。
export const name = 'zotero-rag';
export const inject = ["tools", "systemPrompt"];
// Harness 加载插件时调用 apply，ctx 是插件的上下文，通过它注册事件钩子。
export function apply(ctx: Context) {
    // 同一个 agent 的同一回合共用预算，新回合才重置。
    // WeakMap 以 agent 对象为键保存每个 agent 的回合状态；agent 被回收后，对应状态也会自动释放。
    const budgets = new WeakMap<object, {
        // 当前回合编号，变化时重置下面所有状态。
        turn: number
        // 本回合已调用 retrieve_pdf、start_expansion_session、render_pdf_page 的次数。
        retrievals: number
        sessions: number
        renders: number
        // 本回合是否已经发过一次自动纠正。
        answerCheckSent: boolean
        // retrieve_pdf 返回的候选句，键是 candidate_id。
        candidatesById: Map<string, unknown>,
        // 每个扩展会话最新的证据窗口，键是 session_id；旧版本被新版本覆盖。
        evidenceBySession: Map<string, unknown>,
        // 模型本回合最后一条回答的文字，用于引用校验。
        answerText: string,
        // 本回合实际出现过的来源：调用过 zotero 工具、拿到过题录、看过图片或视觉缓存。
        observed: Set<'zotero' | 'metadata' | 'visual'>,
    }>()

    // 每一步开始前：如果进入了新回合，就为这个 agent 建一份全新的状态。next() 表示继续执行后续流程。
    ctx.on('agent/pre-step',({agent, turn,},next) => {
        if (budgets.get(agent)?.turn !== turn) {
            budgets.set(agent, {turn, retrievals: 0, sessions: 0, renders: 0, answerCheckSent: false, observed: new Set(), candidatesById: new Map(), evidenceBySession: new Map(), answerText: '',})
        }
        return next()
    })
    // 模型输出流：每条新回答开始时清空文字，每个文本块结束时把文字追加进来。
    // 这样 answerText 始终是当前这条回答的完整文字。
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
    // 工具执行前：统计调用次数，超出上限就拒绝执行。
    ctx.on('tools/pre-execute', async (exec, next) => {
        const budget = exec.agent ===undefined
        ? undefined
        :budgets.get(exec.agent)
        // 调用了任何 zotero 工具，说明这一回合是 Zotero 问答，回合结束时要做引用校验。
        if (budget !== undefined && exec.name.startsWith('mcp__zotero__')) {
            budget.observed.add('zotero')
        }
        // 只数底层调用，避免插件入口与内部调用重复计数。
        // 判断这次调用属于哪类预算：正文检索、扩展会话、页面渲染；其他工具不计数。
        const field = exec.name === 'mcp__zotero__retrieve_pdf'
        ? 'retrievals'
        : exec.name === 'mcp__zotero__start_expansion_session'
            ? 'sessions'
            :exec.name === 'mcp__zotero__render_pdf_page'
                ? 'renders'
                : undefined
        // 不计数的工具直接放行。
        if (field === undefined || exec.agent === undefined) return next()
        // 状态还没建立时保守拒绝。
        if (budget === undefined) {
            return {kind: 'deny', reason: 'RAG turn budget is not initialized.'}
        }
        // 每回合上限：正文检索 3 次，扩展会话和页面渲染各 2 次。这是试验参数，可按实际效果调整。
        const limit = field === 'retrievals' ? 3 : 2
        // 达到上限：返回 deny 拒绝执行，并提示模型用已有证据作答或说明证据不足。
        if (budget[field] >= limit) {
            return {
                kind: 'deny',
                reason: 'RAG' + field + ' limit reached for this turn. ' + 'Use already accepted evidence or insufficient evidence. ' + 'Do not retry or bypass this limit through other tools.'
            }
        }
        // 等待下一层前占用次数；调用失败也计数。
        budget[field] += 1
        return next()
    })
    // 工具返回后：只处理成功的 zotero 工具结果，从中登记证据和来源。
    ctx.on('tools/result', (exec, result) => {
        if (exec.agent === undefined || result.isError) return
        if (
            exec.name !== 'mcp__zotero__retrieve_pdf' && exec.name !== 'mcp__zotero__start_expansion_session' && exec.name !== 'mcp__zotero__submit_expansion_score' && exec.name !== 'mcp__zotero__search_library_metadata' && exec.name !== 'mcp__zotero__render_pdf_page' && exec.name !== 'mcp__zotero__find_visual_pages'
        ) return
        const budget = budgets.get(exec.agent)
        if (budget === undefined) return
        // result.value 是工具的原始返回，先确认它是普通对象。
        const value = result.value
        if (value === null || typeof value !== 'object' || Array.isArray(value)) return
        // 页面渲染：返回里有实际图片（没有被转存到别处），记为看过图片。
        if (exec.name === 'mcp__zotero__render_pdf_page') {
            if (result.content.some(block => block.type === 'image' && block.offloaded !== true)) {
                budget.observed.add('visual')
            }
            return
        }
        // structuredContent 是 MCP 工具返回的结构化数据，也就是 Python 函数返回的字典。
        const data = value.structuredContent
        if (data === null ||typeof data !== 'object' || Array.isArray(data)) return
        // 题录检索有结果，记为拿到过题录。
        if (exec.name === 'mcp__zotero__search_library_metadata') {
            if (data.source_kind === 'zotero_metadata') {
                budget.observed.add('metadata')
            }
            return
        }
        // 视觉缓存命中且转写内容非空，也算看过图片。
        if (exec.name === 'mcp__zotero__find_visual_pages') {
            if (data.status === 'hit' && Array.isArray(data.matches) && data.matches.some(match => match !== null && typeof match === 'object' && !Array.isArray(match) && typeof match.markdown === 'string' && match.markdown.trim().length > 0)){
                budget.observed.add('visual')
            }
            return            
        }
        // 正文检索：把每条命中登记为一条可引用的证据，证据编号就是 candidate_id。
        if (exec.name === 'mcp__zotero__retrieve_pdf') {
            if (!Array.isArray(data.matches)) return 
            for (const match of data.matches) {
                if (match === null || typeof match !== 'object' || Array.isArray(match)) continue
                if (typeof match.candidate_id !== 'string' || typeof match.text !== 'string') continue
                const metadata = match.metadata
                if (metadata === null || typeof metadata !== 'object' || Array.isArray(metadata)) continue
                // ...metadata 展开出页序、句子编号等出处字段；单句证据的起止句都是命中的那一句。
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
        
        // 扩展会话（开启或提交评分）：登记这个会话最新的证据窗口，旧窗口随之失效。
        if (typeof data.session_id !== 'string' || data.evidence == undefined) return
        budget.evidenceBySession.set(data.session_id, data.evidence) 
    })
    // 回合即将结束：校验回答的引用。
    ctx.on('agent/turn-stopping', ({agent, turn, signal}) => {
        const budget = budgets.get(agent)
        // 回合被中止、状态不存在或不属于本回合时，不校验。
        if (signal.aborted || budget === undefined || budget.turn !== turn) return
        // 本回合没有调用 zotero 工具，不是 Zotero 问答，不校验。
        if (!budget.observed.has('zotero')) return
        // 本回合登记的全部证据：直接命中的句子和各扩展会话的最新窗口。
        const sources = [
            ...budget.candidatesById.values(),
            ...budget.evidenceBySession.values(),
        ]
        const error = checkAnswerCitations(budget.answerText, {sources, observed: budget.observed,})
        // 校验通过，只写日志。
        if (error === undefined) {
            ctx.logger.info('RAG source declaration andtext citation checks passed.')
            return
        }
        // 已经纠正过一次仍不通过：只写告警，不再要求纠正。
        if (budget.answerCheckSent) {
            ctx.logger.warn('RAG citation check did not pass after one correction: '+ error)
            return
        }
        // 第一次不通过：记下已纠正，并向模型注入一条消息，说明错误和正确的引用格式。
        // steer 会让模型在本回合内再回答一次。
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
    // 向系统提示加入 Zotero 问答的工作流说明：检索顺序、何时停止、评分刻度和回答末尾的引用 JSON 格式。
    // order 决定这一段在系统提示里的位置；interpolate: false 表示文字原样使用，不做变量替换。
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