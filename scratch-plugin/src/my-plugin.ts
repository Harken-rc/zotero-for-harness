// 本文件是 DeepSeek Harness 插件，负责 RAG 工作流里 Python 做不了的部分：
// 1. 按回合限制检索、扩展、渲染的调用次数；
// 2. 登记 Python 工具返回的证据，供引用校验使用；
// 3. 回合结束前校验回答末尾的引用 JSON，不通过时要求模型纠正一次；
// 4. 向系统提示加入 Zotero 问答的工作流说明。
// 5. 每个有用户文字的回合，先自动查一次摘要缩写术语库；查到术语时，把精简候选作为一条上下文消息交给模型。
// node:crypto 是 Node 内置模块；randomUUID 生成一个随机且不重复的字符串，用来给自动调用编号。
import { randomUUID } from 'node:crypto'
// import type 只导入类型，运行时不加载模块；import type {} 用来加载这些包对 Context 的类型扩展。
import type { Context } from '@deepseek-ai/cordis'
// 原来这一行只导入类型；现在运行时要用 ToolBatchExecutionError 判断错误种类，所以改成普通导入。
// 花括号里写 type ToolBatchResult，表示这一个名字只当类型用，运行时会被删掉。
// 运行时能找到这个包，靠的是 scratch-plugin/tsconfig.json 继承了 Harness 的路径映射。
import { ToolBatchExecutionError, type ToolBatchResult } from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/dsh-agent'
// createUserMessage 构造一条用户消息，自动纠正时注入给模型。目前从相邻的 Harness 源码目录直接导入。
import { createUserMessage } from '../../deepseek-harness/packages/llm/llm/src/message.ts'
// ToolCallId 把普通字符串标记成“工具调用编号”类型；Harness 的调用编号要求这个类型，不能直接传字符串。
import { ToolCallId } from '../../deepseek-harness/packages/llm/llm/src/brand.ts'
// 引用校验逻辑在 citations.ts。
import { checkAnswerCitations } from './citations.ts'
// 术语回执的校验和精简投影在上一小步新建的 glossary.ts。
import { prepareGlossaryContext, type GlossaryContext } from './glossary.ts'
// 声明本插件注入的消息来源类型 'zotero-rag'，让 TypeScript 接受 createUserMessage 里的 source 字段。
declare module '@deepseek-ai/dsh-llm' {
    interface MessageSourceMap {
        'zotero-rag': {kind: 'zotero-rag'}
        // 独立来源便于日志识别；callId 对应已完成的自动预查，正文仍只有精简文字。
        // 网页界面把非用户来源的消息显示成一行上下文，标签就是这里的 kind。
        'zotero-rag-glossary': {
            kind: 'zotero-rag-glossary'
            turn: number
            callId: ToolCallId
        }
    }
}

// 预查未执行或失败时也保存明确状态；不能伪装成 Python 返回的 no_match。
// 正常结果使用 GlossaryContext；这里只描述额外的 skipped/error 两种状态。
// type 给一个对象类型起名字，作用和 interface 类似；只在本文件里用，所以不加 export。
type GlossaryPrecheckFailure = {
    turn: number
    // skipped：本回合不需要预查；error：预查执行了但失败。
    status: 'skipped' | 'error'
    reason: string
    receipt: unknown
    // 索引访问类型：沿用 GlossaryContext 中登记表的类型，避免两处定义漂移。
    candidatesById: GlossaryContext['candidatesById']
    text: undefined
    // 问号表示这个字段可以没有：只有 error 状态才记录错误信息。
    error?: string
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
        // 术语查询独立计数；自动预查与模型查询共用每回合 2 次的试验上限。
        glossaryQueries: number
        // 自动调用的关联编号，用于防止 tools/pre-execute 再计数一次。
        // | undefined 表示可以还没有值：回合刚开始、还没自动调用时就是 undefined
        glossaryAutoCallId: ToolCallId | undefined
        // 保存正常回执，或跳过/错误状态；查到术语时，其中的 text 会在本回合第一步交给模型。
        glossary: GlossaryContext | GlossaryPrecheckFailure | undefined
        // 完整工具批次含 additionalContexts，全部留作追溯，不转发给模型。
        glossaryBatch: ToolBatchResult | undefined
        // 只表示本回合已向准入决策追加消息；是否真正提交以 user/message 日志为准。
        glossaryInjected: boolean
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
        // 本回合实际出现过的来源：调用过 zotero 取证工具（术语工具除外）、拿到过题录、看过图片或视觉缓存。
        observed: Set<'zotero' | 'metadata' | 'visual'>,
    }>()

    // 每一步都会进入此钩子。按 agent 和 turn 判断是否为本回合首次进入，
    // 先初始化状态，再等待其他钩子；同回合后续步骤只继续原流程，不再预查。
    // async 让函数里可以用 await 等待工具调用完成；花括号从参数里取出 agent、回合号、步号、本步新消息和中止信号。
    ctx.on('agent/pre-step', async ({agent, turn, step, messages, signal}, next) => {
        // ?. 在 get 返回 undefined 时直接得到 undefined，不会报错；记录的回合号和当前不同，就是本回合第一次进入。
        const firstStep = budgets.get(agent)?.turn !== turn
        if (firstStep) {
            // 新回合：所有计数清零，术语相关的状态也清空。
            budgets.set(agent, {
                turn, retrievals: 0, sessions: 0, renders: 0,
                glossaryQueries: 0, glossaryAutoCallId: undefined,
                glossary: undefined, glossaryBatch: undefined, glossaryInjected: false,
                answerCheckSent: false, observed: new Set(),
                candidatesById: new Map(), evidenceBySession: new Map(), answerText: '',
            })
        }
        // 先等后面的钩子和 Harness 完成准入，拿到本步最终要进入的消息；预查放在这之后。
        const decision = await next()
        // 不是本回合第一次进入、本步被拒绝、或用户已中止：原样返回，不预查。
        if (!firstStep || decision.kind === 'reject' || signal.aborted) return decision
        // 重新取出本回合状态，确认它存在且仍属于这个回合，否则不做任何事。
        const budget = budgets.get(agent)
        if (budget == undefined || budget.turn !== turn) return decision
        // role=user 也可能是插件上下文；只有 source.kind=user 才当作人的输入。
        // flatMap 把多条消息、多个文字块依次展开；图片或文件块不转换成文字。
        const question = messages
            .filter(message => message.source.kind === 'user')
            .flatMap(message => message.content.flatMap(block =>
                // 文字块返回只含这段文字的数组，其他块返回空数组；flatMap 会把空数组直接去掉。
                block.type === 'text' ? [block.text] : [],
            ))
            // 多段文字用换行连起来，再去掉首尾空白；全是空白时结果是空字符串。
            .join('\n').trim()
        // 先把本回合状态记为“跳过”，后面真正调用成功或失败时再覆盖。
        const failure: GlossaryPrecheckFailure = {
            turn, status: 'skipped',
            // 第 1 步却没有文字是 no_user_text；插件在回合中途才第一次见到这个 agent 时是 not_first_step。
            reason: step === 1 ? 'no_user_text' : 'not_first_step', receipt: undefined,
            candidatesById: new Map(), text: undefined,
        }
        budget.glossary = failure
        // !question 在字符串为空时为真。
        if (step !== 1 || !question) return decision
        const toolName = 'mcp__zotero__match_zotero_abstract_terms'
        // let 声明的变量之后可以重新赋值。reason 跟着进度更新，出错时它就是失败原因。
        let reason = 'tool_unavailable'
        // receipt 保存出错前最后拿到的原始内容，方便追查。
        let receipt: unknown
        // try 里任何一步 throw，都会跳到下面的 catch 统一记录错误。
        try {
            // 传 agent，按它实际可见的工具检查，不能只检查全局注册表。
            if (ctx.tools.get(toolName, agent) === undefined) {
                throw new Error('Glossary precheck tool is unavailable.')
            }
            reason = 'budget_exhausted'
            if (budget.glossaryQueries >= 2) {
                throw new Error('Glossary query limit reached for this turn.')
            }
            // 每次自动调用生成一个新编号；下面 tools/pre-execute 靠它认出这是自动预查。
            const callId = ToolCallId('zotero-glossary:' + randomUUID())
            budget.glossaryAutoCallId = callId
            // 在 await 前占用预算；执行器抛错也计数，同回合不会重新预查。
            budget.glossaryQueries += 1
            reason = 'tool_error'
            // 通过 Harness 的工具服务执行，和模型调用工具走同一条流程，也会经过本插件的 tools/pre-execute。
            const batch = await ctx.tools.execute({
                agent, signal,
                // 不传 log：不把完整调用和结果作为普通工具消息写入模型历史。
                calls: [{
                    type: 'tool-call', id: callId, name: toolName,
                    // 工具参数要写成 JSON 字符串；{ question } 是 { question: question } 的简写。每个术语只取 2 条出处，和展示上限一致。
                    arguments: JSON.stringify({ question, sources_per_term: 2 }),
                }]
            })
            // additionalContexts 在 batch 中保存；这里不 inject，也不合并到 messages。
            budget.glossaryBatch = batch
            signal.throwIfAborted()
            // find 返回第一个编号相同的结果；找不到时是 undefined，?. 让整个表达式也得到 undefined。
            const result = batch.results.find(item => item.callId === callId)?.result
            receipt = result
            if (result === undefined) throw new Error('Glossary tool returned no result.')
            // isError 为真表示工具报错，这时结果里只有 error，没有 value。
            if (result.isError) throw new Error(result.error.message)
            reason = 'invalid_receipt'
            const value = result.value
            receipt = value
            if (value === null || typeof value !== 'object' || Array.isArray(value)) {
                throw new TypeError('Glossary tool value must be an MCP result object.')
            }
            // MCP 工具的返回值里，structuredContent 才是 Python 函数返回的字典。
            receipt = value.structuredContent
            const context = prepareGlossaryContext(receipt, turn)
            // 编号匹配还不够：回执也必须属于本次实际查询的问题。
            if (context.receipt.question !== question) {
                throw new TypeError('Glossary receipt does not match the queried question.')
            }
            // 正常回执都保存在这里，包括 no_match 和 missing。
            budget.glossary = context
        } catch (error) {
            // 批次内部失败也可能带回已完成结果和 additionalContexts，仍要留存。
            if (error instanceof ToolBatchExecutionError) budget.glossaryBatch = error.partial
            budget.glossary = {
                // ...failure 先复制“跳过”状态的全部字段，后面写的同名字段再覆盖它们。
                ...failure, status: 'error',
                reason: signal.aborted ? 'aborted' : reason,
                // instanceof Error 判断它是不是错误对象：是就取 message，不是就转成字符串。
                receipt, error: error instanceof Error ? error.message : String(error),
            }
            // 用户中止必须继续向上传播，不能吞掉中止并启动下一次模型请求。
            signal.throwIfAborted()
            ctx.logger.warn('RAG glossary precheck failed: ' + reason)
        }
        // 取出上面保存的预查结果；只在查到术语且有精简文字时注入。
        const context = budget.glossary
        // 已中止、已注入过、状态不是 matched、没有文字、没有自动调用编号，任一成立就原样返回。
        // context?.status 在 context 为 undefined 时得到 undefined；这一行通过后，TypeScript 知道 context 是正常回执。
        if (
            signal.aborted || budget.glossaryInjected || context?.status !== 'matched'
            || !context.text || budget.glossaryAutoCallId === undefined
        ) return decision
        // createUserMessage 自动生成消息编号并冻结内容；source 标明这是插件上下文，
        // 下一回合只提取 source.kind=user，因此不会把这里的文字当成人的新问题。
        const message = createUserMessage({
            // 来源里记下回合号和自动调用编号，看日志时能对上是哪一次预查。
            source: {
                kind: 'zotero-rag-glossary', turn, callId: budget.glossaryAutoCallId,
            },
            // 正文只有 glossary.ts 生成的精简文字，不含完整回执。
            content: [{ type: 'text', text: context.text }],
        })
        budget.glossaryInjected = true
        // 展开原决策以保留 startsRequestSeries 等字段，不能只重建 kind/messages。
        // 不修改原 messages 数组；Harness 会把新消息写成 user/message，再构建请求。
        // 前面已排除 reject，这里的 decision 一定是 enter，所以有 messages。
        // { ...decision, messages: ... } 先复制原决策的全部字段，再用新数组覆盖 messages；
        // [...decision.messages, message] 是原有消息加上新消息组成的新数组，新消息排在最后。
        return { ...decision, messages: [...decision.messages, message] }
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
        // 三种只读术语查询共用独立预算，避免换工具绕过查询次数。
        // includes 判断工具名是不是这三个之一，结果是 true 或 false。
        const termQuery = [
            'mcp__zotero__match_zotero_abstract_terms',
            'mcp__zotero__lookup_zotero_abstract_abbreviations',
            'mcp__zotero__extract_zotero_abstract_abbreviations',
        ].includes(exec.name)
        // 术语候选和术语建库本身不代表取得回答证据，模型主动调用也一样。
        const termTool = termQuery || exec.name === 'mcp__zotero__build_zotero_abstract_glossary'
        // 只有检索、扩展、渲染等取证工具，才把本回合记为 Zotero 问答，回合结束时做引用校验。
        if (budget !== undefined && exec.name.startsWith('mcp__zotero__') && !termTool) {
            budget.observed.add('zotero')
        }
        // 术语查询单独计数，不占正文检索的 3 次；exec.agent 为 undefined 时不是 agent 发起的调用，不计数。
        if (termQuery && exec.agent !== undefined) {
            if (budget === undefined) {
                return {kind: 'deny', reason: 'RAG turn budget is not initialized.'}
            }
            // 自动预查已在调用前计数；关联编号相同则不重复计数。
            if (exec.callId !== budget.glossaryAutoCallId) {
                if (budget.glossaryQueries >= 2) {
                    return {kind: 'deny', reason: 'RAG glossary query limit reached for this turn.'}
                }
                budget.glossaryQueries += 1
            }
            // 计数后直接放行，不再走下面正文检索等预算的判断。
            return next()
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
                reason: 'RAG ' + field + ' limit reached for this turn. ' + 'Use already accepted evidence or insufficient evidence. ' + 'Do not retry or bypass this limit through other tools.'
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
        // 本回合没有调用 zotero 取证工具（只查术语不算），不是 Zotero 问答，不校验。
        if (!budget.observed.has('zotero')) return
        // 本回合登记的全部证据：直接命中的句子和各扩展会话的最新窗口。
        const sources = [
            ...budget.candidatesById.values(),
            ...budget.evidenceBySession.values(),
        ]
        const error = checkAnswerCitations(budget.answerText, {sources, observed: budget.observed,})
        // 校验通过，只写日志。
        if (error === undefined) {
            ctx.logger.info('RAG source declaration and text citation checks passed.')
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