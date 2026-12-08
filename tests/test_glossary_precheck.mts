import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import test from 'node:test'
import { runInNewContext } from 'node:vm'
import { prepareGlossaryContext } from '../scratch-plugin/src/glossary.ts'
import { checkAnswerCitations } from '../scratch-plugin/src/citations.ts'

// 复用 Harness 已安装的 TypeScript；不安装依赖，也不生成编译文件。
const require = createRequire(new URL('../deepseek-harness/package.json', import.meta.url))
const ts = require('typescript')
const pluginSource = readFileSync(new URL('../scratch-plugin/src/my-plugin.ts', import.meta.url), 'utf8')
const runtime = ts.transpileModule(pluginSource, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
}).outputText
const queryName = 'mcp__zotero__match_zotero_abstract_terms'

interface BudgetView {
    glossaryQueries: number
    retrievals: number
    sessions: number
    renders: number
    observed: Set<string>
    glossary: undefined | {
        turn: number
        status: string
        reason: string
        receipt: unknown
        text: string | undefined
        candidatesById: ReadonlyMap<string, unknown>
    }
    glossaryBatch: undefined | { additionalContexts: readonly unknown[] }
    glossaryInjected: boolean
}

interface BatchInput {
    agent: object
    signal: AbortSignal
    calls: Array<{ id: string; name: string; arguments: string }>
    log?: unknown
}

class MockBatchError extends Error {
    readonly partial: unknown
    constructor(partial: unknown) {
        super('Synthetic batch failure')
        this.partial = partial
    }
}

/** Create a real user-source text message, rather than plugin context. */
function user(text: string) {
    return { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text }] }
}

/** Create one valid structured glossary receipt for the queried question. */
function receipt(question: string) {
    return {
        source_kind: 'zotero_abstract_terms', source_field: 'abstract',
        question, status: 'matched', reason: '', match_count: 1,
        matches: [{
            short_form: 'MMS', long_form: 'Magnetospheric Multiscale',
            mentions: [{ matched_field: 'short_form', matched_text: 'MMS', case_exact: true }],
            sources: [{ title: 'Example', evidence: 'Magnetospheric Multiscale (MMS)' }],
        }],
    }
}

/** Run the actual plugin hooks with an isolated tool-service double. */
function setup(options: {
    mode?: string
    unavailable?: boolean
    contexts?: unknown[]
    onExecute?: () => void
} = {}) {
    const hooks = new Map<string, (...args: unknown[]) => unknown>()
    let captured: WeakMap<object, unknown> | undefined
    // 只替换 VM 中的 WeakMap 构造器以观察私有回合状态，行为仍使用原生 WeakMap。
    // 生产代码不增加测试入口，也不改写源码中的判断或执行逻辑。
    class CapturedWeakMap extends WeakMap<object, unknown> {
        constructor() { super(); captured = this }
    }
    const inputs: BatchInput[] = []
    const scopes: unknown[] = []
    const warnings: unknown[] = []
    const injected: unknown[] = []
    const steered: unknown[] = []
    const agent = {
        inject: (message: unknown) => injected.push(message),
        steer: (message: unknown) => steered.push(message),
    }
    const hook = (name: string) => {
        const value = hooks.get(name)
        assert.ok(value, name)
        return value
    }
    const contexts = options.contexts ?? []
    let uuid = 0
    const ctx = {
        on: (name: string, handler: (...args: unknown[]) => unknown) => hooks.set(name, handler),
        systemPrompt: { section: () => {} },
        logger: { info: () => {}, warn: (value: unknown) => warnings.push(value) },
        tools: {
            get: (_name: string, scope: unknown) => {
                scopes.push(scope)
                return options.unavailable ? undefined : {}
            },
            execute: async (input: BatchInput) => {
                inputs.push(input)
                if (options.mode === 'throw') throw new Error('Synthetic executor error')
                const call = input.calls[0]
                assert.ok(call)
                // 模拟真实 ToolsService 会经过的 pre-execute/result 钩子。
                const admission = await hook('tools/pre-execute')({
                    agent: input.agent, callId: call.id, name: call.name,
                }, async () => ({ kind: 'allow' })) as { kind: string }
                assert.equal(admission.kind, 'allow')
                options.onExecute?.()
                const question = JSON.parse(call.arguments).question
                let data = receipt(question)
                if (options.mode === 'no_match' || options.mode === 'missing') {
                    data = {
                        ...data, status: options.mode,
                        reason: options.mode === 'missing' ? 'database_missing' : '',
                        matches: [], match_count: 0,
                    }
                }
                if (options.mode === 'invalid') data.match_count = 99
                if (options.mode === 'wrong_question') data.question = 'Another question'
                const result = options.mode === 'tool_error'
                    ? { isError: true, error: { message: 'Synthetic tool failure' }, content: [] }
                    : { isError: false, value: { structuredContent: data }, content: [] }
                const batch = {
                    results: options.mode === 'no_result' ? [] : [{ callId: call.id, result }],
                    additionalContexts: contexts, concluded: false,
                }
                if (options.mode === 'partial') throw new MockBatchError(batch)
                hook('tools/result')({ agent: input.agent, callId: call.id, name: call.name }, result)
                return batch
            },
        },
    }
    const exports: Record<string, unknown> = {}
    runInNewContext(runtime, {
        exports, WeakMap: CapturedWeakMap, Error,
        require: (name: string) => {
            if (name === 'node:crypto') return { randomUUID: () => 'test-' + (++uuid) }
            if (name === '@deepseek-ai/dsh-tools') return { ToolBatchExecutionError: MockBatchError }
            if (name.endsWith('/message.ts')) return {
                createUserMessage: (value: object) => ({ id: 'message-' + (++uuid), role: 'user', ...value }),
            }
            if (name.endsWith('/brand.ts')) return { ToolCallId: (value: string) => value }
            if (name === './glossary.ts') return { prepareGlossaryContext }
            if (name === './citations.ts') return { checkAnswerCitations }
            throw new Error('Unexpected runtime dependency: ' + name)
        },
    })
    const apply = exports.apply as (ctx: unknown) => void
    apply(ctx)
    const budget = (target: object = agent) => {
        const value = captured?.get(target)
        assert.ok(value)
        return value as BudgetView
    }
    const positions = new WeakMap<object, { turn: number; step: number }>()
    const step = async (
        turn: number, messages: unknown[] = [user('MMS')], target: object = agent,
        signal = new AbortController().signal, reject = false,
    ) => {
        const previous = positions.get(target)
        const position = { turn, step: previous?.turn === turn ? previous.step + 1 : 1 }
        positions.set(target, position)
        const decision = reject ? { kind: 'reject' } : { kind: 'enter', messages }
        const result = await hook('agent/pre-step')({
            agent: target, ...position, messages, signal,
        }, async () => decision)
        // 允许追加一条精简消息，但原有消息必须保留，原数组不能被改写。
        if (result !== decision) {
            const entered = result as { kind: string; messages: unknown[] }
            assert.equal(entered.kind, 'enter')
            assert.equal(entered.messages.length, messages.length + 1)
            assert.deepEqual(Array.from(entered.messages).slice(0, messages.length), messages)
        }
        return result
    }
    const manual = (name: string, id = 'manual') => hook('tools/pre-execute')({
        agent, name, callId: id,
    }, async () => ({ kind: 'allow' })) as Promise<{ kind: string }>
    return { agent, step, budget, inputs, scopes, warnings, injected, steered, hook, manual }
}

test('precheck runs once per turn and resets on the next turn', async () => {
    const h = setup()
    await h.step(1)
    const first = h.budget()
    assert.equal(first.glossary?.status, 'matched')
    assert.equal(first.glossaryQueries, 1)
    assert.equal(first.glossary?.candidatesById.has('glossary:1:1'), true)
    await h.step(1)
    assert.equal(h.inputs.length, 1)
    await h.step(2)
    assert.equal(h.inputs.length, 2)
    assert.equal(h.budget().glossaryQueries, 1)
    assert.equal(h.budget().glossary?.candidatesById.has('glossary:2:1'), true)
    assert.equal(h.budget().glossary?.candidatesById.has('glossary:1:1'), false)
    assert.equal(h.scopes[0], h.agent)
    assert.equal(h.scopes[1], h.agent)
})

for (const [name, messages] of [
    ['empty batch', []],
    ['whitespace', [user(' \n ')]],
    ['plugin context', [{ role: 'user', source: { kind: 'zotero-rag' },
        content: [{ type: 'text', text: 'MMS' }] }]],
    ['image only', [{ role: 'user', source: { kind: 'user' },
        content: [{ type: 'image' }] }]],
] as Array<[string, unknown[]]>) {
    test('skip a turn without human text: ' + name, async () => {
        const h = setup()
        await h.step(1, messages)
        await h.step(1, [user('MMS')])
        assert.equal(h.inputs.length, 0)
        assert.equal(h.budget().glossary?.status, 'skipped')
        assert.equal(h.budget().glossary?.reason, 'no_user_text')
        assert.equal(h.budget().glossaryQueries, 0)
    })
}

test('queries all human text blocks while ignoring injected text', async () => {
    const h = setup()
    await h.step(1, [
        { ...user('MMS'), content: [{ type: 'text', text: 'MMS' }, { type: 'text', text: 'KH' }] },
        { role: 'user', source: { kind: 'zotero-rag' }, content: [{ type: 'text', text: 'IGNORE' }] },
    ])
    const input = h.inputs[0]
    assert.ok(input)
    assert.deepEqual(JSON.parse(input.calls[0]?.arguments ?? ''), {
        question: 'MMS\nKH', sources_per_term: 2,
    })
    assert.equal(Object.hasOwn(input, 'log'), false)
})

test('automatic precheck neither marks Zotero evidence nor consumes PDF budgets', async () => {
    const h = setup()
    await h.step(1)
    const budget = h.budget()
    assert.equal(budget.glossaryQueries, 1)
    assert.equal(budget.observed.has('zotero'), false)
    assert.equal(budget.retrievals, 0)
    assert.equal(budget.sessions, 0)
    assert.equal(budget.renders, 0)
    await h.hook('agent/turn-stopping')({
        agent: h.agent, turn: 1, signal: new AbortController().signal,
    })
    assert.equal(h.steered.length, 0)
})

for (const mode of ['no_match', 'missing']) {
    test('records quiet status: ' + mode, async () => {
        const h = setup({ mode })
        await h.step(1)
        assert.equal(h.budget().glossary?.status, mode)
        assert.equal(h.budget().glossary?.reason, mode === 'missing' ? 'database_missing' : '')
        assert.equal(h.budget().glossary?.text, undefined)
        assert.equal(h.warnings.length, 0)
    })
}

for (const [mode, reason] of [
    ['tool_error', 'tool_error'], ['throw', 'tool_error'],
    ['no_result', 'tool_error'], ['invalid', 'invalid_receipt'],
    ['wrong_question', 'invalid_receipt'],
] as const) {
    test('records an error without retrying: ' + mode, async () => {
        const h = setup({ mode })
        await h.step(1)
        await h.step(1)
        assert.equal(h.inputs.length, 1)
        assert.equal(h.budget().glossary?.status, 'error')
        assert.equal(h.budget().glossary?.reason, reason)
        assert.equal(h.budget().glossary?.text, undefined)
        assert.equal(h.budget().glossaryQueries, 1)
    })
}

test('unavailable tool is distinct from a missing glossary database', async () => {
    const h = setup({ unavailable: true })
    await h.step(1)
    assert.equal(h.inputs.length, 0)
    assert.equal(h.budget().glossary?.status, 'error')
    assert.equal(h.budget().glossary?.reason, 'tool_unavailable')
})

for (const mode of ['ok', 'partial']) {
    test('retains additionalContexts without forwarding: ' + mode, async () => {
        const contexts = [user('FULL_TOOL_CONTEXT_MUST_NOT_BE_INJECTED')]
        const h = setup({ mode, contexts })
        await h.step(1)
        assert.equal(h.budget().glossaryBatch?.additionalContexts, contexts)
        assert.equal(h.budget().glossary?.status, mode === 'partial' ? 'error' : 'matched')
        assert.equal(h.injected.length, 0)
        assert.equal(h.steered.length, 0)
    })
}

for (const name of [
    queryName,
    'mcp__zotero__lookup_zotero_abstract_abbreviations',
    'mcp__zotero__extract_zotero_abstract_abbreviations',
    'mcp__zotero__build_zotero_abstract_glossary',
]) {
    test('model terminology call alone does not mark evidence: ' + name, async () => {
        const h = setup()
        await h.step(1, [])
        assert.equal((await h.manual(name)).kind, 'allow')
        assert.equal(h.budget().observed.has('zotero'), false)
    })
}

test('term queries share a limit and leave the PDF retrieval allowance intact', async () => {
    const h = setup()
    await h.step(1)
    assert.equal((await h.manual('mcp__zotero__lookup_zotero_abstract_abbreviations')).kind, 'allow')
    assert.equal(h.budget().glossaryQueries, 2)
    assert.equal((await h.manual(queryName, 'third-query')).kind, 'deny')
    for (let index = 0; index < 3; index++) {
        assert.equal((await h.manual('mcp__zotero__retrieve_pdf', 'pdf-' + index)).kind, 'allow')
    }
    assert.equal(h.budget().retrievals, 3)
    assert.equal(h.budget().observed.has('zotero'), true)
})

test('different agents keep separate precheck states', async () => {
    const h = setup()
    const other = {}
    await h.step(1)
    await h.step(1, [user('MMS')], other)
    assert.equal(h.inputs.length, 2)
    assert.equal(h.budget().glossaryQueries, 1)
    assert.equal(h.budget(other).glossaryQueries, 1)
})

test('rejected steps do not query the glossary', async () => {
    const h = setup()
    await h.step(1, [user('MMS')], h.agent, new AbortController().signal, true)
    assert.equal(h.inputs.length, 0)
})

test('cancellation is recorded and propagated', async () => {
    const controller = new AbortController()
    const h = setup({ onExecute: () => controller.abort(new Error('User stopped')) })
    await assert.rejects(h.step(1, [user('MMS')], h.agent, controller.signal), /User stopped/)
    assert.equal(h.budget().glossary?.status, 'error')
    assert.equal(h.budget().glossary?.reason, 'aborted')
})

test('a plugin first seen after step one does not run a late precheck', async () => {
    const h = setup()
    const messages = [user('MMS')]
    const decision = { kind: 'enter', messages }
    await h.hook('agent/pre-step')({
        agent: h.agent, turn: 1, step: 2, messages, signal: new AbortController().signal,
    }, async () => decision)
    assert.equal(h.inputs.length, 0)
    assert.equal(h.budget().glossary?.reason, 'not_first_step')
})

/** Read an entered decision without relying on the VM's object prototypes. */
function entered(value: unknown) {
    const decision = value as {
        kind: string
        startsRequestSeries?: true
        messages: Array<{
            id: string
            role: string
            source: { kind: string; turn?: number; callId?: string }
            content: Array<{ type: string; text?: string }>
        }>
    }
    assert.equal(decision.kind, 'enter')
    return decision
}

test('first matched step injects exactly the prepared text once per turn', async () => {
    const h = setup()
    const first = entered(await h.step(1))
    const message = first.messages.at(-1)
    assert.ok(message)
    assert.equal(first.messages.length, 2)
    assert.equal(message.role, 'user')
    assert.equal(message.source.kind, 'zotero-rag-glossary')
    assert.equal(message.source.turn, 1)
    assert.equal(message.source.callId, h.inputs[0]?.calls[0]?.id)
    assert.equal(message.content[0]?.text, h.budget().glossary?.text)
    assert.equal(h.budget().glossaryInjected, true)
    const later = entered(await h.step(1, []))
    assert.equal(later.messages.length, 0)
    assert.equal(h.inputs.length, 1)
    const next = entered(await h.step(2))
    assert.equal(next.messages.length, 2)
    assert.equal(next.messages.at(-1)?.source.turn, 2)
    assert.equal(h.inputs.length, 2)
})

test('injection is not included in the next human query', async () => {
    const h = setup()
    const first = entered(await h.step(1))
    const injected = first.messages.at(-1)
    assert.ok(injected)
    await h.step(2, [user('KH'), injected])
    const input = h.inputs[1]
    assert.ok(input)
    assert.equal(JSON.parse(input.calls[0]?.arguments ?? '').question, 'KH')
})

test('injection preserves downstream fields and the original message array', async () => {
    const h = setup()
    const messages = Object.freeze([user('MMS')])
    const decision = Object.freeze({ kind: 'enter', messages, startsRequestSeries: true })
    const result = entered(await h.hook('agent/pre-step')({
        agent: h.agent, turn: 1, step: 1, messages, signal: new AbortController().signal,
    }, async () => decision))
    assert.equal(result.startsRequestSeries, true)
    assert.equal(result.messages.length, 2)
    assert.equal(result.messages[0], messages[0])
    assert.equal(messages.length, 1)
})

for (const mode of ['no_match', 'missing', 'tool_error', 'invalid', 'throw']) {
    test('quiet decision remains unchanged: ' + mode, async () => {
        const h = setup({ mode })
        const messages = [user('MMS')]
        const decision = { kind: 'enter', messages }
        const result = await h.hook('agent/pre-step')({
            agent: h.agent, turn: 1, step: 1, messages, signal: new AbortController().signal,
        }, async () => decision)
        assert.equal(result, decision)
        assert.equal(h.budget().glossaryInjected, false)
    })
}

test('rejected and already-aborted decisions remain unchanged', async () => {
    for (const abort of [false, true]) {
        const h = setup()
        const controller = new AbortController()
        if (abort) controller.abort()
        const decision = abort ? { kind: 'enter', messages: [user('MMS')] } : { kind: 'reject' }
        const result = await h.hook('agent/pre-step')({
            agent: h.agent, turn: 1, step: 1, messages: [user('MMS')], signal: controller.signal,
        }, async () => decision)
        assert.equal(result, decision)
        assert.equal(h.inputs.length, 0)
        assert.equal(h.budget().glossaryInjected, false)
    }
})

test('a step without human text stays quiet', async () => {
    const h = setup()
    const result = entered(await h.step(1, []))
    assert.equal(result.messages.length, 0)
    assert.equal(h.budget().glossary?.status, 'skipped')
    assert.equal(h.budget().glossaryInjected, false)
})
