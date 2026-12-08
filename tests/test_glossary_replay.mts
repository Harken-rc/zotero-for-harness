import assert from 'node:assert/strict'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm'
import SessionStore, { Session, SessionId } from '@deepseek-ai/dsh-session'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime, { defineTool } from '@deepseek-ai/dsh-tools'
import * as NativeToolExecutor from '@deepseek-ai/dsh-tool-executor-native'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import { MockAdapter, textResponse } from '../deepseek-harness/packages/core/agent-loop/tests/mock-adapter.ts'
import { apply } from '../scratch-plugin/src/my-plugin.ts'

// 只创建内存 Harness；模型使用脚本适配器，工具返回合成回执，不连接真实模型或 Zotero。
const ctx = new Context()
try {
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SystemPrompt)
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(NativeToolExecutor)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(AgentLoop, { agents: [] })
    const adapter = new MockAdapter([textResponse('done')])
    ctx.llm.registerAdapter(['mock'], adapter)
    apply(ctx)
    let calls = 0
    let callId = ''
    ctx.tools.register(defineTool({
        name: 'mcp__zotero__match_zotero_abstract_terms',
        description: 'Synthetic glossary query for replay verification.',
        parameters: {
            question: { type: 'string', required: true },
            sources_per_term: { type: 'number' },
        },
        output: {
            schema: { type: 'json' },
            render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
        },
        async execute(args, exec) {
            calls += 1
            callId = exec.callId
            return { structuredContent: {
                source_kind: 'zotero_abstract_terms', source_field: 'abstract',
                question: args.question, status: 'matched', reason: '', match_count: 1,
                matches: [{
                    short_form: 'MMS', long_form: 'Magnetospheric Multiscale',
                    mentions: [{ matched_field: 'short_form', matched_text: 'MMS', case_exact: true }],
                    sources: [{
                        title: 'Example', evidence: 'Magnetospheric Multiscale (MMS)',
                        abstract_sha256: 'TRACE_ONLY_HASH', doi: '10.test/TRACE_ONLY',
                    }],
                }],
            } }
        },
    }))
    const agent = await ctx.agentLoop.create(SessionId('glossary-live'), {
        provider: 'mock', model: 'mock',
    })
    const idle = new Promise<void>(resolve => {
        const dispose = ctx.on('agent/status', ({ agent: subject, status }) => {
            if (subject === agent && status === 'idle') { dispose(); resolve() }
        })
    })
    agent.followup(createUserMessage({
        source: { kind: 'user' }, content: [{ type: 'text', text: 'MMS' }],
    }))
    await idle
    assert.equal(calls, 1)
    assert.equal(adapter.requests.length, 1)
    const events = agent.session.snapshotEvents()
    const injected = events.filter(event =>
        event.type === 'user/message' && event.data.source.kind === 'zotero-rag-glossary')
    assert.equal(injected.length, 1)
    const event = injected[0]
    assert.ok(event && event.type === 'user/message')
    assert.ok(event.data.source.kind === 'zotero-rag-glossary')
    assert.equal(event.data.source.callId, callId)
    const request = adapter.requests[0]
    assert.ok(request)
    assert.deepEqual(request.messages.find(message => message.id === event.data.id), event.data)
    assert.equal(JSON.stringify(request.messages).includes('TRACE_ONLY_HASH'), false)
    assert.equal(events.filter(item => item.type === 'tool/call').length, 0)
    // 将日志序列化后重新创建 Session，验证消息身份、来源和文字都能重建。
    const replay = Session.create(SessionId('glossary-replay'), JSON.parse(JSON.stringify(events)))
    assert.deepEqual(replay.deriveMessages().find(message => message.id === event.data.id), event.data)
    console.log('REAL_LOOP_GLOSSARY_CALLS', calls)
    console.log('REAL_LOOP_LOGGED_INJECTIONS', injected.length)
    console.log('REQUEST_AND_REPLAY_EQUAL', true)
} finally {
    await ctx.fiber.dispose()
}
