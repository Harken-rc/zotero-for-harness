import assert from 'node:assert/strict'
import test from 'node:test'
import { prepareGlossaryContext, GLOSSARY_CONTEXT_MAX_CHARS } from '../scratch-plugin/src/glossary.ts'

/** Create a complete candidate whose trace fields must stay out of the prompt. */
function makeCandidate(longForm = 'Magnetospheric Multiscale') {
    const evidence = longForm + ' (MMS)'
    return {
        short_form: 'MMS',
        long_form: longForm,
        variants: [{ short_form: 'MMS', long_form: longForm }],
        mentions: [{
            matched_field: 'short_form', matched_text: 'mms',
            case_exact: false, start_char: 1, end_char: 4,
        }],
        source_count: 1,
        sources_truncated: false,
        sources: [{
            library: '0', item_key: 'PAPER001', title: 'Example plasma study',
            doi: '10.test/TRACE_ONLY', abstract_sha256: 'a'.repeat(64),
            short_form: 'MMS', long_form: longForm,
            evidence, start_char: 0, end_char: evidence.length,
        }],
    }
}

/** Create the Python structured receipt, without an MCP wrapper. */
function makeReceipt() {
    return {
        source_kind: 'zotero_abstract_terms',
        source_field: 'abstract',
        question: '用mms研究磁重联',
        status: 'matched', reason: '', match_count: 1,
        matches: [makeCandidate()],
    }
}

/** Read the final JSON line of the prepared model context. */
function readProjection(context: ReturnType<typeof prepareGlossaryContext>) {
    assert.ok(context.text)
    return JSON.parse(context.text.split('\n').at(-1) ?? '')
}

test('projection retains distinct candidates and lowercase flags', () => {
    // 多义候选都进入投影，不能在这一层选义或丢弃小写匹配。
    const receipt = makeReceipt()
    receipt.matches.push(makeCandidate('Multiscale mission'))
    receipt.match_count = 2
    const context = prepareGlossaryContext(receipt, 7)
    const projected = readProjection(context)
    assert.equal(context.status, 'matched')
    assert.equal(projected.turn, 7)
    assert.deepEqual(
        projected.candidates.map((item: { mapping_id: string }) => item.mapping_id),
        ['glossary:7:1', 'glossary:7:2'],
    )
    assert.deepEqual(
        projected.candidates.map((item: { long_form: string }) => item.long_form),
        ['Magnetospheric Multiscale', 'Multiscale mission'],
    )
    assert.equal(projected.candidates[0].mentions[0].case_exact, false)
    assert.match(context.text ?? '', /case_exact=false/)
    assert.match(context.text ?? '', /ordinary word\/unit/)
    assert.equal(context.candidatesById.get('glossary:7:2'), receipt.matches[1])
})

test('projection uses a field whitelist and preserves complete trace records', () => {
    // 防止把整个回执展开进上下文，也防止整理时改写原始回执。
    const receipt = makeReceipt()
    const before = structuredClone(receipt)
    const context = prepareGlossaryContext(receipt, 1)
    const projected = readProjection(context)
    const candidate = projected.candidates[0]
    const original = receipt.matches[0]
    assert.ok(original)
    const source = original.sources[0]
    assert.ok(source)
    assert.deepEqual(Object.keys(candidate).sort(), [
        'examples', 'long_form', 'mapping_id', 'mentions', 'short_form',
    ])
    assert.deepEqual(Object.keys(candidate.mentions[0]).sort(), [
        'case_exact', 'matched_field', 'matched_text',
    ])
    assert.deepEqual(Object.keys(candidate.examples[0]).sort(), ['evidence', 'title'])
    assert.equal(candidate.examples[0].evidence, source.evidence)
    assert.equal(candidate.examples[0].title, source.title)
    assert.equal(context.text?.includes('10.test/TRACE_ONLY'), false)
    assert.equal(context.text?.includes('a'.repeat(64)), false)
    assert.equal(context.text?.includes('PAPER001'), false)
    assert.equal(context.receipt, receipt)
    assert.equal(context.candidatesById.get('glossary:1:1'), receipt.matches[0])
    assert.deepEqual(receipt, before)
})

for (const [status, reason] of [
    ['no_match', ''],
    ['missing', 'database_missing'],
    ['missing', 'table_missing'],
]) {
    test('quiet preparation for ' + status + '/' + reason, () => {
        // 不生成占位提示；状态和原因留给下一步的回合状态保存。
        const receipt = { ...makeReceipt(), status, reason, match_count: 0, matches: [] }
        const context = prepareGlossaryContext(receipt, 1)
        assert.equal(context.text, undefined)
        assert.equal(context.candidatesById.size, 0)
        assert.equal(context.status, status)
        assert.equal(context.reason, reason)
        assert.equal(context.receipt, receipt)
    })
}

test('IDs are deterministic within a turn and distinct across turns', () => {
    // 防止全局计数器让同一准备操作重跑时编号漂移。
    // 是否调用一次、是否注入一次由后续回合钩子的测试负责。
    const receipt = makeReceipt()
    const first = prepareGlossaryContext(receipt, 4)
    const repeated = prepareGlossaryContext(receipt, 4)
    const nextTurn = prepareGlossaryContext(receipt, 5)
    assert.equal(first.text, repeated.text)
    assert.deepEqual([...first.candidatesById.keys()], [...repeated.candidatesById.keys()])
    assert.equal(nextTurn.candidatesById.has('glossary:4:1'), false)
    assert.equal(nextTurn.candidatesById.has('glossary:5:1'), true)
})

test('examples are capped without losing the complete source list', () => {
    // 只限制展示出处，不减少候选，也不截断账本中的原始来源。
    const receipt = makeReceipt()
    const candidate = receipt.matches[0]
    assert.ok(candidate)
    const source = candidate.sources[0]
    assert.ok(source)
    candidate.sources.push(
        { ...source, item_key: 'PAPER002', title: 'Second study' },
        { ...source, item_key: 'PAPER003', title: 'THIRD_SOURCE_TRACE_ONLY' },
    )
    candidate.source_count = 3
    const context = prepareGlossaryContext(receipt, 1)
    assert.equal(readProjection(context).candidates[0].examples.length, 2)
    assert.equal(context.text?.includes('THIRD_SOURCE_TRACE_ONLY'), false)
    assert.equal(context.receipt.matches, receipt.matches)
    assert.equal(candidate.sources.length, 3)
})

test('case-exact matches retain their flag without changing mention text', () => {
    const receipt = makeReceipt()
    receipt.question = '用MMS研究'
    const candidate = receipt.matches[0]
    assert.ok(candidate)
    const original = candidate.mentions[0]
    assert.ok(original)
    original.matched_text = 'MMS'
    original.case_exact = true
    const mention = readProjection(prepareGlossaryContext(receipt, 1))
        .candidates[0].mentions[0]
    assert.equal(mention.matched_text, 'MMS')
    assert.equal(mention.case_exact, true)
})

const invalidReceipts: Array<[string, unknown]> = [
    ['null', null],
    ['array', []],
    ['MCP wrapper', { structuredContent: makeReceipt() }],
    ['wrong source', { ...makeReceipt(), source_kind: 'other_tool' }],
    ['wrong field', { ...makeReceipt(), source_field: 'pdf' }],
    ['wrong count', { ...makeReceipt(), match_count: 2 }],
    ['unknown status', { ...makeReceipt(), status: 'ready' }],
    ['false no_match', { ...makeReceipt(), status: 'no_match' }],
    ['empty matched', { ...makeReceipt(), matches: [], match_count: 0 }],
    ['unknown missing reason', {
        ...makeReceipt(), status: 'missing', reason: 'broken', matches: [], match_count: 0,
    }],
    ['empty long form', {
        ...makeReceipt(), matches: [{ ...makeCandidate(), long_form: '' }],
    }],
    ['string case flag', {
        ...makeReceipt(), matches: [{
            ...makeCandidate(),
            mentions: [{ matched_field: 'short_form', matched_text: 'mms', case_exact: 'false' }],
        }],
    }],
    ['missing examples', {
        ...makeReceipt(), matches: [{ ...makeCandidate(), sources: [] }],
    }],
]

for (const [name, value] of invalidReceipts) {
    test('reject malformed receipt: ' + name, () => {
        // 外层包装或损坏的回执不能被静默当成 no_match。
        assert.throws(() => prepareGlossaryContext(value, 1), TypeError)
    })
}

for (const turn of [0, -1, 1.5, NaN, Number.MAX_SAFE_INTEGER + 1]) {
    test('reject invalid turn: ' + String(turn), () => {
        assert.throws(() => prepareGlossaryContext(makeReceipt(), turn), TypeError)
    })
}

test('context at the character limit fits; one more character drops the whole candidate', () => {
    // 只增加 ASCII 题名，长度每次恰好增加一；不依赖固定的说明文字长度。
    const receipt = makeReceipt()
    const candidate = receipt.matches[0]
    assert.ok(candidate)
    const source = candidate.sources[0]
    assert.ok(source)
    source.title = ''
    const base = prepareGlossaryContext(receipt, 1)
    assert.ok(base.text)
    const padding = GLOSSARY_CONTEXT_MAX_CHARS - base.text.length
    assert.ok(padding > 0)
    source.title = 'x'.repeat(padding)
    const exact = prepareGlossaryContext(receipt, 1)
    assert.equal(exact.text?.length, GLOSSARY_CONTEXT_MAX_CHARS)
    assert.equal(readProjection(exact).truncated, false)
    assert.equal(exact.shownCandidateIds.size, 1)
    source.title += 'x'
    const over = prepareGlossaryContext(receipt, 1)
    assert.ok(over.text)
    assert.ok(over.text.length <= GLOSSARY_CONTEXT_MAX_CHARS)
    assert.equal(readProjection(over).truncated, true)
    assert.equal(readProjection(over).candidates.length, 0)
    assert.equal(over.candidatesById.size, 1)
    assert.equal(over.shownCandidateIds.size, 0)
})

test('truncation retains the full registry and lists only displayed IDs', () => {
    const receipt = makeReceipt()
    receipt.matches = Array.from({ length: 40 }, (_, index) => makeCandidate('Meaning ' + index))
    receipt.match_count = receipt.matches.length
    const context = prepareGlossaryContext(receipt, 2)
    const projected = readProjection(context)
    assert.ok(context.text)
    assert.ok(context.text.length <= GLOSSARY_CONTEXT_MAX_CHARS)
    assert.equal(projected.truncated, true)
    assert.equal(projected.total_candidates, 40)
    assert.equal(projected.shown_candidates, projected.candidates.length)
    assert.ok(projected.shown_candidates > 0)
    assert.ok(projected.shown_candidates < 40)
    assert.equal(context.candidatesById.size, 40)
    assert.deepEqual([...context.shownCandidateIds],
        projected.candidates.map((item: { mapping_id: string }) => item.mapping_id))
    assert.equal(context.shownCandidateIds.has('glossary:2:40'), false)
    assert.equal(context.candidatesById.has('glossary:2:40'), true)
})
