import assert from 'node:assert/strict'
import test from 'node:test'
import { checkAnswerCitations, checkCitation } from '../scratch-plugin/src/citations.ts'

/** Create a retained candidate with a fixed identity and location. */
function makeSource(text: string) {
    // 每个用例只替换原文，证据编号和页句位置保持固定。
    return {
        kind: 'candidate', evidence_id: 'SOURCE1', text,
        pdf_page: 2, start_sentence: 4, end_sentence: 4,
    }
}

/** Create a citation that targets the fixed retained candidate. */
function makeCitation(quote: string) {
    return {
        evidence_id: 'SOURCE1', quote,
        pdf_page: 2, start_sentence: 4, end_sentence: 4,
    }
}

// 三列分别为原文、模型引文、是否应当通过。
// 同时覆盖排版兼容和不得跳词、删空格、改科学符号的边界。
const cases: Array<[string, string, boolean]> = [
    ['identiﬁcation method', 'identification method', true],
    ['identification method', 'identiﬁcation method', true],
    ['ﬁeld ﬂow ﬀ ﬃ ﬄ ﬅ ﬆ', 'field flow ff ffi ffl st st', true],
    ['magnetic recon-\nnection occurs', 'magnetic reconnection occurs', true],
    ['recon-\r\n  nection', 'reconnection', true],
    ['recon\u00ad\nnection', 'reconnection', true],
    ['field-\naligned conditions', 'field-aligned conditions', true],
    ['field-\naligned conditions', 'field aligned conditions', true],
    ['field-\naligned conditions', 'fieldaligned conditions', true],
    ['low-\nlatitude recon-\nnection conditions', 'low-latitude reconnection conditions', true],
    ['re-\ncon-\nnection occurs', 'reconnection occurs', true],
    ['magnetic recon-\nnection occurs', 'magnetic recon-\nnection occurs', true],
    ['x² and 𝑥 \n are retained.', 'x² and 𝑥 are retained.', true],

    // 回归：旧版压缩空白后得到的“连字符加空格”必须继续通过。
    ['magneto-\nsphere', 'magneto- sphere', true],
    ['spectropolari-\nmetric', 'spectropolari- metric', true],
    ['recon-\nnection outﬂow occurs', '- nection outﬂow', true],

    // 不能只靠旧版通过路径：还要兼容同一引文中的连字展开。
    ['recon-\nnection outﬂow occurs', '- nection outflow', true],
    ['magneto-\nsphere ﬁeld', 'magneto- sphere field', true],
    ['low-\nlatitude recon-\nnection', 'low- latitude reconnection', true],

    // 软连字符接受原样压缩空白，也接受改成普通连字符或空格。
    ['recon\u00ad\nnection', 'recon\u00ad nection', true],
    ['recon\u00ad\nnection outﬂow', 'recon\u00ad nection outflow', true],
    ['recon\u00ad\nnection outﬂow', 'recon- nection outflow', true],
    ['recon\u00ad\nnection outﬂow', 'recon nection outflow', true],
    ['recon\u00ad\nnection outﬂow', 'recon\u00adnection outflow', true],

    // 连字展开后，断行边界两侧的局部引文也应当连续匹配。
    ['magneto-\nsphere ﬁeld', '- sphere field', true],
    ['magneto-\nsphere ﬁeld', 'magneto-', true],

    // 不得删除中间词语，或把检索补充词项当成连续原文。
    ['magnetic field does not vanish', 'magnetic field vanish', false],
    ['alpha beta gamma', 'alpha gamma', false],
    ['field-\naligned conditions', 'field aligned fieldaligned conditions', false],

    // 普通行内连字符和词间空格不能随意删除或增加。
    ['field-aligned conditions', 'fieldaligned conditions', false],
    ['can not vanish', 'cannot vanish', false],
    ['cannot vanish', 'can not vanish', false],

    // 不扩大为大小写、数学符号或其他断行形式的宽松匹配。
    ['identiﬁcation method', 'Identification method', false],
    ['x² and 𝑥', 'x2 and x', false],
    ['energy − pressure', 'energy - pressure', false],
    ['2-\nD geometry', '2D geometry', false],
    ['field-\nAligned conditions', 'fieldAligned conditions', false],
    ['alpha. recon-\nnection', 'alpha reconnection', false],
]

for (const [index, [text, quote, accepted]] of cases.entries()) {
    test('PDF quote spelling case ' + (index + 1), () => {
        const result = checkCitation(makeCitation(quote), [makeSource(text)])
        assert.equal(result === undefined, accepted, JSON.stringify({ text, quote, result }))
    })
}

test('every nonempty legacy substring remains accepted', () => {
    // 按 Unicode 码点切片，避免从数学字母的代理对中间截断。
    // 遍历压缩空白后的所有非空子串，覆盖从断词中间开始或结束的引文。
    const texts = [
        'The magneto-\nsphere ﬁeld and spectropolari-\nmetric outﬂow.',
        'The recon\u00ad\nnection outﬂow uses 𝑥².\nNext.',
    ]
    for (const text of texts) {
        const characters = [...text.replace(/\s+/g, ' ').trim()]
        for (let start = 0; start < characters.length; start++) {
            for (let end = start + 1; end <= characters.length; end++) {
                const quote = characters.slice(start, end).join('')
                if (!quote.trim()) continue
                assert.equal(
                    checkCitation(makeCitation(quote), [makeSource(text)]),
                    undefined,
                    quote,
                )
            }
        }
    }
})

test('spelling tolerance preserves location checks and readable errors', () => {
    const source = makeSource('The identiﬁcation follows recon-\nnection.')
    const citation = makeCitation('The identification follows reconnection.')
    assert.equal(checkCitation(citation, [source]), undefined)

    // 每一种位置字段都必须继续严格一致；纠错信息的单词之间必须有空格。
    for (const field of ['pdf_page', 'start_sentence', 'end_sentence'] as const) {
        assert.equal(
            checkCitation({ ...citation, [field]: 9 }, [source]),
            'Citation ' + field + ' does not match the retained window.',
        )
    }
    assert.equal(
        checkCitation({ ...citation, evidence_id: 'UNKNOWN' }, [source]),
        'Unknown or outdated evidence_id.',
    )
})

test('spelling tolerance cannot join separate evidence records', () => {
    // 两条证据各有一半内容，也不能拼出同一条连续引文。
    const sources = [
        makeSource('magnetic field'),
        { ...makeSource('vanishes here'), evidence_id: 'SOURCE2' },
    ]
    assert.notEqual(
        checkCitation(makeCitation('magnetic field vanishes here'), sources),
        undefined,
    )
})

test('empty and whitespace-only quotes remain invalid', () => {
    for (const quote of ['', ' \n\t ']) {
        assert.notEqual(
            checkCitation(makeCitation(quote), [makeSource('field')]),
            undefined,
        )
    }
})

test('answer validation uses the same spelling rules', () => {
    const source = makeSource('The identiﬁcation follows recon-\nnection.')
    const citation = makeCitation('The identification follows recon- nection.')

    // 通过回答的正式入口检查，避免只有单条引用函数支持新规则。
    const fence = String.fromCharCode(96).repeat(3)
    const answer = 'Result.\n' + fence + 'json\n'
        + JSON.stringify({ basis: 'text', citations: [citation] })
        + '\n' + fence
    assert.equal(checkAnswerCitations(answer, {
        sources: [source], observed: new Set(['text']),
    }), undefined)
})
