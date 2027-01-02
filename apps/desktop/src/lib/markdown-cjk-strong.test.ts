import remarkGfm from 'remark-gfm'
import remarkParse from 'remark-parse'
import { unified } from 'unified'
import { describe, expect, it } from 'vitest'

import { normalizeCjkFlankingStrong } from './markdown-cjk-strong'
import { preprocessMarkdown } from './markdown-preprocess'

interface MdNode {
  children?: MdNode[]
  type: string
  value?: string
}

function collectNodes(markdown: string, type: string): MdNode[] {
  const tree = unified().use(remarkParse).use(remarkGfm).parse(markdown) as unknown as MdNode
  const found: MdNode[] = []

  const walk = (node: MdNode) => {
    if (node.type === type) {
      found.push(node)
    }

    node.children?.forEach(walk)
  }

  walk(tree)

  return found
}

describe('normalizeCjkFlankingStrong', () => {
  it.each([
    ['corner brackets', '一份**「冲突归零」**的报告', '一份<strong>「冲突归零」</strong>的报告'],
    ['trailing percent before CJK', '提升**100%**的效果', '提升<strong>100%</strong>的效果'],
    ['curly double quotes inside CJK', '所谓**“重点”**问题', '所谓<strong>“重点”</strong>问题'],
    ['fullwidth parentheses inside CJK', '注意**（说明）**细节', '注意<strong>（说明）</strong>细节'],
    ['black lenticular brackets inside CJK', '开启**【标题】**模式', '开启<strong>【标题】</strong>模式'],
    ['book title marks inside CJK', '详见**《书名》**原文', '详见<strong>《书名》</strong>原文'],
    ['double corner brackets inside CJK', '包含**『测试』**用例', '包含<strong>『测试』</strong>用例'],
    ['Japanese Hiragana with corner brackets', 'これは**「テスト」**です', 'これは<strong>「テスト」</strong>です'],
    ['Korean Hangul with trailing percent', '성능을**100%**향상', '성능을<strong>100%</strong>향상'],
    ['ASCII symbol after CJK opener', '修复**#123**问题', '修复<strong>#123</strong>问题'],
    ['ASCII parens inside CJK', '支持**(v2)**版本', '支持<strong>(v2)</strong>版本'],
    ['line-start punctuation closing before CJK', '**“重点”**说明', '<strong>“重点”</strong>说明'],
    ['line-end punctuation opening after CJK', '一份**「重点」**', '一份<strong>「重点」</strong>']
  ])('rescues %s into <strong> without emitting U+200B', (_label, input, expected) => {
    const output = normalizeCjkFlankingStrong(input)

    expect(output).toBe(expected)
    expect(output).not.toContain('\u200b')
  })

  it('rescues multiple CJK punctuation-flanking spans on the same line while leaving valid CommonMark intact', () => {
    const input =
      '我把当前 `SOUL.md` 的 **6 处真实逻辑炸点**逐个拆出来，再给你一份**「冲突归零、但 100% 锁死原有文风」**的改写草案，提升**100%**的效果。'
    const output = normalizeCjkFlankingStrong(input)

    expect(output).toBe(
      '我把当前 `SOUL.md` 的 **6 处真实逻辑炸点**逐个拆出来，再给你一份<strong>「冲突归零、但 100% 锁死原有文风」</strong>的改写草案，提升<strong>100%</strong>的效果。'
    )
    expect(output).not.toContain('\u200b')
  })

  it('preserves nested inline code, inline math, and links inside rescued strong spans', () => {
    expect(normalizeCjkFlankingStrong('包含**「内联 `SOUL.md` 代码」**的句子')).toBe(
      '包含<strong>「内联 `SOUL.md` 代码」</strong>的句子'
    )
    expect(normalizeCjkFlankingStrong('公式**「$x**2 + 1$」**的结果')).toBe('公式<strong>「$x**2 + 1$」</strong>的结果')
    expect(normalizeCjkFlankingStrong('查看**「[文档](https://example.com/a**b)」**说明')).toBe(
      '查看<strong>「[文档](https://example.com/a**b)」</strong>说明'
    )
  })

  it('leaves valid CommonMark bold spans completely untouched', () => {
    const cases = [
      '**bold**',
      'Plain **bold** text and **“quoted”** words.',
      '这是一份**纯中文加粗**的报告',
      '这是 **「带空格」** 的报告',
      '**“重点”**',
      '**（说明）**',
      '**【标题】**',
      '**《书名》**',
      '**『测试』**',
      '中文，**「逗号后」**。',
      '一份***「斜粗体」***的报告',
      '编辑 **/etc/hosts** 和 **src/foo/** 目录',
      '****'
    ]

    for (const input of cases) {
      expect(normalizeCjkFlankingStrong(input)).toBe(input)
    }
  })

  it('preserves inline code spans and fenced code blocks untouched', () => {
    expect(normalizeCjkFlankingStrong('内联 `**「code」**` 和 ``a**「b」**c`` 原样保留')).toBe(
      '内联 `**「code」**` 和 ``a**「b」**c`` 原样保留'
    )

    const fenced = [
      '前文**「重点」**说明',
      '',
      '```md',
      '一份**「冲突归零」**的报告',
      '```',
      '',
      '~~~markdown',
      '提升**100%**的效果',
      '~~~',
      '',
      '后文**『测试』**结束'
    ].join('\n')

    expect(normalizeCjkFlankingStrong(fenced)).toBe(
      [
        '前文<strong>「重点」</strong>说明',
        '',
        '```md',
        '一份**「冲突归零」**的报告',
        '```',
        '',
        '~~~markdown',
        '提升**100%**的效果',
        '~~~',
        '',
        '后文<strong>『测试』</strong>结束'
      ].join('\n')
    )
  })

  it('preserves inline math, display math, URLs, and link destinations untouched', () => {
    expect(normalizeCjkFlankingStrong('公式 $a**「b」**c$ 和 $$x**「y」**z$$ 保持原样')).toBe(
      '公式 $a**「b」**c$ 和 $$x**「y」**z$$ 保持原样'
    )

    const displayMath = ['$$', 'a**「b」**c', '$$', '', '一份**「重点」**说明'].join('\n')
    expect(normalizeCjkFlankingStrong(displayMath)).toBe(
      ['$$', 'a**「b」**c', '$$', '', '一份<strong>「重点」</strong>说明'].join('\n')
    )

    const linkLine = '访问 <https://example.com/a**「b」**c> 与 [链接](https://example.com/a**「b」**c)'
    expect(normalizeCjkFlankingStrong(linkLine)).toBe(linkLine)

    expect(
      normalizeCjkFlankingStrong('参考 [Foo](https://en.wikipedia.org/wiki/Foo_(bar)) 的一份**「重点」**说明')
    ).toBe('参考 [Foo](https://en.wikipedia.org/wiki/Foo_(bar)) 的一份<strong>「重点」</strong>说明')
  })

  it('preserves glob patterns untouched and prevents them from hijacking adjacent CJK strong spans', () => {
    expect(normalizeCjkFlankingStrong('Match **/*.ts and src/**/index.ts and lib/**')).toBe(
      'Match **/*.ts and src/**/index.ts and lib/**'
    )
    expect(normalizeCjkFlankingStrong('匹配 **/*.ts 文件')).toBe('匹配 **/*.ts 文件')
    expect(normalizeCjkFlankingStrong('扫描 src/**/index.ts 中的**「重点」**内容')).toBe(
      '扫描 src/**/index.ts 中的<strong>「重点」</strong>内容'
    )
    expect(normalizeCjkFlankingStrong('匹配 **/*.ts 中的**「重点」**内容')).toBe(
      '匹配 **/*.ts 中的<strong>「重点」</strong>内容'
    )
    expect(normalizeCjkFlankingStrong('修改**「src/**/index.ts」**文件')).toBe(
      '修改<strong>「src/**/index.ts」</strong>文件'
    )
  })

  it('does not break or emit unclosed tags on streaming partial openers or escaped asterisks', () => {
    const partialCases = ['**「未闭合', '一份**「未闭合', '提升**100%', '所谓**“未闭合', '一份\\**「冲突归零」**的报告']

    for (const input of partialCases) {
      const output = normalizeCjkFlankingStrong(input)

      expect(output).toBe(input)
      expect(output).not.toContain('<strong>')
      expect(output).not.toContain('\u200b')
    }
  })

  it('scopes pairing within GFM table cells and preserves escaped pipes', () => {
    expect(normalizeCjkFlankingStrong('| 一份**「未闭合 | 另一份**「重点」**说明 |')).toBe(
      '| 一份**「未闭合 | 另一份<strong>「重点」</strong>说明 |'
    )
    expect(normalizeCjkFlankingStrong('| 一份**「A \\| B」**说明 | 提升**100%**效果 |')).toBe(
      '| 一份<strong>「A \\| B」</strong>说明 | 提升<strong>100%</strong>效果 |'
    )
  })
})

describe('preprocessMarkdown / CJK punctuation-flanking strong integration', () => {
  it('rescues CJK punctuation-flanking strong spans without escaping <strong> or inserting U+200B', () => {
    // Verify CommonMark 0.30 natively fails to parse isolated CJK flanking spans without rescue.
    expect(collectNodes('一份**「冲突归零」**的报告', 'strong')).toHaveLength(0)
    expect(collectNodes('提升**100%**的效果', 'strong')).toHaveLength(0)

    const raw = '一份**「冲突归零」**的报告，提升**100%**的效果，修复**$100**账单。'
    const preprocessed = preprocessMarkdown(raw)

    expect(preprocessed).toBe(
      '一份<strong>「冲突归零」</strong>的报告，提升<strong>100%</strong>的效果，修复<strong>\\$100</strong>账单。'
    )
    expect(preprocessed).not.toContain('&lt;strong&gt;')
    expect(preprocessed).not.toContain('\u200b')
    expect(collectNodes(preprocessed, 'strong')).toHaveLength(0)
    expect(collectNodes(preprocessed, 'html').map(node => node.value)).toEqual([
      '<strong>',
      '</strong>',
      '<strong>',
      '</strong>',
      '<strong>',
      '</strong>'
    ])
  })

  it('preserves fenced code, inline code, math, directives, links, and globs through preprocessMarkdown', () => {
    const input = [
      '内联 `**「code」**`、公式 $x**2 + y**2$、块公式 $$x**「y」**z$$、路径 **/*.ts 与 [链接](https://example.com/a**「b」**c)。',
      '',
      '::onboarding{step="handoff" task="T" brief="一份**「冲突归零」**的报告" plan="build"}',
      '',
      '```ts',
      'const label = "一份**「冲突归零」**的报告"',
      '```',
      '',
      '一份**「冲突归零」**的报告与 **「常规」** 粗体。'
    ].join('\n')

    const output = preprocessMarkdown(input)

    expect(output).toContain('`**「code」**`')
    expect(output).toContain('$x**2 + y**2$')
    expect(output).toContain('$$x**「y」**z$$')
    expect(output).toContain('**/*.ts')
    expect(output).toContain('[链接](https://example.com/a**「b」**c)')
    expect(output).toContain('brief="一份\\*\\*「冲突归零」\\*\\*的报告"')
    expect(output).toContain('const label = "一份**「冲突归零」**的报告"')
    expect(output).toContain('一份<strong>「冲突归零」</strong>的报告与 **「常规」** 粗体。')
    expect(output).not.toContain('\u200b')
  })
})
