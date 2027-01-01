import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

// Render-level regression for the prose-safety preprocessor fixes that landed
// on 2026-08-22 (upstream #50871 lone-tilde strikethrough, #53953 unknown
// html-like tokens swallowing the message tail). The preprocessor unit tests
// in markdown-text.test.ts assert on the transformed string; these mount the
// REAL production component and assert on the rendered DOM, so a wrapper that
// stopped applying the preprocess cannot pass here.
afterEach(cleanup)

describe('markdown prose renders tilde ranges and unknown tags literally', () => {
  it.each([
    [
      'CJK range list',
      '分组：奇数 1~10,11~20，其余另列。',
      (text: string) => {
        expect(text).toContain('1~10,11~20')
      }
    ],
    [
      'approximation prefixes in one paragraph',
      '收益为 3~5 倍，成本约 ~¥0.089。',
      (text: string) => {
        expect(text).toContain('3~5')
        expect(text).toContain('~¥0.089')
      }
    ]
  ])('renders %s without a strikethrough element', (_label, source, assertText) => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={source} />)

    expect(container.querySelectorAll('del, s').length, `no strikethrough for: ${source}`).toBe(0)
    assertText(container.textContent || '')
  })

  it('renders unknown html-like tokens as literal text and keeps the tail visible', () => {
    const text =
      'The proxy wraps calls in <tool_call> and results in <observation> blocks. ' +
      'Keep the rest visible after the tag. The message tail must NOT vanish.'

    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)

    expect(container.textContent).toContain('<tool_call>')
    expect(container.textContent).toContain('<observation>')
    expect(container.textContent).toContain('The message tail must NOT vanish.')
    expect(container.querySelector('tool_call')).toBeNull()
    expect(container.querySelector('observation')).toBeNull()
  })

  it.each([
    String.raw`Open C:\build\<output>\bin, then C:\x\<data>\y.`,
    String.raw`Edit C:\Users\<your user>\.hermes\config.yaml.`,
    String.raw`(C:\Users\me\.hermes), %USERPROFILE%\.ssh and $env:APPDATA\<app>\logs`,
    String.raw`Edit C:\Users\Jane Doe\.hermes\config.yaml, then C:\Program Files\<app>\.config.`
  ])('shows a Windows path as written: %s', text => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)

    expect(container.textContent).toBe(text)
  })

  it('leaves the prose after a Windows path alone', () => {
    const text = String.raw`Copy C:\a b\.x to D:\out, then <b>restart</b> if 1 < 2.`
    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)

    expect(container.textContent).toBe(String.raw`Copy C:\a b\.x to D:\out, then restart if 1 < 2.`)
  })

  it('keeps a file link whose label is a Windows path', () => {
    const text = String.raw`[C:\foo\notes.txt](<C:\foo\my notes.txt>)`
    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)

    expect(container.textContent).toContain('Open preview')
  })

  it('leaves math comparisons untouched', () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={'如果 a < b 且 2<3 则原样保留。'} />)

    expect(container.textContent).toContain('a < b')
    expect(container.textContent).toContain('2<3')
  })

  it('still renders intentional ~~strikethrough~~', () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={'保留 ~~deleted~~ 删除线。'} />)

    expect(container.querySelectorAll('del, s').length).toBeGreaterThan(0)
    expect(container.textContent).toContain('deleted')
  })
})

const STRONG_SELECTOR = 'strong, [data-streamdown="strong"]'

describe('markdown prose renders CJK punctuation-flanking strong emphasis without U+200B', () => {
  it.each([
    ['corner brackets', '一份**「冲突归零」**的报告', '「冲突归零」'],
    ['trailing percent before CJK', '提升**100%**的效果', '100%'],
    ['curly quotes inside CJK', '所谓**“重点”**问题', '“重点”'],
    ['fullwidth parens inside CJK', '注意**（说明）**细节', '（说明）'],
    ['black lenticular brackets inside CJK', '开启**【标题】**模式', '【标题】'],
    ['book title marks inside CJK', '详见**《书名》**原文', '《书名》'],
    ['double corner brackets inside CJK', '包含**『测试』**用例', '『测试』']
  ])('renders %s as strong without U+200B', (_label, source, expectedStrong) => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={source} />)

    const strong = container.querySelector(STRONG_SELECTOR)
    expect(strong?.textContent).toBe(expectedStrong)
    expect(container.textContent).not.toContain('**')
    expect(container.textContent).not.toContain('\u200b')
  })

  it('preserves nested inline code inside rescued CJK strong spans', () => {
    const source = '包含**「内联 `SOUL.md` 代码」**的句子'
    const { container } = render(<MarkdownTextContent isRunning={false} text={source} />)

    const strong = container.querySelector(STRONG_SELECTOR)
    expect(strong?.textContent).toBe('「内联 SOUL.md 代码」')
    expect(strong?.querySelector('code')?.textContent).toBe('SOUL.md')
    expect(container.textContent).not.toContain('**')
    expect(container.textContent).not.toContain('\u200b')
  })

  it('leaves inline code and unclosed CJK openers untouched without creating strong spans', () => {
    const source = '内联代码 `a**「b」**c` 与未闭合的一份**「测试'
    const { container } = render(<MarkdownTextContent isRunning={false} text={source} />)

    expect(container.querySelectorAll(STRONG_SELECTOR).length).toBe(0)
    expect(container.querySelector('code')?.textContent).toBe('a**「b」**c')
    expect(container.textContent).not.toContain('\u200b')
  })
})
