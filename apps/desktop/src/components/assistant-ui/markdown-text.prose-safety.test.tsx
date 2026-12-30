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

describe('inline code preserves shell dollars', () => {
  it.each([
    ["tmux attach-session -t '$0'"],
    ['printf "%s\\n" "$1"'],
    [String.raw`printf '%s' '\$0'`],
    [String.raw`printf '%s' '\\$0'`]
  ])('renders %s verbatim during streaming and after completion', command => {
    const text = `Run \`${command}\` now.`
    const { container, rerender } = render(<MarkdownTextContent isRunning text={text} />)

    expect(container.querySelector('code')?.textContent).toBe(command)

    rerender(<MarkdownTextContent isRunning={false} text={text} />)

    expect(container.querySelector('code')?.textContent).toBe(command)
  })

  it('keeps currency and math rendering outside inline code', () => {
    const command = "tmux attach-session -t '$0'"
    const text = `Costs $5 and $10; run \`${command}\`; outcome is $4\\in A$.`
    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)

    expect(container.querySelector('code')?.textContent).toBe(command)
    expect(container.textContent).toContain('Costs $5 and $10; run')
    expect(container.querySelectorAll('.katex')).toHaveLength(1)
    expect(container.querySelector('annotation')?.textContent).toBe('4\\in A')
  })
})
