import { describe, expect, it } from 'vitest'

import { splitStreamingUnclosedFence } from './markdown-streaming-tail'

describe('splitStreamingUnclosedFence', () => {
  it('returns null when no fence is open or tail is below threshold', () => {
    expect(splitStreamingUnclosedFence('hello world')).toBeNull()
    expect(splitStreamingUnclosedFence('```ts\nconst x = 1\n```')).toBeNull()
    expect(splitStreamingUnclosedFence('```ts\nshort', 512)).toBeNull()
  })

  it('splits a large unclosed backtick fence while preserving the settled prefix', () => {
    const prefix = '# Header\n\nIntro paragraph.\n\n'
    const body = 'const line = 1;\n'.repeat(60)
    const result = splitStreamingUnclosedFence(`${prefix}\`\`\`typescript\n${body}`, 256)

    expect(result).not.toBeNull()
    expect(result?.settledPrefix).toBe(prefix)
    expect(result?.language).toBe('typescript')
    expect(result?.codeBody).toBe(body)
  })

  it('respects CommonMark fence length and tilde markers', () => {
    const body = '```inner\nfoo\n```\n'.repeat(40)
    const text = `Lead\n\n\`\`\`\`md\n${body}`
    const result = splitStreamingUnclosedFence(text, 128)

    expect(result).not.toBeNull()
    expect(result?.language).toBe('md')
    expect(result?.codeBody).toBe(body)

    const closed = `${text}\`\`\`\`\n`
    expect(splitStreamingUnclosedFence(closed, 128)).toBeNull()

    const tilde = `Lead\n\n~~~\n${'x'.repeat(600)}`
    expect(splitStreamingUnclosedFence(tilde, 512)?.language).toBe('')
  })

  it('returns null when an unclosed fence lives inside an open reasoning block', () => {
    const insideThink = `<think>\nChecking code:\n\`\`\`ts\n${'const secret_reasoning_line = 1;\n'.repeat(60)}`
    expect(splitStreamingUnclosedFence(insideThink, 128)).toBeNull()

    const closedThenRealFence = `<think>done</think>\n\n\`\`\`ts\n${'const visible = 1;\n'.repeat(40)}`
    const result = splitStreamingUnclosedFence(closedThenRealFence, 128)
    expect(result).not.toBeNull()
    expect(result?.codeBody).toContain('const visible = 1;')
  })

  it('returns null when the unclosed fence contains a preview marker', () => {
    const withMarker = `Intro\n\n\`\`\`txt\n${'line\n'.repeat(120)}[Preview: secret](#preview:/tmp/a)\n`
    expect(splitStreamingUnclosedFence(withMarker, 128)).toBeNull()
  })
})
