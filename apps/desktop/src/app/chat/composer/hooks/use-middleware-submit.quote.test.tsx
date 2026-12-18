// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { encodeQuote } from '@/lib/reply-quote'

const middleware = vi.hoisted(() => ({ draft: vi.fn() }))

vi.mock('../contrib', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  runComposerMiddleware: middleware.draft
}))

import { useMiddlewareSubmit } from './use-middleware-submit'

const token = (text: string) => `@quote:\`${encodeQuote(text)}\``

async function send(text: string, draft = { text }) {
  const onSubmit = vi.fn(async () => true)
  const { result } = renderHook(() => useMiddlewareSubmit(onSubmit))

  middleware.draft.mockResolvedValueOnce(draft)
  await result.current.onSubmit(text, {})

  return onSubmit.mock.calls[0] as unknown as [string, Record<string, unknown>]
}

describe('quotes at the submit callback', () => {
  it('sends typed text that merely contains @quote: byte-for-byte', async () => {
    for (const text of [
      'see the @quote:docs page',
      'postgres://user@quote:5432/db',
      '```js\nconst s = "@quote:example";\n```',
      '    indented first line'
    ]) {
      expect((await send(text))[0]).toBe(text)
    }
  })

  it('expands a genuine quote next to its comment, leaving code exact', async () => {
    const code = 'if ok:\n    run()\nfinish()'
    const [sent] = await send(`${token(code)} why the indent?`)

    expect(sent).toBe('> if ok:\n>     run()\n> finish()\n\nwhy the indent?')
  })

  it('expands quotes on the agent-note path too, keeping what the user typed', async () => {
    const typed = `${token('first')} my take`
    const [sent, options] = await send(typed, { text: `${typed}\n\n[note]`, userText: typed } as never)

    expect(sent).toBe('> first\n\nmy take')
    expect(options.agentNote).toBe('\n\n[note]')
  })
})
