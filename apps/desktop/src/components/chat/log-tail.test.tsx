import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { LogSearchField, useLogSearch } from './log-search'
import { LogTail } from './log-tail'

afterEach(cleanup)

function Harness({ lines }: { lines: string[] }) {
  const [query, setQuery] = useState('')
  const search = useLogSearch(lines, query)

  return (
    <I18nProvider configClient={null}>
      <LogSearchField onChange={setQuery} placeholder="Search logs" search={search} value={query} />
      <LogTail emptyLabel="No logs" lines={lines} search={search} />
    </I18nProvider>
  )
}

const input = () => screen.getByRole('textbox', { name: 'Search logs' })

const marks = (container: HTMLElement, state?: 'active') =>
  container.querySelectorAll(state ? '[data-log-hit="active"]' : '[data-log-hit]')

describe('LogTail search', () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn()
  })

  it('highlights every hit in place and steps one active hit through all of them', () => {
    const { container } = render(<Harness lines={['Docker docker', 'nothing', 'DOCKER']} />)

    fireEvent.change(input(), { target: { value: 'docker' } })

    expect(marks(container)).toHaveLength(3)
    expect(container.textContent).toContain('nothing')

    const visited = new Set<string>()

    for (let step = 0; step < 3; step += 1) {
      expect(marks(container, 'active')).toHaveLength(1)
      visited.add(`${[...marks(container)].indexOf(marks(container, 'active')[0])}`)
      fireEvent.keyDown(input(), { key: 'Enter' })
    }

    expect(visited.size).toBe(3)
  })

  it('returns to the live tail when the search is cleared', () => {
    let height = 400

    vi.spyOn(HTMLElement.prototype, 'scrollHeight', 'get').mockImplementation(() => height)

    const lines = ['boot', 'needle here', 'ready']
    const { container, rerender } = render(<Harness lines={lines} />)
    const scroller = container.querySelector<HTMLElement>('[data-selectable-text]')!

    fireEvent.change(input(), { target: { value: 'needle' } })
    // Parking on a hit releases the follow, as a real scroll event would.
    scroller.scrollTop = 0
    fireEvent.scroll(scroller)

    fireEvent.change(input(), { target: { value: '' } })
    height = 900
    act(() => rerender(<Harness lines={[...lines, 'new line']} />))

    expect(scroller.scrollTop).toBe(900)
  })
})

describe('LogTail layout', () => {
  // Command Center and the MCP editor show logs in this pane: a long line wraps at the pane's
  // width. Nothing may size the log's <pre> to its longest line, which would turn every line into
  // one long row behind a horizontal scrollbar.
  it('wraps long lines instead of sizing the log to its longest line', () => {
    const { container } = render(<Harness lines={[`ERROR ${'x'.repeat(400)}`]} />)
    const pre = container.querySelector('pre')!
    const body = pre.closest('[data-slot="code-card-body"]')!

    expect(pre.className).toContain('whitespace-pre-wrap')
    expect(pre.className).not.toContain('min-w-max')
    expect(body.className).not.toContain('min-w-max')
  })
})

it('keeps copy feedback while the log grows and resets it when the source changes', async () => {
  const pending = Promise.withResolvers<boolean>()
  const writeClipboard = vi.fn(() => pending.promise)
  vi.stubGlobal('hermesDesktop', { writeClipboard })
  const pane = (source: string, lines: string[]) => (
    <I18nProvider configClient={null}>
      <LogTail emptyLabel="No logs" lines={lines} sourceKey={['server', source]} />
    </I18nProvider>
  )
  try {
    const { rerender } = render(pane('agent', ['start']))
    const button = screen.getByRole('button', { name: 'Copy' })
    fireEvent.click(button)
    rerender(pane('agent', ['start', 'ready']))
    expect(button.dataset.copyFeedback).toBe('copying')
    await act(async () => pending.resolve(true))
    expect(button.dataset.copyFeedback).toBe('copied')
    rerender(pane('stdio', ['start', 'ready']))
    expect(button.dataset.copyFeedback).toBeUndefined()
    expect(writeClipboard.mock.calls).toEqual([['start']])
  } finally {
    vi.unstubAllGlobals()
  }
})

it('keeps copy feedback on an identical poll, never on a replacement log', async () => {
  const pending = Promise.withResolvers<boolean>()
  const writeClipboard = vi.fn().mockReturnValueOnce(pending.promise).mockResolvedValue(true)
  vi.stubGlobal('hermesDesktop', { writeClipboard })
  try {
    const { rerender } = render(<Harness lines={['agent']} />)
    const button = screen.getByRole('button', { name: 'Copy' })
    fireEvent.click(button)
    rerender(<Harness lines={['agent']} />)
    expect(button.dataset.copyFeedback).toBe('copying')
    rerender(<Harness lines={['gateway']} />)
    expect(button.dataset.copyFeedback).toBeUndefined()
    await act(async () => pending.resolve(true))
    expect(button.dataset.copyFeedback).toBeUndefined()
    await act(async () => button.click())
    expect(writeClipboard.mock.calls).toEqual([['agent'], ['gateway']])
  } finally {
    vi.unstubAllGlobals()
  }
})
