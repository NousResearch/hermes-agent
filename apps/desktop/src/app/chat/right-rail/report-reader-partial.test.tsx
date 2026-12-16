import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages/types'
import { $messages, $selectedStoredSessionId } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { $transcriptTailBySessionId } from '@/store/transcript-tail'

import { MarkdownPreview } from './preview-file'
import { ReportReader } from './report-reader'

const REPORT = [
  '# Ice report',
  '',
  '## Findings',
  '',
  'Ice floats[1] and water is densest near four degrees.[2]',
  '',
  '## Sources',
  '',
  '[1] https://example.com/ice — Why ice floats',
  '[2] https://example.org/density — Water density tables'
].join('\n')

const read = (entry: unknown, url: string) =>
  ({
    id: `m-${url}`,
    parts: [
      {
        args: { urls: [entry] },
        result: JSON.stringify({ results: [{ content: 'tables', error: null, url }] }),
        toolCallId: url,
        toolName: 'web_extract',
        type: 'tool-call'
      }
    ],
    role: 'assistant'
  }) as unknown as ChatMessage

async function evidence(sessionId?: string) {
  const { container } = render(
    <ReportReader sessionId={sessionId} text={REPORT}>
      <MarkdownPreview text={REPORT} />
    </ReportReader>
  )

  fireEvent.click(container.querySelector<HTMLElement>('[data-slot="report-outline-toggle"]')!)
  const nav = await waitFor(() => container.querySelector<HTMLElement>('[data-slot="report-outline"]')!)
  fireEvent.click(within(nav).getByRole('button', { name: 'Findings' }))

  return () =>
    Object.fromEntries(
      [...container.querySelectorAll<HTMLElement>('[data-citation-id]')].map(item => {
        const slot = item.querySelector<HTMLElement>('[data-slot="report-retrievals"]')!
        const chips = [...slot.querySelectorAll<HTMLElement>('[data-retrieval-status]')]

        return [item.dataset.citationId, chips.length ? chips.map(c => c.dataset.retrievalStatus) : slot.dataset.state]
      })
    )
}

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
})

afterEach(() => {
  cleanup()
  $messages.set([])
  $sessionStates.set({})
  $selectedStoredSessionId.set(null)
  $transcriptTailBySessionId.set({})
})

describe('ReportReader on a partly loaded chat', () => {
  it('never claims "no read" for an empty or older-rows-unloaded owner, keeps the reads it finds, and follows the tail state', async () => {
    // The selected chat is still loading: nothing is loaded, so nothing is claimed absent.
    $selectedStoredSessionId.set('owner-1')
    const loading = await evidence('owner-1')

    expect(loading()).toEqual({ 1: 'partial', 2: 'partial' })
    cleanup()

    // A side chat whose tail page left older rows unloaded: its one read still shows.
    $sessionStates.set({
      'runtime-2': { messages: [read('https://example.org/density', 'https://example.org/density')], storedSessionId: 'owner-2' }
    } as never)
    $transcriptTailBySessionId.set({
      [JSON.stringify(['', 'default', 'owner-2'])]: { nextOffset: 50, possiblyTruncated: true }
    })
    const partial = await evidence('owner-2')

    expect(partial()).toEqual({ 1: 'partial', 2: ['ok'] })

    // Backfill reaches the opening turn: only now may the reader say "none".
    act(() => $transcriptTailBySessionId.set({ 'owner-2': { nextOffset: 80, possiblyTruncated: false } }))
    expect(partial()).toEqual({ 1: 'none', 2: ['ok'] })
  })

  it('reads a search-result entry by its href when its url is empty, like the tool does', async () => {
    $sessionStates.set({
      'runtime-3': {
        messages: [read({ href: 'https://example.com/ice', title: 'Ice', url: '' }, 'https://example.com/ice')],
        storedSessionId: 'owner-3'
      }
    } as never)

    const shown = await evidence('owner-3')

    expect(shown()).toEqual({ 1: ['ok'], 2: 'none' })
  })
})
