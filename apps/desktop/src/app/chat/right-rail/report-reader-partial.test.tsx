import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { provisionalTranscriptPaint } from '@/app/session/hooks/use-session-actions/provisional-transcript'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { closeRightRail, openPreview, previewTabId, setPreviewTabPinned } from '@/store/preview'
import { $connection, $messages, $selectedStoredSessionId } from '@/store/session'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { $transcriptTailBySessionId } from '@/store/transcript-tail'
import { saveTranscriptTail } from '@/store/transcript-tail-cache'

import { PreviewTilePane } from './preview'
import { MarkdownPreview } from './preview-file'
import { ReportOwnerFollowsFocus } from './report-owner-messages'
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

async function evidence(sessionId?: string, pinned = false) {
  const { container } = render(
    <ReportOwnerFollowsFocus.Provider value={pinned}>
      <ReportReader sessionId={sessionId} text={REPORT}>
        <MarkdownPreview text={REPORT} />
      </ReportReader>
    </ReportOwnerFollowsFocus.Provider>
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
  $sessionTiles.set([])
  localStorage.clear()
})

describe('ReportReader on a partly loaded chat', () => {
  it('a pinned preview keeps its file but follows the focused chat for report evidence', async () => {
    const path = '/work/ice.md'
    const target = {
      kind: 'file',
      label: 'ice.md',
      language: 'markdown',
      path,
      previewKind: 'text',
      source: path,
      url: `file://${path}`
    } as const
    const tabId = previewTabId(target, 'ice')
    const desktop = window.hermesDesktop
    const connection = $connection.get()
    try {
      $connection.set({ mode: 'local' } as never)
      window.hermesDesktop = {
        readFileText: vi.fn(async () => ({ byteSize: REPORT.length, path, text: REPORT }))
      } as never
      $selectedStoredSessionId.set('ice')
      $messages.set([read('https://example.com/ice', 'https://example.com/ice')])
      openPreview(target, 'ice')
      setPreviewTabPinned(tabId, true)
      const { container } = render(<PreviewTilePane tabId={tabId} />)
      const toggle = () => container.querySelector<HTMLElement>('[data-slot="report-outline-toggle"]')
      await waitFor(() => expect(toggle()).toBeTruthy())
      fireEvent.click(toggle()!)
      const nav = container.querySelector<HTMLElement>('[data-slot="report-outline"]')!
      fireEvent.click(within(nav).getByRole('button', { name: 'Findings' }))
      const credited = () =>
        container
          .querySelector('[data-retrieval-status="ok"]')
          ?.closest('[data-citation-id]')
          ?.getAttribute('data-citation-id')
      await waitFor(() => expect(credited()).toBe('1'))
      act(() => {
        $selectedStoredSessionId.set('water')
        $messages.set([read('https://example.org/density', 'https://example.org/density')])
      })
      await waitFor(() => expect(credited()).toBe('2'))
    } finally {
      cleanup()
      closeRightRail()
      window.hermesDesktop = desktop
      $connection.set(connection)
    }
  })

  it('never claims "no read" for an empty or older-rows-unloaded owner, keeps the reads it finds, and follows the tail state', async () => {
    // The selected chat is still loading: nothing is loaded, so nothing is claimed absent.
    $selectedStoredSessionId.set('owner-1')
    const loading = await evidence('owner-1')

    expect(loading()).toEqual({ 1: 'partial', 2: 'partial' })
    cleanup()

    // A side chat whose tail page left older rows unloaded: its one read still shows.
    $sessionStates.set({
      'runtime-2': {
        messages: [read('https://example.org/density', 'https://example.org/density')],
        storedSessionId: 'owner-2'
      }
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

  it('reads the exact tile runtime on its own gateway, and a pinned tab reads the focused chat', async () => {
    const ice = read('https://example.com/ice', 'https://example.com/ice')
    const density = read('https://example.org/density', 'https://example.org/density')
    const gatewayA = { connectionId: 'gw-a', profile: 'default' }
    const gatewayB = { connectionId: 'gw-b', profile: 'default' }

    // One stored id on two gateways is two chats: the tile is bound to gw-b's runtime.
    $sessionTiles.set([{ ownerRoute: gatewayB, runtimeId: 'rb', storedSessionId: 'twin' }])
    $sessionStates.set({
      ra: { messages: [ice, { ...ice, id: 'extra' }], owner: gatewayA, storedSessionId: 'twin' },
      rb: { messages: [density], owner: gatewayB, storedSessionId: 'twin' }
    } as never)
    $transcriptTailBySessionId.set({
      [JSON.stringify(['gw-a', 'default', 'twin'])]: { nextOffset: 50, possiblyTruncated: true },
      [JSON.stringify(['gw-b', 'default', 'twin'])]: { nextOffset: 1, possiblyTruncated: false }
    })
    const twin = await evidence('twin')

    expect(twin()).toEqual({ 1: 'none', 2: ['ok'] })
    cleanup()

    // A tab pinned in chat A renders in chat B: B's reads are the ones shown.
    $sessionStates.set({ ra: { messages: [ice], storedSessionId: 'chat-a' } } as never)
    $selectedStoredSessionId.set('chat-b')
    $messages.set([density])
    const pinned = await evidence('chat-a', true)

    expect(pinned()).toEqual({ 1: 'none', 2: ['ok'] })
  })

  it('treats a cache-painted tail as partial until the authoritative transcript replaces it', async () => {
    const filler = Array.from({ length: 40 }, (_, index) => ({
      id: `filler-${index}`,
      parts: [{ text: 'filler', type: 'text' }],
      role: 'assistant'
    }))

    // 41 messages; the cache keeps the newest 40, dropping the ice read.
    saveTranscriptTail(
      'cold',
      [read('https://example.com/ice', 'https://example.com/ice'), ...filler] as never,
      'default'
    )
    $selectedStoredSessionId.set('cold')
    const paint = provisionalTranscriptPaint('cold', () => true)
    paint.paint('default')
    expect(paint.messages).toHaveLength(40)
    const shown = await evidence('cold')

    expect(shown()).toEqual({ 1: 'partial', 2: 'partial' })

    act(() => $messages.set([...paint.messages!]))
    expect(shown()).toEqual({ 1: 'none', 2: 'none' })
  })
})
