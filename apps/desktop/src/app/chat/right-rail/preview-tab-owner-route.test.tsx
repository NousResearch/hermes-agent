import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages/types'
import {
  $previewTabs,
  migratePreviewTabsForProfile,
  openPreview,
  type PreviewTab,
  setPreviewScope
} from '@/store/preview'
import { $activeSessionId, $connection, $messages, $selectedStoredSessionId, $sessions } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates } from '@/store/session-states'

import { PreviewTilePane } from './preview'

// The real reader behind the tile: preview.tsx → owner route → ReportReader → useOwnerMessages.
vi.mock('./preview-pane', async () => {
  const { RenderedMarkdown } = await import('./preview-file')

  return {
    PreviewPane: ({ sessionId }: { sessionId?: string }) =>
      createElement(RenderedMarkdown, { filePath: '/notes/report.md', sessionId, text: REPORT })
  }
})

const URL_ICE = 'https://example.com/ice'

const REPORT = [
  '# Ice report',
  '',
  '## Findings',
  '',
  'Ice floats.[1]',
  '',
  '## Sources',
  '',
  `[1] ${URL_ICE} — Ice`
].join('\n')

// Two gateways each hold a chat stored as `chat-1`: two different chats.
// A's chat read the page fine, B's read failed, so the chip names whose chat was read.
const GATEWAY_A: SessionOwnerRoute = { connectionId: 'gateway-a', profile: 'default' }
const GATEWAY_B: SessionOwnerRoute = { connectionId: 'gateway-b', profile: 'default' }

function read(id: string, result: unknown): ChatMessage {
  return {
    id,
    parts: [
      {
        args: { urls: [URL_ICE] },
        result: JSON.stringify({ results: [result] }),
        toolCallId: `t-${id}`,
        toolName: 'web_extract',
        type: 'tool-call'
      }
    ],
    role: 'assistant'
  } as unknown as ChatMessage
}

const onA = [read('a', { content: 'ice', error: null, url: URL_ICE })]
const onB = [read('b', { content: '', error: 'HTTP 404', url: URL_ICE })]

function runtime(owner: SessionOwnerRoute | undefined, messages: ChatMessage[]) {
  return { messages, owner, storedSessionId: 'chat-1' }
}

/** The primary pane shows gateway A's `chat-1`; `others` are further runtimes. */
function primaryOnA(others: Record<string, unknown> = {}) {
  $selectedStoredSessionId.set('chat-1')
  $activeSessionId.set('runtime-a')
  $sessionStates.set({ 'runtime-a': runtime(GATEWAY_A, onA), ...others } as never)
}

const TARGET = {
  kind: 'file',
  label: 'report.md',
  path: '/notes/report.md',
  source: '/notes/report.md',
  url: 'file:///notes/report.md'
} as const

function showTab(tab: Partial<PreviewTab>) {
  const full = { id: 'file:/notes/report.md', sessionId: 'chat-1', target: TARGET, ...tab } as PreviewTab

  $previewTabs.set([full])

  return render(createElement(PreviewTilePane, { tabId: full.id }))
}

async function chips(container: HTMLElement) {
  fireEvent.click(container.querySelector<HTMLElement>('[data-slot="report-outline-toggle"]')!)
  const nav = await waitFor(() => container.querySelector<HTMLElement>('[data-slot="report-outline"]')!)

  fireEvent.click(within(nav).getByRole('button', { name: 'Findings' }))

  return evidenceState(container)
}

function evidenceState(container: HTMLElement) {
  const slot = container.querySelector<HTMLElement>('[data-slot="report-evidence"] [data-slot="report-retrievals"]')!
  const statuses = [...slot.querySelectorAll<HTMLElement>('[data-retrieval-status]')].map(
    chip => chip.dataset.retrievalStatus
  )

  return statuses.length > 0 ? statuses.join(',') : (slot.dataset.state ?? '')
}

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
})

afterEach(() => {
  cleanup()
  $previewTabs.set([])
  setPreviewScope('default')
  $messages.set([])
  $sessionStates.set({})
  $sessions.set([])
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
})

describe('a report tab reads its own backend’s chat', () => {
  it('reads the stamped backend beside a same-id chat of another, and never falls back to it once that one unloads', async () => {
    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })

    const { container } = showTab({ connectionId: 'gateway-b', ownerProfile: 'default', pinned: false })

    expect(await chips(container)).toBe('failed')

    act(() => $sessionStates.set({ 'runtime-a': runtime(GATEWAY_A, onA) } as never))
    expect(evidenceState(container)).toBe('unavailable')
  })

  it('shows unavailable, not the primary’s reads, when its own chat was never loaded', async () => {
    primaryOnA()

    const { container } = showTab({ connectionId: 'gateway-b', ownerProfile: 'default', pinned: false })

    expect(await chips(container)).toBe('unavailable')
  })

  it('reads the primary for a stamped tab of the primary’s own backend (control)', async () => {
    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })

    const { container } = showTab({ connectionId: 'gateway-a', ownerProfile: 'default', pinned: false })

    expect(await chips(container)).toBe('ok')
  })

  it('treats a profile as part of the owner: the same connection under another profile is another chat', async () => {
    primaryOnA()

    const { container } = showTab({ connectionId: 'gateway-a', ownerProfile: 'work', pinned: false })

    expect(await chips(container)).toBe('unavailable')
  })

  it.each([
    ['a legacy tab (no connection)', {}],
    ['a tab with a connection but no vouched profile', { connectionId: 'gateway-b' }]
  ])('fails closed for %s, whichever same-id chats are loaded', async (_, stamp) => {
    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })

    const both = showTab({ ...stamp, pinned: false })

    expect(await chips(both.container)).toBe('unavailable')
    both.unmount()

    // Only one chat with the id is loaded: it may be another backend's, so still nothing.
    primaryOnA()

    const one = showTab({ ...stamp, pinned: false })

    expect(await chips(one.container)).toBe('unavailable')
  })

  it('keeps a pinned tab without a route on the focused chat', async () => {
    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })

    const { container } = showTab({ pinned: true })

    expect(await chips(container)).toBe('ok')
  })

  it('keeps a pinned tab on the focused chat whatever backend it was stamped with', async () => {
    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })

    const { container } = showTab({ connectionId: 'gateway-b', ownerProfile: 'default', pinned: true })

    expect(await chips(container)).toBe('ok')
  })
})

describe('openPreview stamps the owner’s profile from the source that names its connection', () => {
  const opened = () => $previewTabs.get().at(-1)!

  it('takes the owner row’s connection and profile together', () => {
    $sessions.set([{ connection_id: 'gateway-b', id: 'chat-1', profile: 'Work' }] as never)
    openPreview(TARGET, 'chat-1')

    expect([opened().connectionId, opened().ownerProfile]).toEqual(['gateway-b', 'Work'])
  })

  it('takes an explicit owner’s profile, else the viewed one', () => {
    setPreviewScope('bot-q')
    openPreview(TARGET, 'chat-9', undefined, 'Research', 'gateway-c')
    expect([opened().connectionId, opened().ownerProfile]).toEqual(['gateway-c', 'Research'])

    $previewTabs.set([])
    openPreview(TARGET, 'chat-9', undefined, null, 'gateway-c')
    expect([opened().connectionId, opened().ownerProfile]).toEqual(['gateway-c', 'bot-q'])
  })

  it('stamps the primary chat on screen with the viewed connection and profile, and nothing without a connection', () => {
    $selectedStoredSessionId.set('chat-2')
    $activeSessionId.set('runtime-2')
    openPreview(TARGET, 'chat-2')
    expect(opened().connectionId).toBeUndefined()
    expect(opened().ownerProfile).toBeUndefined()

    $previewTabs.set([])
    $connection.set({ connectionId: 'local' } as never)
    openPreview(TARGET, 'chat-2')
    expect([opened().connectionId, opened().ownerProfile]).toEqual(['local', 'default'])

    // Still loading (no runtime): the viewed profile is not vouched for.
    $previewTabs.set([])
    $activeSessionId.set(null)
    openPreview(TARGET, 'chat-2')
    expect([opened().connectionId, opened().ownerProfile]).toEqual(['local', undefined])
  })

  it('renames a local owner’s stamped profile with the profile, and leaves a remote one', () => {
    $previewTabs.set([
      { connectionId: 'local', id: 'file:/a', ownerProfile: 'old', sessionId: 's1', target: TARGET },
      { connectionId: 'gateway-b', id: 'file:/b', ownerProfile: 'old', sessionId: 's2', target: TARGET }
    ] as PreviewTab[])

    migratePreviewTabsForProfile('old', 'new')

    expect($previewTabs.get().map(tab => tab.ownerProfile)).toEqual(['new', 'old'])
  })
})
