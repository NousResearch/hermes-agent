import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { useEffect } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { previewConsoleState } from '@/app/chat/right-rail/preview-console-store'
import { assistantTextPart, type ChatMessage } from '@/lib/chat-messages'
import { $browserPages, noteBrowserPage } from '@/store/browser-pages'
import {
  $previewTabs,
  $previewTarget,
  closeRightRail,
  dropPreviewTabsForProfile,
  markBrowserTabPopped,
  openPreview,
  type PreviewTarget,
  setPreviewTabPinned
} from '@/store/preview'
import { $activeSessionId, $connection, $currentCwd, $messages, $selectedStoredSessionId, setSessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { usePreviewRouting } from './use-preview-routing'

const reloads = vi.hoisted(() => new Map<string, unknown[]>())

vi.mock('@/app/chat/right-rail/preview-pane', () => ({
  PreviewPane: ({ reloadRequest, tabId }: { reloadRequest?: number; tabId: string }) => {
    reloads.set(tabId, [...new Set([...(reloads.get(tabId) ?? []), reloadRequest ?? 0])])

    return null
  }
}))

const RUNTIME_SESSION_ID = '20260727_140707_edec2d'

function assistantMessage(id: string, text: string): ChatMessage {
  return { id, parts: [assistantTextPart(text)], role: 'assistant' }
}

function fileTarget(path: string): PreviewTarget {
  return { kind: 'file', label: path, path, previewKind: 'html', source: path, url: `file://${path}` }
}

function urlTarget(url: string): PreviewTarget {
  return { kind: 'url', label: url, source: url, url }
}

let handleEvent: (event: GatewayEvent) => void = () => undefined

function Harness() {
  const routing = usePreviewRouting({
    baseHandleGatewayEvent: vi.fn(),
    currentCwd: '/work',
    requestGateway: vi.fn()
  })

  useEffect(() => {
    handleEvent = routing.handleDesktopGatewayEvent
  }, [routing.handleDesktopGatewayEvent])

  return null
}

async function emitPreviewOpen(url = '/tmp/artifact-test.html', sessionId = RUNTIME_SESSION_ID) {
  await act(async () => {
    handleEvent({
      payload: { label: 'hi bestie', url },
      session_id: sessionId,
      type: 'preview.open'
    } as unknown as GatewayEvent)
  })
}

async function emitPreviewClose(url?: string, sessionId = RUNTIME_SESSION_ID) {
  await act(async () => {
    handleEvent({
      payload: url === undefined ? {} : { url },
      session_id: sessionId,
      type: 'preview.close'
    } as unknown as GatewayEvent)
  })
}

describe('preview routing', () => {
  beforeEach(() => {
    // A live session always has a runtime id; only the STORED id lags.
    $activeSessionId.set(RUNTIME_SESSION_ID)
    $currentCwd.set('/work')
    $messages.set([])
    $browserPages.set({})
    closeRightRail()
    window.localStorage.clear()

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { normalizePreviewTarget: vi.fn(async (target: string) => fileTarget(target)) }
    })
  })

  afterEach(() => {
    cleanup()
    $messages.set([])
    $browserPages.set({})
    closeRightRail()
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    window.localStorage.clear()
    vi.restoreAllMocks()
  })

  // A page kept alive for another agent's chat is still mounted: that agent's
  // project did not change, and a reload would drop what was typed into it.
  it('reloads only the pages of the agent that edited a file', async () => {
    const { PreviewTilePane } = await import('@/app/chat/right-rail/preview')
    const { recordRuntimeSessionEventScope } = await import('@/store/session-runtime-owners')

    const openPage = (runtimeId: string, profile: string, url: string) => {
      recordRuntimeSessionEventScope({ connectionId: 'local', profile, session_id: runtimeId })
      $activeSessionId.set(runtimeId)
      openPreview(urlTarget(url))

      return $previewTabs.get().at(-1)!.id
    }

    const parked = openPage('runtime-a', 'bot-a', 'http://localhost:3001')
    const edited = openPage('runtime-b', 'bot-b', 'http://localhost:3002')

    render(
      <>
        <Harness />
        <PreviewTilePane tabId={parked} />
        <PreviewTilePane tabId={edited} />
      </>
    )

    await act(async () => {
      handleEvent({
        payload: { inline_diff: 'a/app.tsx -> b/app.tsx\n' },
        session_id: 'runtime-b',
        type: 'tool.complete'
      } as unknown as GatewayEvent)
    })
    await act(async () => $activeSessionId.set('runtime-a'))

    expect(reloads.get(edited)).toHaveLength(2)
    expect(reloads.get(parked)).toHaveLength(1)

    dropPreviewTabsForProfile('bot-a')
    dropPreviewTabsForProfile('bot-b')
  })

  describe('open_preview', () => {
    // The rail used to hold a session-keyed singleton alongside its tabs, written
    // under one session-id rule and reconciled under another. A live session with
    // no stored id yet resolved to '' on the write side, so the target was set and
    // then immediately reconciled back to null — the pane flashed and vanished.
    it('keeps the tab when the stored session id arrives afterwards', async () => {
      $selectedStoredSessionId.set(null)
      render(<Harness />)

      await emitPreviewOpen()
      await waitFor(() => expect($previewTarget.get()?.path).toBe('/tmp/artifact-test.html'))

      await act(async () => {
        $selectedStoredSessionId.set('stored-1')
      })

      expect($previewTarget.get()?.path).toBe('/tmp/artifact-test.html')
    })

    it("opens a file of another machine's chat through that machine from a local window (#170532)", async () => {
      const api = vi.fn(async (_request: { connectionId?: string; path: string }) => ({ binary: false, text: '# Report' }))
      const missing = { ...fileTarget('/srv/report.md'), previewKind: 'missing' }
      Object.defineProperty(window, 'hermesDesktop', {
        configurable: true,
        value: { api, normalizePreviewTarget: vi.fn(async () => missing) }
      })
      $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
      setSessions([{ connection_id: 'box', id: RUNTIME_SESSION_ID, profile: 'default' } as SessionInfo])
      render(<Harness />)

      await emitPreviewOpen('/srv/report.md')
      await waitFor(() => expect($previewTarget.get()?.path).toBe('/srv/report.md'))

      expect(api.mock.calls.map(([request]) => request.connectionId)).toEqual(['box'])
      $connection.set(null)
      setSessions([])
    })

    it('ignores an open from a session that is not the one on screen', async () => {
      render(<Harness />)

      await act(async () => {
        handleEvent({
          payload: { url: '/tmp/other.html' },
          session_id: 'some-other-session',
          type: 'preview.open'
        } as unknown as GatewayEvent)
      })

      expect($previewTabs.get()).toHaveLength(0)
    })

    // The turn that calls open_preview is often a TILE's session while focus
    // sits on main (the user asked, then clicked elsewhere). On-screen is the
    // bar — gating on focus made an explicit "open reddit" silently vanish.
    it('honors an open from an open tile session even when main holds focus', async () => {
      const { $sessionTiles } = await import('@/store/session-states')
      const tiles = $sessionTiles.get()

      $sessionTiles.set([{ dir: 'right', runtimeId: 'tile-runtime', storedSessionId: 'stored-tile' }])
      render(<Harness />)

      try {
        await emitPreviewOpen('/tmp/from-tile.html', 'tile-runtime')

        // Honoured, and owned by the tile's session (#73890): it shows in
        // that session's drawer, not in whichever one holds focus.
        await waitFor(() =>
          expect($previewTabs.get().map(tab => [tab.target.path, tab.sessionId])).toEqual([
            ['/tmp/from-tile.html', 'stored-tile']
          ])
        )
      } finally {
        $sessionTiles.set(tiles)
      }
    })

    it('renders a tool-opened html file rather than showing its source', async () => {
      render(<Harness />)

      await emitPreviewOpen()

      await waitFor(() => expect($previewTarget.get()?.renderMode).toBe('preview'))
    })

    // Offer, don't hijack: only an explicit open_preview call opens the rail.
    it('does not infer a preview from assistant prose', async () => {
      render(<Harness />)

      await act(async () => {
        $messages.set([
          assistantMessage('a1', 'Preview: http://localhost:5173/'),
          assistantMessage('a2', 'Open /work/demo.html')
        ])
      })

      expect($previewTabs.get()).toHaveLength(0)
      expect(window.hermesDesktop.normalizePreviewTarget).not.toHaveBeenCalled()
    })

    it('does not open a preview off the back of a tool result', async () => {
      render(<Harness />)

      await act(async () => {
        handleEvent({
          payload: { inline_diff: 'a/preview-demo.html -> b/preview-demo.html\n' },
          session_id: RUNTIME_SESSION_ID,
          type: 'tool.complete'
        } as unknown as GatewayEvent)
        handleEvent({
          payload: { path: './dist/index.html' },
          session_id: RUNTIME_SESSION_ID,
          type: 'tool.complete'
        } as unknown as GatewayEvent)
      })

      expect($previewTabs.get()).toHaveLength(0)
    })
  })

  describe('close_preview', () => {
    it('closes the whole pane when no url is given', async () => {
      render(<Harness />)

      await emitPreviewOpen('/tmp/one.html')
      await emitPreviewOpen('/tmp/two.html')
      await waitFor(() => expect($previewTabs.get()).toHaveLength(2))

      await emitPreviewClose('')

      expect($previewTabs.get()).toHaveLength(0)
      expect($previewTarget.get()).toBeNull()
    })

    it('closes only the matching tab when a url is given', async () => {
      render(<Harness />)

      await emitPreviewOpen('/tmp/keep.html')
      await emitPreviewOpen('/tmp/drop.html')
      await waitFor(() => expect($previewTabs.get()).toHaveLength(2))

      await emitPreviewClose('/tmp/drop.html')

      await waitFor(() => expect($previewTabs.get()).toHaveLength(1))
      expect($previewTarget.get()?.path).toBe('/tmp/keep.html')
    })

    it('closes a Browser tab by the page it navigated to', async () => {
      render(<Harness />)
      openPreview(urlTarget('https://example.com/start'))
      const tabId = $previewTabs.get()[0].id

      previewConsoleState(tabId).append({ level: 0, message: 'Page loaded' })
      noteBrowserPage(tabId, {
        title: 'Dashboard',
        url: 'https://example.com/dashboard'
      })

      await emitPreviewClose('https://example.com/dashboard')

      expect($previewTabs.get()).toHaveLength(0)
      expect(window.localStorage.getItem('hermes.desktop.previewTabs.v2')).toBeNull()
      expect(previewConsoleState(tabId).$logs.get()).toEqual([])
    })

    it('does not remove a popped Browser tab through the persisted-url fallback', async () => {
      render(<Harness />)
      openPreview(urlTarget('https://example.com/start'))
      const tabId = $previewTabs.get()[0].id

      noteBrowserPage(tabId, {
        title: 'Dashboard',
        url: 'https://example.com/dashboard'
      })
      markBrowserTabPopped(tabId, true)
      previewConsoleState(tabId).append({ level: 0, message: 'Page loaded' })

      try {
        await emitPreviewClose('https://example.com/start')

        expect($previewTabs.get().map(tab => tab.id)).toEqual([tabId])
        expect(previewConsoleState(tabId).$logs.get()).toHaveLength(1)
      } finally {
        markBrowserTabPopped(tabId, false)
      }
    })

    it('closes only the tile session tabs when its agent closes without a url', async () => {
      const { $sessionTiles } = await import('@/store/session-states')
      const tiles = $sessionTiles.get()

      $selectedStoredSessionId.set('stored-main')
      $sessionTiles.set([{ dir: 'right', runtimeId: 'tile-runtime', storedSessionId: 'stored-tile' }])
      render(<Harness />)

      try {
        await emitPreviewOpen('/tmp/main.html')
        await emitPreviewOpen('/tmp/from-tile.html', 'tile-runtime')
        await waitFor(() => expect($previewTabs.get()).toHaveLength(2))

        await emitPreviewClose('', 'tile-runtime')

        expect($previewTabs.get().map(tab => [tab.target.path, tab.sessionId])).toEqual([
          ['/tmp/main.html', 'stored-main']
        ])
        expect($previewTarget.get()?.path).toBe('/tmp/main.html')
      } finally {
        $sessionTiles.set(tiles)
      }
    })

    it('does not let a background tile close a page another chat pinned', async () => {
      const { $sessionTiles } = await import('@/store/session-states')
      const tiles = $sessionTiles.get()

      $selectedStoredSessionId.set('stored-main')
      $sessionTiles.set([{ dir: 'right', runtimeId: 'tile-runtime', storedSessionId: 'stored-tile' }])
      render(<Harness />)

      try {
        await emitPreviewOpen('/tmp/pinned.html')
        await waitFor(() => expect($previewTabs.get()).toHaveLength(1))
        setPreviewTabPinned($previewTabs.get()[0]!.id, true)

        await emitPreviewClose('/tmp/pinned.html', 'tile-runtime')
        expect($previewTabs.get()).toHaveLength(1)

        await emitPreviewClose('/tmp/pinned.html')
        await waitFor(() => expect($previewTabs.get()).toHaveLength(0))
      } finally {
        $sessionTiles.set(tiles)
      }
    })

    it('ignores a close from a session that is not the one on screen', async () => {
      render(<Harness />)

      await emitPreviewOpen('/tmp/stay.html')
      await waitFor(() => expect($previewTabs.get()).toHaveLength(1))

      await emitPreviewClose('/tmp/stay.html', 'some-other-session')

      expect($previewTabs.get()).toHaveLength(1)
    })

    it('honors a close from an open tile session even when main holds focus', async () => {
      const { $sessionTiles } = await import('@/store/session-states')
      const tiles = $sessionTiles.get()

      $sessionTiles.set([{ dir: 'right', runtimeId: 'tile-runtime', storedSessionId: 'stored-tile' }])
      render(<Harness />)

      try {
        await emitPreviewOpen('/tmp/from-tile.html', 'tile-runtime')
        await waitFor(() => expect($previewTabs.get()).toHaveLength(1))

        await emitPreviewClose('/tmp/from-tile.html', 'tile-runtime')

        await waitFor(() => expect($previewTabs.get()).toHaveLength(0))
      } finally {
        $sessionTiles.set(tiles)
      }
    })
  })
})
