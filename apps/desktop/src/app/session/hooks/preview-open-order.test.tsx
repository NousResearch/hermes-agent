// @vitest-environment jsdom
// An agent's opens and closes land in the order it made them, on the asking chat's own page, whatever the
// user has typed in it. The expected pages are what main gives.
import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type HoldableGuest, watchPreviewPageUse } from '@/app/chat/right-rail/preview-page-hold'
import { $narrowViewport } from '@/components/pane-shell/tree/store'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $rightRailActiveTabId } from '@/store/layout'
import { $previewTabs, closeRightRail, openPreview } from '@/store/preview'
import { noteRoomMemberSession, trackRoomView } from '@/store/room-views'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import type { ServerRequestContext } from './use-message-stream/gateway-event/server-request-context'
import { handleServerRequest } from './use-message-stream/gateway-event/server-requests'
import { usePreviewRouting } from './use-preview-routing'

const url = (name: string) => `https://${name}.test/`
const page = (name: string) => ({ kind: 'url', label: name, source: url(name), url: url(name) }) as const
const name = (address: string) => new URL(address).host.replace('.test', '')
const pages = () => $previewTabs.get().map(tab => name(tab.target.url))
const selected = () =>
  $previewTabs
    .get()
    .filter(tab => tab.id === $rightRailActiveTabId.get())
    .map(tab => name(tab.target.url))[0]
const stops: (() => void)[] = []

let emit: (event: GatewayEvent) => void = () => undefined

function Harness() {
  emit = usePreviewRouting({
    baseHandleGatewayEvent: vi.fn(),
    currentCwd: '/work',
    requestGateway: vi.fn()
  }).handleDesktopGatewayEvent

  return null
}

const send = (type: 'preview.close' | 'preview.open', runtimeId: string, target: string) =>
  emit({ payload: { url: url(target) }, session_id: runtimeId, type } as unknown as GatewayEvent)

const settle = () => act(() => new Promise<void>(resolve => setTimeout(resolve, 30)))

function typeInto(target: string) {
  const guest = Object.assign(globalThis.document.createElement('div'), {
    executeJavaScript: async () => true
  }) as HoldableGuest
  stops.push(watchPreviewPageUse(guest, $previewTabs.get().find(tab => tab.target.url === url(target))!.id))
}

async function groupAgent(action: 'close' | 'open', target: string) {
  const respond = vi.fn()

  handleServerRequest(
    {
      connectionId: 'local',
      decline: vi.fn(),
      fail: vi.fn(),
      id: 'srq-1',
      method: 'preview.tab',
      params: { action, cwd: '/bot', profile: 'scout', room_id: 'room-1', session_id: 'member', url: url(target) },
      profile: 'default',
      respond
    },
    {
      activeSessionIdRef: { current: 'runtime-a' },
      sessionInterrupted: () => false,
      sessionStateByRuntimeIdRef: { current: new Map() },
      updateSessionState: (_id, update) => update(createClientSessionState('runtime-a')),
      upsertToolCall: () => undefined
    } as ServerRequestContext['deps'],
    'runtime-a'
  )
  await waitFor(() => expect(respond).toHaveBeenCalled())
}

describe.each([
  ['wide', false],
  ['narrow', true]
])('in a %s window', (_width, narrow) => {
  beforeEach(() => {
    $shellChoice.set(true)
    $narrowViewport.set(narrow)
    $activeSessionId.set('runtime-a')
    $selectedStoredSessionId.set('chat-a')
    $sessionTiles.set([{ dir: 'right', runtimeId: 'runtime-b', storedSessionId: 'chat-b' }])
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { normalizePreviewTarget: async (target: string) => page(name(target)) }
    })
    render(<Harness />)
  })

  afterEach(() => {
    cleanup()
    stops.splice(0).forEach(stop => stop())
    closeRightRail()
    $previewTabs.set([])
    $sessionTiles.set([])
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $narrowViewport.set(false)
    $shellChoice.set(null)
  })

  it.each([
    ['the chat in front', 'runtime-a', []],
    ['a chat beside it', 'runtime-b', ['mine']]
  ])('keeps the order for %s', async (_who, runtimeId, others) => {
    if (runtimeId !== 'runtime-a') {
      openPreview(page('mine'))
    }

    send('preview.open', runtimeId, 'form')
    await settle()
    typeInto('form')

    send('preview.open', runtimeId, 'news')
    send('preview.open', runtimeId, 'weather')
    await settle()
    expect(pages()).toEqual([...others, 'weather'])
    expect(selected()).toBe(others[0] ?? 'weather')

    send('preview.open', runtimeId, 'news')
    send('preview.close', runtimeId, 'news')
    await settle()
    expect(pages()).toEqual(others)
  })

  it.each([
    ['in front', true],
    ['behind another tab', false]
  ])('keeps the order for a group chat %s', async (_where, visible) => {
    noteRoomMemberSession('member', 'room-1', 'scout', 'local')
    stops.push(trackRoomView('room-1', visible))
    await groupAgent('open', 'form')
    typeInto('form')
    await groupAgent('open', 'news')
    expect(pages()).toEqual(['news'])

    await groupAgent('close', 'news')
    expect(pages()).toEqual([])
  })

  it('opens nothing for a chat that is not on screen', async () => {
    send('preview.open', 'runtime-elsewhere', 'news')
    await settle()

    expect(pages()).toEqual([])
  })
})
