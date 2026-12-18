import type { SessionMemorySnapshotResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { SimplifiedNewSession } from '@/app/chat/sidebar/simplified-new-session'
import { useFreshSessionRequest } from '@/app/contrib/wiring-effects'
import { useSessionActions } from '@/app/session/hooks/use-session-actions'
import { invalidateContextBreakdown } from '@/app/shell/hooks/use-context-breakdown'
import { useStatusbarItems } from '@/app/shell/hooks/use-statusbar-items'
import { $freshDraftKey, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  $newChatProfile,
  $newChatRoute,
  $profiles,
  pinNewChatRoute,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions, setActiveSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { setStatusbarItemVisible } from '@/store/statusbar-prefs'
import { stubResizeObserver } from '@/test/jsdom'

// The memory receipt in the context popover, driven through the real statusbar item, session actions
// and fresh-session wiring (LIFE-027): the receipt follows the chat AND the agent owning it, refetches
// when the prompt is rebuilt outside a turn, and its "Start a new chat" opens a draft for that agent.

const side = (entries: number) => ({
  chars: entries * 3,
  entries,
  fingerprint: entries ? 'sha256:00' : null,
  loaded: entries ? ('loaded' as const) : ('none' as const)
})

const CHANGED: SessionMemorySnapshotResult = {
  fresh_chat_recommended: true,
  scopes: [
    { chat: side(0), current: side(1), scope: 'memory', status: 'changed' },
    { chat: side(0), current: side(0), scope: 'user', status: 'same' }
  ],
  stale: true,
  state: 'known'
}

let calls: { id: string; resolve: (value: SessionMemorySnapshotResult) => void }[] = []

function requestGateway<T>(method: string, params?: Record<string, unknown>): Promise<T> {
  if (method === 'session.memory_snapshot') {
    return new Promise(resolve => calls.push({ id: String(params?.session_id), resolve: resolve as never }))
  }

  return new Promise(() => {})
}

const statusbarOptions = {
  agentsOpen: false,
  changeSessionCwd: async () => {},
  chatOpen: true,
  commandCenterOpen: false,
  extraLeftItems: [],
  extraRightItems: [],
  freshDraftReady: false,
  gatewayState: 'open',
  inferenceStatus: null,
  openAgents: () => {},
  openCommandCenterSection: () => {},
  requestGateway,
  statusSnapshot: null,
  toggleCommandCenter: () => {}
} as unknown as Parameters<typeof useStatusbarItems>[0]

const sessionRefs = {
  activeSessionIdRef: { current: 'shared' },
  busyRef: { current: false },
  creatingSessionRef: { current: false },
  getRoutedStoredSessionId: () => $selectedStoredSessionId.get(),
  getRouteToken: () => 0,
  requestGateway,
  resetViewSync: () => {},
  runtimeIdByStoredSessionIdRef: { current: new Map() },
  selectedStoredSessionIdRef: { current: 'shared' },
  sessionStateByRuntimeIdRef: { current: new Map() }
}

function ContextPopover({ open = true }: { open?: boolean }) {
  const { startFreshSessionDraft } = useSessionActions({
    ...sessionRefs,
    activeSessionId: useStore($activeSessionId),
    navigate: useNavigate(),
    selectedStoredSessionId: useStore($selectedStoredSessionId)
  } as unknown as Parameters<typeof useSessionActions>[0])

  useFreshSessionRequest(startFreshSessionDraft)

  const content = useStatusbarItems(statusbarOptions).statusbarItems.find(item => item.id === 'context-usage')?.menuContent

  // The statusbar dropdown mounts its content only while open, like this.
  return <>{open && (typeof content === 'function' ? content(() => {}) : content)}</>
}

/** Focus a stored chat owned by `profile` (or a draft with none). */
function focus(id: null | string, profile: string) {
  $activeGatewayProfile.set(profile)
  $sessions.set(id ? [{ connection_id: 'local', id, profile } as never] : [])
  $selectedStoredSessionId.set(id)
  setActiveSessionId(id)
}

async function openReceipt() {
  calls = []
  setStatusbarItemVisible('context-usage', true)
  focus('shared', 'first')
  render(
    <MemoryRouter>
      <ContextPopover />
    </MemoryRouter>
  )
  await act(async () => {})
  expect(calls).toHaveLength(1)
}

const freshButton = () => screen.queryByRole('button', { name: 'Start a new chat' })

afterEach(() => {
  cleanup()
  focus(null, 'default')
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $shellChoice.set(null)
})

describe('memory receipt follows the chat and its owner', () => {
  it('drops the receipt when the same chat id comes back under another agent', async () => {
    await openReceipt()
    await act(async () => calls[0].resolve(CHANGED))
    expect(freshButton()).toBeTruthy()

    await act(async () => focus(null, 'second'))
    await act(async () => focus('shared', 'second'))

    // The first agent's receipt is not this one's; the second agent's answer is still pending.
    expect(calls).toHaveLength(2)
    expect(freshButton()).toBeNull()
  })

  it('drops an answer that lands after the owning agent changed', async () => {
    await openReceipt()
    await act(async () => focus('shared', 'second'))
    await act(async () => calls[0].resolve(CHANGED))

    expect(freshButton()).toBeNull()
    expect(calls).toHaveLength(2)
  })

  it('refetches when the prompt is rebuilt outside a turn (compression, reclaim)', async () => {
    await openReceipt()
    await act(async () => calls[0].resolve(CHANGED))
    await act(async () => invalidateContextBreakdown('shared'))

    expect(calls).toHaveLength(2)
  })

  it('opening the popover while idle re-reads memory on disk; an answer for a chat left behind is dropped', async () => {
    calls = []
    setStatusbarItemVisible('context-usage', true)
    focus('shared', 'first')

    const view = render(
      <MemoryRouter>
        <ContextPopover open={false} />
      </MemoryRouter>
    )

    await act(async () => {})
    expect(calls).toHaveLength(1)
    // Loaded while the popover was closed: memory matched then.
    await act(async () => calls[0].resolve({ ...CHANGED, fresh_chat_recommended: false, stale: false }))

    // Memory changed on disk while the chat sat idle; opening the popover must not show the old answer.
    view.rerender(
      <MemoryRouter>
        <ContextPopover open />
      </MemoryRouter>
    )
    await act(async () => {})
    expect(calls).toHaveLength(2)
    expect(calls[1].id).toBe('shared')
    // A quick reopen shares the outstanding read instead of cancelling it and starting another.
    for (const open of [false, true]) {
      view.rerender(
        <MemoryRouter>
          <ContextPopover open={open} />
        </MemoryRouter>
      )
    }
    await act(async () => {})
    expect(calls).toHaveLength(2)
    await act(async () => calls[1].resolve(CHANGED))
    expect(freshButton()).toBeTruthy()

    // Close, reopen, then switch chats before that refresh answers: its late answer is not this chat's.
    view.rerender(
      <MemoryRouter>
        <ContextPopover open={false} />
      </MemoryRouter>
    )
    view.rerender(
      <MemoryRouter>
        <ContextPopover open />
      </MemoryRouter>
    )
    await act(async () => {})
    expect(calls).toHaveLength(3)
    await act(async () => focus('other', 'first'))
    await act(async () => calls[2].resolve(CHANGED))

    expect(freshButton()).toBeNull()
    expect(calls.at(-1)?.id).toBe('other')
  })
})

describe('start a new chat from the receipt', () => {
  it('refuses a click whose chat lost focus before the popover re-rendered', async () => {
    await openReceipt()
    await act(async () => calls[0].resolve(CHANGED))
    const before = $freshSessionRequest.get()
    const button = freshButton()!

    await act(async () => {
      focus('other', 'second')
      button.click()
    })

    expect($freshSessionRequest.get()).toBe(before)
  })

  it('opens the draft for the focused chat’s agent over an older pin, keeping typed text', async () => {
    pinNewChatRoute({ connectionId: 'local', profile: 'previous' })
    await openReceipt()
    await act(async () => calls[0].resolve(CHANGED))
    stashSessionDraft('shared', 'typed but unsent', [])
    const previousDraftKey = $freshDraftKey.get()

    fireEvent.click(freshButton()!)
    await act(async () => {})

    expect(resolveNewChatOwnerRoute()?.profile).toBe('first')
    expect($activeSessionId.get()).toBeNull()
    expect($freshDraftKey.get()).not.toBe(previousDraftKey)
    expect(takeSessionDraft($freshDraftKey.get())?.text ?? '').toBe('')
    expect(takeSessionDraft('shared')?.text).toBe('typed but unsent')
  })

  it.each([true, false])(
    'keeps the focused agent with the redesigned sidebar mounted (agent listed: %s)',
    async listed => {
      stubResizeObserver()
      $shellChoice.set(true)
      await openReceipt()
      await act(async () => calls[0].resolve(CHANGED))
      $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
      $profiles.set((listed ? ['default', 'first'] : ['default']).map(name => ({ is_default: name === 'default', name })) as never)
      render(<SimplifiedNewSession sessions={$sessions.get()} />)

      fireEvent.click(freshButton()!)
      await act(async () => {})

      expect(resolveNewChatOwnerRoute()?.profile).toBe('first')
    }
  )
})
