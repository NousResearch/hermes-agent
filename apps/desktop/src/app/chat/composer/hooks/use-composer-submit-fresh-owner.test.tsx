// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'

const wire = vi.hoisted(() => ({ caseId: 0, entries: [] as unknown[][] }))

const reply = (args: unknown[], session: string) => ({
  session_id: `${session}-runtime-${wire.caseId}`,
  stored_session_id: `${session}-stored-${wire.caseId}`,
  status: 'started',
  submission_id: (args[1] as undefined | { submission_id?: string })?.submission_id
})

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@assistant-ui/react', () => ({
  useAui: () => ({ composer: () => ({ setText: () => undefined }) }),
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) => selector({ composer: { text: '' } }),
  useComposerRuntime: () => ({ getState: () => ({ text: '' }), subscribe: () => () => undefined })
}))
vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof Hermes>()

  return {
    ...actual,
    getProfiles: vi.fn(async () => ({ profiles: [{ name: 'default' }] })),
    hermesApi: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] })),
    HermesGateway: class {
      state = 'closed'
      wsUrl = ''
      get connectionState() {
        return this.state
      }
      connect = async (url: string) => {
        this.wsUrl = url
        this.state = 'open'
      }
      close = () => {
        this.state = 'closed'
      }
      onEvent = () => () => undefined
      onState = () => () => undefined
      request = async (...args: unknown[]) => {
        wire.entries.push([this.wsUrl, ...args])

        return reply(args, 'new')
      }
    }
  }
})

import { useStore } from '@nanostores/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'

import { useComposerDraft } from '@/app/chat/composer/hooks/use-composer-draft'
import { useComposerSubmit } from '@/app/chat/composer/hooks/use-composer-submit'
import { composerPlainText } from '@/app/chat/composer/rich-editor'
import { $dismissedMainDraftKey } from '@/app/chat/sidebar/provisional-chats'
import { createSessionRpcDispatcher } from '@/app/contrib/session-rpc-dispatcher'
import { useFreshSessionRequest } from '@/app/contrib/wiring-effects'
import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { useSubmitPrompt } from '@/app/session/hooks/use-prompt-actions/submit'
import { useSessionActions } from '@/app/session/hooks/use-session-actions'
import { retireDismissedFreshDrafts } from '@/app/session/hooks/use-session-actions/fresh-draft-handoff'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $freshDraftKey, freshDraftScope, mainComposerScope, takeSessionDraft } from '@/store/composer'
import { _resetConnectionsForTests, setConnectionsRegistry } from '@/store/connections'
import { nextFreshDraftKey, resetParkedFreshDrafts } from '@/store/fresh-draft-owners'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} from '@/store/gateway'
import {
  $activeGatewayProfile,
  $newChatRoute,
  $profiles,
  $showAllProfiles,
  ensureGatewayAgent,
  newSessionInAgent,
  switchProfileToSlot,
  switchToDefaultProfile
} from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, setConnection } from '@/store/session'

const registry: DesktopConnectionsRegistry = {
  version: 2,
  primary: 'homelab',
  secureTokenStorage: true,
  connections: [{ id: 'homelab', kind: 'remote', label: 'Home', tokenSet: true, tokenPreview: null }]
}

function descriptor(connectionId: string, profile = 'default'): HermesConnection {
  return {
    connectionId,
    profile,
    registryScoped: true,
    isFullscreen: false,
    nativeOverlayWidth: 0,
    logs: [],
    windowButtonPosition: null,
    mode: 'remote',
    authMode: 'token',
    token: 'test',
    wsUrl: `ws://${connectionId}.invalid/ws`,
    baseUrl: `http://${connectionId}.invalid`
  }
}

const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) =>
  descriptor(connectionId, profile)
)

let stopRetire: () => void = () => undefined

beforeEach(async () => {
  wire.caseId += 1
  nextFreshDraftKey()
  _resetConnectionsForTests()
  getConnectionFor.mockReset()
  getConnectionFor.mockImplementation(async ({ connectionId, profile }) => descriptor(connectionId, profile))
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      getConnectionFor,
      getGatewayWsUrlFor: vi.fn(async ({ connectionId }) => ({ ok: true, wsUrl: `ws://${connectionId}.invalid/ws` })),
      api: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] }))
    }
  })
  setConnectionsRegistry(registry)

  const primaryRequest = vi.fn(async (...args: unknown[]) => {
    wire.entries.push(['primary:homelab', ...args])

    return reply(args, 'primary')
  })

  setPrimaryGateway({ connectionState: 'open', request: primaryRequest } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'homelab', mode: 'remote' })
  setConnection(descriptor('homelab'))
  configureGatewayRegistry({ onEvent: vi.fn(), onActiveRouteChanged: profile => $activeGatewayProfile.set(profile) })
  $showAllProfiles.set(false)
  newSessionInAgent({ connectionId: 'homelab', profile: 'default' })
  // Drain the real activation mutex used by the fire-and-forget agent action.
  await ensureGatewayAgent('homelab', 'default')
  resetParkedFreshDrafts()
  $dismissedMainDraftKey.set(null)
  stopRetire = retireDismissedFreshDrafts()
})

afterEach(() => {
  stopRetire()
  closeSecondaryGateways()
  $newChatRoute.set(null)
  wire.entries.length = 0
  cleanup()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  mainComposerScope.clear()
})

const ref = <T,>(current: T) => ({ current })

// The real wiring a new chat's Enter runs through: session actions (create), the submit hook,
// and the main composer's draft + submit hooks keyed by the fresh-draft key.
function mountComposer() {
  const states = new Map()
  const handles: { editor?: { current: HTMLDivElement | null }; send?: () => void } = {}

  const deps = {
    activeSessionIdRef: ref(null),
    selectedStoredSessionIdRef: ref(null),
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    requestGateway: async (...args: unknown[]) => reply(args, 'ambient'),
    getRouteToken: () => '/::',
    getRoutedStoredSessionId: () => null,
    copy: en.desktop,
    ensureSessionState: () => ({}),
    navigate: vi.fn(),
    resetViewSync: vi.fn(),
    routedSessionId: null,
    activeSessionId: null,
    selectedStoredSessionId: null,
    sessionStateByRuntimeIdRef: ref(states),
    syncSessionStateToView: vi.fn(),
    getRuntimeIdForStoredSession: () => null,
    runtimeIdByStoredSessionIdRef: ref(new Map()),
    syncAttachmentsForSubmit: async (sessionId: string, attachments: unknown[]) => ({ sessionId, attachments }),
    updateSessionState: (sid: string, update: (state: unknown) => unknown) => {
      const value = update(states.get(sid) ?? createClientSessionState())
      states.set(sid, value)

      return value
    }
  }

  function Harness() {
    const { requestGateway: ambientRequest } = useGatewayRequest()
    deps.requestGateway = createSessionRpcDispatcher({ ...deps, ambientRequest } as never) as never
    const actions = useSessionActions(deps as never)
    useFreshSessionRequest(actions.startFreshSessionDraft)

    const onSubmit = useSubmitPrompt({
      ...deps,
      createBackendSessionForSend: actions.createBackendSessionForSend
    } as never)

    const key = useStore($freshDraftKey)

    const draft = useComposerDraft({
      activeQueueSessionKey: key,
      focusKey: null,
      inputDisabled: false,
      queueEditRef: ref(null),
      sessionId: null
    } as never)

    const attachments = useStore(mainComposerScope.$attachments)
    handles.editor = draft.editorRef

    handles.send = useComposerSubmit({
      ...draft,
      onSubmit,
      attachments,
      activeQueueSessionKey: key,
      sessionId: null,
      busy: false,
      disabled: false,
      inputDisabled: false,
      queuedPrompts: [],
      queueEdit: null,
      focusInput: () => undefined
    } as never).submitDraft

    return <div contentEditable data-slot="composer-rich-input" ref={draft.editorRef} />
  }

  render(<Harness />)

  return {
    send: () => handles.send?.(),
    text: () => composerPlainText(handles.editor!.current!),
    type: (text: string) => {
      handles.editor!.current!.textContent = text
      mainComposerScope.add({ kind: 'file', label: `${text}.png`, id: `file:${text}` })
    }
  }
}

const settle = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

// A new chat's Enter is still creating its session when the user switches profile to a chat whose
// fresh draft was preserved; the create is then refused. The words go back to the chat they left,
// never into the one now shown, and Enter there sends only that chat's own draft.
it.each([false, true])('a refused send restores only its own draft (returned before refusal: %s)', async returned => {
  const ui = mountComposer()
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'research', is_default: false }
  ] as never)

  await act(async () => switchProfileToSlot(1))
  await waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))
  const research = freshDraftScope()
  act(() => ui.type('B draft'))

  await act(async () => switchToDefaultProfile())
  await waitFor(() => expect($activeGatewayProfile.get()).toBe('default'))
  const defaultDraft = freshDraftScope()
  expect(ui.text()).toBe('')
  act(() => ui.type('A private'))

  let release = () => undefined as void
  const gate = new Promise<void>(resolve => (release = resolve))
  let started = false

  getConnectionFor.mockImplementationOnce(async ({ connectionId, profile }) => {
    started = true
    await gate

    return descriptor(connectionId, profile)
  })

  act(() => void ui.send())
  await waitFor(() => expect(started).toBe(true))
  await act(async () => switchProfileToSlot(1))
  expect(freshDraftScope()).toBe(research)
  expect(ui.text()).toBe('B draft')
  if (returned) {
    await act(async () => switchToDefaultProfile())
    expect(freshDraftScope()).toBe(defaultDraft)
  }

  await act(async () => {
    release()
    await settle(50)
  })
  if (returned) {
    await waitFor(() => expect(ui.text()).toBe('A private'))
    await act(async () => switchProfileToSlot(1))
  }
  await waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))

  // Nothing of Default's reached the wire; Research's composer and saved draft are untouched.
  expect(JSON.stringify(wire.entries)).not.toContain('A private')
  expect(ui.text()).toBe('B draft')
  expect(takeSessionDraft(research).text).toBe('B draft')
  expect(takeSessionDraft(defaultDraft).text).toBe('A private')
  expect(takeSessionDraft(defaultDraft).attachments.map(attachment => attachment.label)).toEqual(['A private.png'])

  // The second Enter sends Research's own draft only.
  act(() => void ui.send())
  await act(async () => settle(100))
  const submits = wire.entries.filter(entry => entry.includes('prompt.submit'))
  expect(submits).toHaveLength(1)
  expect(JSON.stringify(submits[0])).toContain('B draft')
  expect(JSON.stringify(wire.entries)).not.toContain('A private')

  // Back on Default its original words and file are still there.
  await act(async () => switchToDefaultProfile())
  await waitFor(() => expect($activeGatewayProfile.get()).toBe('default'))
  expect(freshDraftScope()).toBe(defaultDraft)
  await waitFor(() => expect(ui.text()).toBe('A private'))
  expect(mainComposerScope.$attachments.get().map(attachment => attachment.label)).toEqual(['A private.png'])
})
