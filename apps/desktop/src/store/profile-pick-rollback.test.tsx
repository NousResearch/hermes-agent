// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'

// Holds a gateway dial open, so a pick stays in flight while the user types and presses again.
const dialGate = vi.hoisted(() => ({
  hold: null as null | ((url: string) => Promise<void> | undefined),
  wire: [] as unknown[][]
}))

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
        await dialGate.hold?.(url)
        this.state = 'open'
      }
      close = () => {
        this.state = 'closed'
      }
      onEvent = () => () => undefined
      onState = () => () => undefined
      request = async (method: string, params?: { submission_id?: string }) => {
        dialGate.wire.push([this.wsUrl, method, params])

        return { session_id: 'rt-new', status: 'started', stored_session_id: 'stored-new', submission_id: params?.submission_id }
      }
    }
  }
})

import { useStore } from '@nanostores/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { type MutableRefObject, useRef } from 'react'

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

import { $freshDraftKey, mainComposerScope } from './composer'
import { _resetConnectionsForTests, setConnectionsRegistry } from './connections'
import { resetParkedFreshDrafts } from './fresh-draft-owners'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} from './gateway'
import {
  $activeGatewayProfile,
  $newChatRoute,
  $profiles,
  $showAllProfiles,
  ensureGatewayAgent,
  newChatOwnerKey,
  newSessionInAgent,
  switchProfileToSlot
} from './profile'
import { $activeSessionId, $selectedStoredSessionId, setConnection } from './session'

const registry: DesktopConnectionsRegistry = {
  version: 2,
  primary: 'homelab',
  secureTokenStorage: true,
  connections: [
    { id: 'homelab', kind: 'remote', label: 'Home', tokenSet: true, tokenPreview: null },
    { id: 'work', kind: 'remote', label: 'Work', tokenSet: true, tokenPreview: null }
  ]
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

// The Webapp host marker browserDraftOwnerFromHash reads.
const root = window.document.documentElement
let stopRetire: () => void = () => undefined

beforeEach(async () => {
  _resetConnectionsForTests()
  resetParkedFreshDrafts()
  $dismissedMainDraftKey.set(null)
  stopRetire = retireDismissedFreshDrafts()
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      api: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] })),
      getConnectionFor: vi.fn(async ({ connectionId, profile }) => descriptor(connectionId, profile)),
      getGatewayWsUrlFor: vi.fn(async ({ connectionId }) => ({ ok: true, wsUrl: `ws://${connectionId}.invalid/ws` }))
    }
  })
  setConnectionsRegistry(registry)
  setPrimaryGateway(
    {
      connectionState: 'open',
      request: vi.fn(async (method: string, params?: { submission_id?: string }) => {
        dialGate.wire.push(['primary:homelab', method, params])

        return { session_id: 'rt-home', status: 'started', stored_session_id: 'stored-home', submission_id: params?.submission_id }
      })
    } as never,
    'default'
  )
  setPrimaryGatewayConnection({ connectionId: 'homelab', mode: 'remote' })
  setConnection(descriptor('homelab'))
  configureGatewayRegistry({ onEvent: vi.fn(), onActiveRouteChanged: profile => $activeGatewayProfile.set(profile) })
  $showAllProfiles.set(false)
  newSessionInAgent({ connectionId: 'homelab', profile: 'default' })
  await ensureGatewayAgent('homelab', 'default')
})

afterEach(() => {
  cleanup()
  dialGate.hold = null
  dialGate.wire.length = 0
  stopRetire()
  closeSecondaryGateways()
  $newChatRoute.set(null)
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  mainComposerScope.clear()
  delete root.dataset.hermesDesktopHost
  window.location.hash = ''
})

// The real chat controller, fresh-draft wiring, composer draft and Enter path on one new chat.
function mountChat() {
  const ref = <T,>(current: T): MutableRefObject<T> => ({ current })
  const states = new Map()
  const handle: { editor?: MutableRefObject<HTMLDivElement | null>; send?: () => unknown } = {}

  const deps: Record<string, unknown> = {
    activeSessionId: null,
    activeSessionIdRef: ref(null),
    busyRef: ref(false),
    copy: en.desktop,
    creatingSessionRef: ref(false),
    ensureSessionState: () => ({}),
    getRouteToken: () => '/::',
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => null,
    navigate: vi.fn(),
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map()),
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef: ref(null),
    sessionStateByRuntimeIdRef: ref(states),
    syncAttachmentsForSubmit: async (sessionId: string, attachments: unknown) => ({ attachments, sessionId }),
    syncSessionStateToView: vi.fn(),
    updateSessionState: (sid: string, fn: (state: unknown) => unknown) => {
      const next = fn(states.get(sid) ?? createClientSessionState())
      states.set(sid, next)

      return next
    }
  }

  function Chat() {
    const { requestGateway: ambientRequest } = useGatewayRequest()
    deps.requestGateway = createSessionRpcDispatcher({ ...deps, ambientRequest } as never)
    const actions = useSessionActions(deps as never)
    useFreshSessionRequest(actions.startFreshSessionDraft)
    const onSubmit = useSubmitPrompt({ ...deps, createBackendSessionForSend: actions.createBackendSessionForSend } as never)
    const key = useStore($freshDraftKey)
    const queueEditRef = useRef(null)

    const draft = useComposerDraft({
      activeQueueSessionKey: key,
      focusKey: null,
      inputDisabled: false,
      queueEditRef,
      sessionId: null
    } as never)

    handle.editor = draft.editorRef as MutableRefObject<HTMLDivElement | null>
    const attachments = useStore(mainComposerScope.$attachments)

    handle.send = useComposerSubmit({
      ...draft,
      activeQueueSessionKey: key,
      attachments,
      busy: false,
      disabled: false,
      focusInput: () => undefined,
      inputDisabled: false,
      onSubmit,
      queueEdit: null,
      queuedPrompts: [],
      sessionId: null
    } as never).submitDraft

    return <div contentEditable data-slot="composer-rich-input" ref={handle.editor} />
  }

  render(<Chat />)

  return {
    send: () => handle.send?.(),
    text: () => composerPlainText(handle.editor!.current!),
    type: (text: string) => {
      handle.editor!.current!.textContent = text
      mainComposerScope.add({ id: `file:${text}`, kind: 'file', label: `${text}.png` })
    }
  }
}

const sentTexts = () =>
  dialGate.wire
    .filter(([, method]) => method === 'prompt.submit')
    .map(([target, , params]) => [target, (params as { text: string }).text])

it('a repeated profile hotkey while its pick dials keeps the draft typed for it', async () => {
  const chat = mountChat()
  $profiles.set([
    { is_default: true, name: 'default' },
    { is_default: false, name: 'research' }
  ] as never)
  let release: () => void = () => undefined
  const gate = new Promise<void>(resolve => (release = resolve))
  dialGate.hold = () => gate

  await act(async () => switchProfileToSlot(1))
  expect(newChatOwnerKey()).toBe('homelab::research')
  act(() => chat.type('Research notes'))

  await act(async () => switchProfileToSlot(1))
  release()
  await waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))

  expect(newChatOwnerKey()).toBe('homelab::research')
  expect(chat.text()).toBe('Research notes')
})

it('a failed Webapp agent pick hands Home back its own draft, never the words typed for Work', async () => {
  root.dataset.hermesDesktopHost = 'browser'
  window.location.hash = '#/?connection=homelab&profile=default'
  const chat = mountChat()
  act(() => chat.type('Home notes'))
  let fail: (error: Error) => void = () => undefined
  const gate = new Promise<void>((_resolve, reject) => (fail = reject))
  dialGate.hold = url => (url.includes('work') ? gate : undefined)

  await act(async () => newSessionInAgent({ connectionId: 'work', profile: 'default' }))
  expect(newChatOwnerKey()).toBe('work::default')
  act(() => chat.type('For Work only'))

  await act(async () => {
    fail(new Error('offline'))
    await new Promise(resolve => setTimeout(resolve, 30))
  })

  expect(newChatOwnerKey()).toBe('homelab::default')
  expect(chat.text()).toBe('Home notes')

  act(() => void chat.send())
  await waitFor(() => expect(sentTexts()).toEqual([['primary:homelab', 'Home notes']]))
})
