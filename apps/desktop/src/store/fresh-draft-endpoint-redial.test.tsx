// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'

// Lets a test hold a gateway dial open, so a pick stays in flight after its draft rendered.
const rpcGate = vi.hoisted(() => ({ create: null as null | ((url: string) => Promise<void> | undefined) }))
const dialGate = vi.hoisted(() => ({
  dropped: null as null | ((url: string) => boolean),
  hold: null as null | ((url: string) => Promise<void> | undefined)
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
        return dialGate.dropped?.(this.wsUrl) ? 'closed' : this.state
      }
      connect = async (url: string) => {
        this.wsUrl = url
        await dialGate.hold?.(url)
        this.wsUrl = url
        this.state = 'open'
      }
      close = () => {
        this.state = 'closed'
      }
      onEvent = () => () => undefined
      onState = () => () => undefined
      request = async (...args: any[]) => {wire.push([this.wsUrl,...args]);if(args[0]==='session.create'){await rpcGate.create?.(this.wsUrl);}return {session_id:"new-runtime-"+caseId,stored_session_id:"new-stored-"+caseId,status:"started",submission_id:args[1]?.submission_id}}
    }
  }
})

import { useStore } from '@nanostores/react'
import { act, cleanup, render } from '@testing-library/react'

import { useComposerDraft } from '@/app/chat/composer/hooks/use-composer-draft'
import { composerPlainText } from '@/app/chat/composer/rich-editor'
import { $dismissedMainDraftKey } from '@/app/chat/sidebar/provisional-chats'
import {
  retireDismissedFreshDrafts
} from '@/app/session/hooks/use-session-actions/fresh-draft-handoff'

import {
  $freshDraftKey,
  type ComposerAttachment,
  mainComposerScope,
  stashSessionDraft,
  takeSessionDraft
} from './composer'
import { _resetConnectionsForTests, selectConnection, setConnectionsRegistry } from './connections'
import { nextFreshDraftKey, resetParkedFreshDrafts } from './fresh-draft-owners'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} from './gateway'
import {
  $activeGatewayProfile,
  $newChatRoute,
  $showAllProfiles,
  ensureGatewayAgent,
  newSessionInAgent,
  selectProfile
} from './profile'
import { refreshProfileRemoteOverrides } from './profile-remote-override'
import { $activeSessionId,$selectedStoredSessionId,setConnection } from './session'

const registry: DesktopConnectionsRegistry = {
  version: 2,
  primary: 'homelab',
  secureTokenStorage: true,
  connections: [
    { id: 'homelab', kind: 'remote', label: 'Home', tokenSet: true, tokenPreview: null },
    { id: 'local', kind: 'local', label: 'This device', tokenSet: false, tokenPreview: null },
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
    mode: connectionId === 'local' ? 'local' : 'remote',
    authMode: 'token',
    token: 'test',
    wsUrl: `ws://${connectionId}.invalid/ws`,
    baseUrl: `http://${connectionId}.invalid`
  }
}

const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) =>
  descriptor(connectionId, profile)
)

beforeEach(async () => {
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
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async (...args) => {wire.push(['primary:homelab',...args]);return {session_id:'rt-primary-'+caseId,stored_session_id:'stored-primary-'+caseId,status:'started',submission_id:args[1]?.submission_id}}) } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'homelab', mode: 'remote' })
  setConnection(descriptor('homelab'))
  configureGatewayRegistry({ onEvent: vi.fn(), onActiveRouteChanged: profile => $activeGatewayProfile.set(profile) })
  $showAllProfiles.set(false)
  newSessionInAgent({ connectionId: 'homelab', profile: 'default' })
  // Drain the real activation mutex used by the fire-and-forget agent action.
  await ensureGatewayAgent('homelab', 'default')
})

// The chat controller's key step for a fresh-session request (startFreshSessionDraft), and its
// dismissed-draft watcher: the same production functions useSessionActions runs.
let stopFresh: () => void = () => undefined
let stopRetire: () => void = () => undefined

beforeEach(() => {
  resetParkedFreshDrafts()
  $dismissedMainDraftKey.set(null)
  stopRetire = retireDismissedFreshDrafts()
  stopFresh = ()=>{}
})

afterEach(() => {
  dialGate.hold = null
  dialGate.dropped = null
  rpcGate.create = null
  stopFresh()
  stopRetire()
  closeSecondaryGateways()
  $newChatRoute.set(null)
})

const file = (label: string): ComposerAttachment => ({ id: `file:${label}`, kind: 'file', label })
const typeDraft = (text: string, attachments: ComposerAttachment[] = []) => stashSessionDraft(null, text, attachments)
const shownDraft = () => takeSessionDraft(null).text
const shownFiles = () => takeSessionDraft(null).attachments.map(attachment => attachment.label)
const wire: unknown[][] = [];let caseId=0;beforeEach(()=>{caseId+=1;nextFreshDraftKey()});
import {waitFor} from '@testing-library/react'

import {useComposerSubmit} from '@/app/chat/composer/hooks/use-composer-submit'
import {useFreshSessionRequest} from '@/app/contrib/wiring-effects'
import {useSubmitPrompt} from '@/app/session/hooks/use-prompt-actions/submit'
import {useSessionActions} from '@/app/session/hooks/use-session-actions'
import {en} from '@/i18n/en'
import {createClientSessionState} from '@/lib/chat-runtime'
import {} from '@/store/fresh-draft-owners'

import { } from './profile'
async function setup() {
  const ref = <T,>(current: T) => ({ current })
  const states = new Map<string, ReturnType<typeof createClientSessionState>>()
  let send: () => unknown = () => undefined
  let editor: { current: HTMLElement | null } = { current: null }
  const deps = {
    activeSessionIdRef: ref(null), selectedStoredSessionIdRef: ref(null), busyRef: ref(false), creatingSessionRef: ref(false),
    requestGateway: (async () => ({})) as unknown, getRouteToken: () => '/::', getRoutedStoredSessionId: () => null, copy: en.desktop,
    ensureSessionState: () => ({}), navigate: vi.fn(), resetViewSync: vi.fn(), routedSessionId: null, activeSessionId: null,
    selectedStoredSessionId: null, sessionStateByRuntimeIdRef: ref(states), syncSessionStateToView: vi.fn(),
    getRuntimeIdForStoredSession: () => null, runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    syncAttachmentsForSubmit: async (sessionId: string, attachments: unknown[]) => ({ sessionId, attachments }),
    updateSessionState: (sid: string, fn: (state: ReturnType<typeof createClientSessionState>) => ReturnType<typeof createClientSessionState>) => {
      const val = fn(states.get(sid) ?? createClientSessionState())
      states.set(sid, val)
      return val
    }
  }
  function Harness() {
    const { requestGateway: ambientRequest } = useGatewayRequest()
    deps.requestGateway = createSessionRpcDispatcher({ ...deps, ambientRequest } as never)
    const actions = useSessionActions(deps as never)
    useFreshSessionRequest(actions.startFreshSessionDraft)
    const onSubmit = useSubmitPrompt({ ...deps, createBackendSessionForSend: actions.createBackendSessionForSend } as never)
    const key = useStore($freshDraftKey)
    const draft = useComposerDraft({ activeQueueSessionKey: key, focusKey: null, inputDisabled: false, queueEditRef: ref(null), sessionId: null } as never)
    editor = draft.editorRef as never
    const attachments = useStore(mainComposerScope.$attachments)
    send = useComposerSubmit({ ...draft, onSubmit, attachments, activeQueueSessionKey: key, sessionId: null, busy: false, disabled: false, inputDisabled: false, queuedPrompts: [], queueEdit: null, focusInput: () => {} } as never).submitDraft
    return <div contentEditable data-slot='composer-rich-input' ref={editor as never} />
  }
  render(<Harness />)
  return {
    send: () => send(),
    text: () => composerPlainText(editor.current as never),
    type: (t: string) => {
      editor.current!.textContent = t
      mainComposerScope.add({ kind: 'file', label: t + '.png', id: 'file:' + t })
    }
  }
}

import {createSessionRpcDispatcher} from '@/app/contrib/session-rpc-dispatcher'
import {redialMovedProfile} from '@/app/gateway/hooks/redial-moved-profile'
import {useGatewayRequest} from '@/app/gateway/hooks/use-gateway-request'

import {activeGateway} from './gateway'

function stubProfileDoor(overrides: Record<string, string>): string[] {
  const dialed: string[] = []
  // A This-device desktop: the window primary is this computer, so the door's fallback is local.
  setPrimaryGatewayConnection({ connectionId: 'local', mode: 'local' })
  setConnection(descriptor('local'))
  const doorBase = (profile: string) => overrides[profile] ?? `http://this-device.invalid/${profile}`
  Object.assign(window.hermesDesktop, {
    getConnectionConfig: vi.fn(async (profile: string) =>
      overrides[profile] ? { mode: 'remote', remoteUrl: overrides[profile] } : { mode: 'local' }
    ),
    getConnection: vi.fn(async (profile: string) => {
      dialed.push(doorBase(profile))

      return {
        ...descriptor('', profile),
        connectionId: undefined,
        registryScoped: false,
        baseUrl: doorBase(profile),
        wsUrl: `${doorBase(profile).replace('http', 'ws')}/ws`
      }
    }),
    getGatewayWsUrl: vi.fn(async (profile: string) => `${doorBase(profile).replace('http', 'ws')}/ws`)
  })

  return dialed
}
afterEach(()=>{wire.length=0;cleanup();$activeSessionId.set(null);$selectedStoredSessionId.set(null);mainComposerScope.clear();window.location.hash=''})

// A profile door re-pointed A→B (a plugin moved its backend) redials before the badge/config read
// catches up. The words typed for A must reach no RPC on B: not on Enter, not on a second Enter, not
// when the move lands while the Enter is mid-create. A redial to the same endpoint keeps the draft.
async function doorOnA() {
  const overrides: Record<string, string> = { research: 'http://a.invalid:9119' }
  stubProfileDoor(overrides)
  const refresh = () => refreshProfileRemoteOverrides(['default', 'research'])
  await refresh()
  await selectConnection('local')
  const ui = await setup()
  await act(async () => selectProfile('research'))
  await waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))
  expect((activeGateway() as unknown as { wsUrl: string }).wsUrl).toContain('a.invalid')
  act(() => ui.type('For A only'))
  // The badge/config read stays held: only the dial knows the route moved.
  let release = () => {}
  const gate = new Promise<void>(resolve => (release = resolve))
  const read = window.hermesDesktop.getConnectionConfig!
  window.hermesDesktop.getConnectionConfig = (async (key: string) => {
    await gate
    return read(key)
  }) as never
  const reading = refresh()
  const redial = (url: string) => {
    overrides.research = url
    return act(async () => {
      await redialMovedProfile('research', async () => false, false, () => false)
    })
  }
  return { reading, redial, release, ui }
}

const carriesA = (entry: unknown[]) => JSON.stringify(entry).includes('For A only')
const onB = () => wire.filter(entry => String(entry[0]).includes('b.invalid'))
const settle = () => act(async () => { await new Promise(resolve => setTimeout(resolve, 100)) })

it('a door redial to another endpoint drops the draft before Enter, and a second Enter sends nothing to B', async () => {
  const door = await doorOnA()
  await door.redial('http://b.invalid:9119')
  expect((activeGateway() as unknown as { wsUrl: string }).wsUrl).toContain('b.invalid')
  void act(() => door.ui.send())
  await settle()
  void act(() => door.ui.send())
  await settle()
  door.release()
  await act(async () => door.reading)
  void act(() => door.ui.send())
  await settle()
  expect(wire.filter(carriesA)).toEqual([])
  expect(onB().filter(entry => entry[1] === 'session.create' || entry[1] === 'prompt.submit')).toEqual([])
})

it('a door redial landing while Enter is mid-create stops the send before prompt.submit', async () => {
  const door = await doorOnA()
  let releaseCreate = () => {}
  const held = new Promise<void>(resolve => (releaseCreate = resolve))
  let creating = false
  rpcGate.create = url => {
    if (!url.includes('a.invalid')) {return undefined}
    creating = true
    return held
  }
  void act(() => door.ui.send())
  await waitFor(() => expect(creating).toBe(true))
  await door.redial('http://b.invalid:9119')
  await act(async () => { releaseCreate(); await new Promise(resolve => setTimeout(resolve, 100)) })
  void act(() => door.ui.send())
  await settle()
  door.release()
  await act(async () => door.reading)
  expect(wire.filter(entry => entry[1] === 'prompt.submit')).toEqual([])
  expect(onB().filter(carriesA)).toEqual([])
  // The orphan lives on A, whose socket the redial dropped: no close lands on B.
  expect(onB().filter(entry => entry[1] === 'session.close')).toEqual([])
})

it('a badge read that lands after the A→B dial keeps the draft typed for B and sends it there', async () => {
  const door = await doorOnA()
  await door.redial('http://b.invalid:9119')
  expect(door.ui.text()).toBe('')
  act(() => door.ui.type('For B now'))
  door.release()
  await act(async () => door.reading)
  expect(door.ui.text()).toBe('For B now')
  void act(() => door.ui.send())
  await settle()
  const submits = wire.filter(entry => entry[1] === 'prompt.submit')
  expect(submits).toHaveLength(1)
  expect(String(submits[0][0])).toContain('b.invalid')
  expect(JSON.stringify(submits[0])).toContain('For B now')
})

it('a redial to the same endpoint keeps the draft and sends it there', async () => {
  const door = await doorOnA()
  await door.redial('http://a.invalid:9119')
  expect(door.ui.text()).toBe('For A only')
  void act(() => door.ui.send())
  await settle()
  door.release()
  await act(async () => door.reading)
  const submits = wire.filter(entry => entry[1] === 'prompt.submit')
  expect(submits).toHaveLength(1)
  expect(String(submits[0][0])).toContain('a.invalid')
  expect(carriesA(submits[0])).toBe(true)
})

it('drops remote words and files when a named profile starts riding the shared primary', async () => {
  const door = await doorOnA()
  const get = window.hermesDesktop.getConnection
  window.hermesDesktop.getConnection = async profile => ({
    ...(await get(profile)),
    sharedPrimary: true,
    mode: 'local',
    baseUrl: 'http://local.invalid'
  })
  await door.redial('http://local.invalid')
  expect(door.ui.text()).toBe('')
  expect(mainComposerScope.$attachments.get()).toEqual([])
  void act(() => door.ui.send())
  await settle()
  door.release()
  await act(async () => door.reading)
  expect(wire.filter(carriesA)).toEqual([])
})

it('a primary socket redialed in place for a named door moves that door like a secondary dial', async () => {
  const { freshDraftEndpointGeneration } = await import('./fresh-draft-owners')
  const door = '@profile-door::research'
  const primary = (baseUrl: string) => ({ mode: 'remote' as const, profile: 'research', baseUrl })
  setPrimaryGatewayConnection(primary('http://a.invalid:9119'), 'research')
  setPrimaryGatewayConnection(primary('http://a.invalid:9119'), 'research')
  expect(freshDraftEndpointGeneration(door)).toBe(0)
  // The redial (redialPrimaryInPlace → recordPrimaryConnection) lands the primary on B.
  setPrimaryGatewayConnection(primary('http://b.invalid:9119'))
  expect(freshDraftEndpointGeneration(door)).toBe(1)
})
