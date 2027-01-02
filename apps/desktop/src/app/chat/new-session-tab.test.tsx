import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { paneMirror } from '@/app/chat/pane-mirror'
import { useCwdActions } from '@/app/session/hooks/use-cwd-actions'
import { useSessionActions } from '@/app/session/hooks/use-session-actions'
import type { ClientSessionState } from '@/app/types'
import * as model from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import type { DesktopProfileRoute } from '@/global'
import { createClientSessionState } from '@/lib/chat-runtime'
import { clearSessionDraft, freshDraftScope } from '@/store/composer'
import { $defaultProfileRoute, setDefaultProfile } from '@/store/default-profile'
import { requestGatewayForAgent } from '@/store/gateway'
import { $pendingPortalProjectForNewChat, armPortalProjectNewChat } from '@/store/portal-projects'
import { $activeGatewayProfile, $newChatConnectionId, $newChatProfile, $newChatRoute } from '@/store/profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import * as session from '@/store/session'
import * as states from '@/store/session-states'

import { $workspaceIsPage } from '../routes'

import { $pendingNewSessionTabs, newSessionTabKey, openNewSessionTab, openNewSessionTabFor } from './new-session-tab'

vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined)
}))
vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  activeGatewayConnectionId: vi.fn(() => 'old-host'),
  requestGatewayForAgent: vi.fn(),
  retainGatewayForAgent: vi.fn(async () => () => undefined)
}))

beforeAll(() => {
  const disposeWorkspace = registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'Chat'
  })

  tree.watchContributedPanes()
  paneMirror({
    source: states.$sessionTiles,
    key: tile => tile.storedSessionId,
    prefix: 'session-tile',
    dir: () => 'center',
    minWidth: '20rem',
    title: id => id,
    render: () => null,
    close: states.closeSessionTile
  })()

  return disposeWorkspace
})

const OLD = { connectionId: 'old-host', profile: 'old-profile' }
const NEW = { connectionId: 'new-host', profile: 'new-profile' }

/** The tab-strip "+" (`openNewSessionTab`) over the real hook. */
function mountPlus() {
  const openNewSessionTile = mountPlusActions()

  return () => openNewSessionTab(openNewSessionTile)
}

/** An agent card's "+" while main holds a chat (`onNewSessionSplit('center', target)`). */
function mountAgentPlus(target: { cwd?: string; profile: string; route: typeof OLD; title?: string }) {
  const openNewSessionTile = mountPlusActions()

  return () => openNewSessionTabFor(openNewSessionTile, target)
}

/** The real hook, with the window's runtime cache backed by the real store. */
function mountPlusActions() {
  const ref = <T,>(current: T) => ({ current })

  const { result } = renderHook(() =>
    useSessionActions({
      activeSessionId: 'existing-runtime',
      activeSessionIdRef: ref<string | null>('existing-runtime'),
      busyRef: ref(false),
      creatingSessionRef: ref(false),
      ensureSessionState: () => createClientSessionState(),
      getRouteToken: () => 'route',
      getRoutedStoredSessionId: () => null,
      navigate: vi.fn(),
      requestGateway: vi.fn(async () => ({}) as never),
      resetViewSync: vi.fn(),
      routedSessionId: null,
      runtimeIdByStoredSessionIdRef: ref(new Map()),
      selectedStoredSessionId: null,
      selectedStoredSessionIdRef: ref<string | null>(null),
      sessionStateByRuntimeIdRef: ref(new Map()),
      syncSessionStateToView: vi.fn(),
      updateSessionState: (id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
        const next = updater(states.$sessionStates.get()[id] ?? createClientSessionState())
        states.$sessionStates.set({ ...states.$sessionStates.get(), [id]: next })

        return next
      }
    })
  )

  return result.current.openNewSessionTile
}

/** Each session.create answers only when the test releases it. */
function holdCreates() {
  const releases: (() => void)[] = []
  let n = 0

  vi.mocked(requestGatewayForAgent).mockImplementation(() => {
    const id = ++n

    return new Promise(resolve => {
      releases.push(() => resolve({ session_id: `rt-${id}`, stored_session_id: `draft-${id}`, info: {} }))
    })
  })

  return releases
}

const creates = () => vi.mocked(requestGatewayForAgent).mock.calls.filter(call => call[2] === 'session.create')
const flush = () => act(async () => new Promise(resolve => setTimeout(resolve, 0)))

function reset() {
  states.$sessionTiles.get().forEach(tile => states.discardSessionTile(tile.storedSessionId))
  states.$sessionStates.set({})
  tree.$layoutTree.set(null)
  tree.$activeTreeGroup.set(null)
  session._resetSessionOwnerHintsForTests()
  session.$selectedStoredSessionId.set(null)
  session.setActiveSessionId(null)
  session.setMessages([])
  session.setSessions([])
  session.setConnection(null)
  clearSessionDraft(freshDraftScope())
  $workspaceIsPage.set(false)
  $defaultProfileRoute.set(null)
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)
  window.localStorage.clear()
}

beforeEach(async () => {
  reset()
  tree.declareDefaultTree(model.group(['workspace'], { active: 'workspace', id: 'main' }))
  $activeGatewayProfile.set('old-profile')
  $projectScope.set(ALL_PROJECTS)
  window.hermesDesktop = { profile: { setDefault: async (route: DesktopProfileRoute) => route } } as never
  vi.mocked(requestGatewayForAgent).mockReset()
  await setDefaultProfile(OLD)
  // Main shows a loaded conversation, so the "+" has no blank main to front.
  session.$selectedStoredSessionId.set('loaded-chat')
  session.setActiveSessionId('existing-runtime')
})

afterEach(() => {
  cleanup()
  reset()
  vi.clearAllMocks()
})

describe('the registered New session "+" action (#145594)', () => {
  it('fronts a blank main instead of creating a session', async () => {
    session.$selectedStoredSessionId.set(null)
    session.setActiveSessionId(null)
    const plus = mountPlus()

    plus()
    plus()
    plus()
    await flush()

    expect(creates()).toHaveLength(0)
  })

  it('keeps a still-pending create single-flight: repeated clicks land on that one draft', async () => {
    const releases = holdCreates()
    const plus = mountPlus()

    plus()
    await flush()
    plus()
    plus()
    await flush()
    await act(async () => releases.forEach(release => release()))
    await flush()

    expect(creates()).toHaveLength(1)
    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['draft-1'])

    // Settled: the draft is now a real blank tab, and "+" keeps fronting it.
    plus()
    await flush()
    expect(creates()).toHaveLength(1)
  })

  it('a failed create does not latch the "+" shut', async () => {
    vi.mocked(requestGatewayForAgent).mockRejectedValueOnce(new Error('gateway down'))
    const plus = mountPlus()

    plus()
    await flush()
    vi.mocked(requestGatewayForAgent).mockResolvedValue({ session_id: 'rt', stored_session_id: 'draft', info: {} })
    plus()
    await flush()

    expect(creates()).toHaveLength(2)
    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['draft'])
  })

  it('opens under a newly selected default instead of reusing a blank draft of the old owner', async () => {
    vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({
      session_id: 'rt-old',
      stored_session_id: 'old-draft',
      info: {}
    })
    const plus = mountPlus()

    plus()
    await flush()
    expect(creates()[0].slice(0, 2)).toEqual([OLD.connectionId, OLD.profile])

    await act(() => setDefaultProfile(NEW))
    vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({
      session_id: 'rt-new',
      stored_session_id: 'new-draft',
      info: {}
    })
    plus()
    await flush()

    expect(creates()).toHaveLength(2)
    expect(creates()[1].slice(0, 2)).toEqual([NEW.connectionId, NEW.profile])
    // The old owner's draft is left intact, not re-homed.
    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['old-draft', 'new-draft'])

    // Same owner as the default again: the blank draft is fronted, not duplicated.
    plus()
    await flush()
    expect(creates()).toHaveLength(2)
  })
})

describe('the tab-strip "+" after the window moved on from a picked agent (#170832)', () => {
  it('opens on the agent of the chat in main, not the one picked earlier', async () => {
    // No saved default: only the earlier pick could name another agent.
    $defaultProfileRoute.set(null)
    session.$selectedStoredSessionId.set('chat-on-old-host')
    $newChatProfile.set(NEW.profile)
    $newChatConnectionId.set(NEW.connectionId)
    vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({ session_id: 'rt', stored_session_id: 'draft', info: {} })

    mountPlus()()
    await flush()

    expect(creates()[0].slice(0, 2)).toEqual([OLD.connectionId, OLD.profile])
  })
})

describe('an agent card "+" that stacks a tab', () => {
  it('opens one tab for clicks made while session.create is pending, and shows it working', async () => {
    const releases = holdCreates()
    const target = { profile: NEW.profile, route: NEW }
    const plus = mountAgentPlus(target)

    plus()
    await flush()
    plus()
    await flush()

    expect(creates()).toHaveLength(1)
    expect($pendingNewSessionTabs.get().has(newSessionTabKey(target))).toBe(true)

    await act(async () => releases.forEach(release => release()))
    await flush()

    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['draft-1'])
    expect($pendingNewSessionTabs.get().size).toBe(0)
  })

  it('does not hold back a different agent, and a failed create does not latch the "+" shut', async () => {
    vi.mocked(requestGatewayForAgent).mockRejectedValueOnce(new Error('gateway down'))
    const plus = mountAgentPlus({ profile: NEW.profile, route: NEW })

    plus()
    await flush()
    vi.mocked(requestGatewayForAgent).mockImplementation(async (_c, profile) => ({
      session_id: `rt-${profile}`,
      stored_session_id: `draft-${profile}`,
      info: {}
    }))
    plus()
    mountAgentPlus({ profile: OLD.profile, route: OLD })()
    await flush()

    expect(creates().map(call => call[1])).toEqual([NEW.profile, NEW.profile, OLD.profile])
  })

  it('never latches a project "+" that has no armed claim to hand on', async () => {
    holdCreates()
    const openNewSessionTile = mountPlusActions()
    const project = { claimPendingProject: true, profile: NEW.profile, route: NEW }

    openNewSessionTabFor(openNewSessionTile, project)
    await flush()
    openNewSessionTabFor(openNewSessionTile, project)
    await flush()

    expect(creates()).toHaveLength(2)
    expect($pendingNewSessionTabs.get().size).toBe(0)
  })

  it('fronts the blank draft once the create settles instead of stacking a twin (#173782)', async () => {
    vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({
      session_id: 'rt-1',
      stored_session_id: 'draft-1',
      info: {}
    })
    const plus = mountAgentPlus({ profile: NEW.profile, route: NEW })

    plus()
    await flush()
    plus()
    await flush()
    plus()
    await flush()

    expect(creates()).toHaveLength(1)
    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['draft-1'])
  })

  it('a named chat (`/new <name>`) never lands in a blank tab', async () => {
    let n = 0
    vi.mocked(requestGatewayForAgent).mockImplementation(async () => {
      n += 1

      return { session_id: `rt-${n}`, stored_session_id: `draft-${n}`, info: {} }
    })
    const plus = mountAgentPlus({ profile: NEW.profile, route: NEW })
    const named = mountAgentPlus({ profile: NEW.profile, route: NEW, title: 'Quarterly planning' })

    plus()
    await flush()
    named()
    await flush()

    expect(creates()).toHaveLength(2)
  })

  it('a named chat with no message yet is not a blank tab for the next "+"', async () => {
    let n = 0
    vi.mocked(requestGatewayForAgent).mockImplementation(async (_connectionId, _profile, method) => {
      if (method === 'session.title') {
        return { title: 'Quarterly planning' }
      }

      n += 1

      return { session_id: `rt-${n}`, stored_session_id: `draft-${n}`, info: {} }
    })
    const named = mountAgentPlus({ profile: NEW.profile, route: NEW, title: 'Quarterly planning' })
    const plus = mountAgentPlus({ profile: NEW.profile, route: NEW })

    named()
    await flush()
    plus()
    await flush()
    plus()
    await flush()

    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId).sort()).toEqual(['draft-1', 'draft-2'])
  })

  it('goes back only to the blank tab of the same agent and the same folder', async () => {
    let n = 0
    vi.mocked(requestGatewayForAgent).mockImplementation(async () => {
      n += 1

      return { session_id: `rt-${n}`, stored_session_id: `draft-${n}`, info: {} }
    })

    // Neither folder is in this window's project tree, as on another machine.
    const atlas = mountAgentPlus({ cwd: '/work/atlas', profile: NEW.profile, route: NEW })
    const beta = mountAgentPlus({ cwd: '/work/beta', profile: NEW.profile, route: NEW })
    const oldAtlas = mountAgentPlus({ cwd: '/work/atlas', profile: OLD.profile, route: OLD })
    const home = mountAgentPlus({ profile: NEW.profile, route: NEW })

    for (const plus of [atlas, beta, oldAtlas, home, atlas, beta, oldAtlas, home]) {
      plus()
      await flush()
    }

    expect(creates()).toHaveLength(4)
  })

  it("a project's repeated \"+\" goes back to its blank tab and leaves no phantom New chat behind", async () => {
    const releases = holdCreates()
    const openNewSessionTile = mountPlusActions()
    const target = { claimPendingProject: true, profile: NEW.profile, route: NEW }

    const click = async (projectId: string) => {
      armPortalProjectNewChat(NEW, projectId, [])
      openNewSessionTabFor(openNewSessionTile, target)
      await flush()
    }

    const release = async () => {
      await act(async () => releases.splice(0).forEach(answer => answer()))
      await flush()
    }

    await click('atlas')
    await click('atlas')
    expect(creates()).toHaveLength(1)
    await release()
    expect($pendingPortalProjectForNewChat.get()).toBeNull()

    await click('atlas')
    expect(creates()).toHaveLength(1)
    expect($pendingPortalProjectForNewChat.get()).toBeNull()

    // Another folderless project of the same agent is not the same place.
    await click('beta')
    await release()
    expect(creates()).toHaveLength(2)
  })

  it("a project's \"+\" opens a new tab once its blank tab was moved to another folder", async () => {
    let n = 0
    vi.mocked(requestGatewayForAgent).mockImplementation(async () => {
      n += 1

      return { session_id: `moved-rt-${n}`, stored_session_id: `moved-draft-${n}`, info: {} }
    })
    const openNewSessionTile = mountPlusActions()

    const { result: cwdActions } = renderHook(() =>
      useCwdActions({
        activeSessionIdRef: { current: 'existing-runtime' },
        requestGateway: async <T,>(_method: string, params?: Record<string, unknown>) => ({ cwd: params?.cwd }) as T
      })
    )

    const click = async (cwd?: string) => {
      armPortalProjectNewChat(NEW, 'atlas', [])
      openNewSessionTabFor(openNewSessionTile, { claimPendingProject: true, cwd, profile: NEW.profile, route: NEW })
      await flush()
    }

    await click('/repos/atlas')
    await click('/repos/atlas')
    expect(creates()).toHaveLength(1)

    await act(() => cwdActions.current.changeSessionCwd('/repos/beta', 'moved-rt-1'))
    await click('/repos/atlas')
    expect(creates()).toHaveLength(2)
    expect(creates()[1][3]).toMatchObject({ cwd: '/repos/atlas' })
    expect($pendingPortalProjectForNewChat.get()).toBeNull()
  })
})
