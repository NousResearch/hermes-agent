import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope, setApiRequestConnection } from '@/api/client'
import { completionOwner } from '@/app/chat/composer/hooks/completion-route'
import { loadPromptHistory, promptHistoryEntries } from '@/app/chat/composer/prompt-history'
import type { HermesGateway } from '@/hermes'
import { rememberArchivedSession, resetArchiveUndoHistory, takeLastArchivedSession } from '@/store/archive-undo'
import { $goalDialogDrafts } from '@/store/goal-editor-drafts'
import { $sessionsLimit, resetSessionsLimit, SIDEBAR_SESSIONS_PAGE_SIZE } from '@/store/layout'
import { $notifications, clearNotifications, notify } from '@/store/notifications'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import {
  $activeSessionId,
  $cronSessions,
  $currentBranch,
  $currentCwd,
  $freshDraftReady,
  $messagingSessions,
  $sessionProfilesFailed,
  $sessionProfilesTruncated,
  $sessions,
  $sessionsLoading,
  setActiveSessionId,
  setCronSessions,
  setCurrentBranch,
  setCurrentCwdTransient,
  setFreshDraftReady,
  setMessagingSessions,
  setSessionProfilesFailed,
  setSessionProfilesTruncated,
  setSessions,
  setSessionsLoading
} from '@/store/session'
import { $stalledSessionIds } from '@/store/session-states'
import { $starmapGraph, watchStarmapGraph } from '@/store/starmap'
import { $retainedTodosBySession, restoreSessionTodosFromSnapshot } from '@/store/todos'
import {
  $transcriptTailBySessionId,
  clearTranscriptTailPaging,
  recordTranscriptTail,
  transcriptTailState
} from '@/store/transcript-tail'
import type { StarmapGraph } from '@/types/hermes'

import {
  $gatewaySwitching,
  beginGatewaySwitch,
  endGatewaySwitch,
  recoverActiveSourceAfterFailedGatewaySwitch,
  registerGatewaySwitchLifecycle,
  wipeSessionListsForGatewaySwitch
} from './gateway-switch'

// Each star map fetch records the connection requests route to when it is issued.
const { starmapFetchScopes } = vi.hoisted(() => ({ starmapFetchScopes: [] as Array<null | string> }))

vi.mock(import('@/hermes'), async importOriginal => ({
  ...(await importOriginal()),
  getStarmapGraph: () => {
    starmapFetchScopes.push($apiRequestScope.get().connectionId)

    return new Promise(() => undefined)
  }
}))

vi.mock('@/lib/query-client', () => ({
  invalidateProfileScopedQueries: vi.fn()
}))

vi.mock('@/lib/github-pr-links', () => ({
  resetGithubPrPreviews: vi.fn()
}))

const { resetGithubPrPreviews } = await import('@/lib/github-pr-links')

vi.mock('@/lib/linear-issue-links', () => ({
  resetLinearIssuePreviews: vi.fn()
}))

const { resetLinearIssuePreviews } = await import('@/lib/linear-issue-links')

vi.mock(import('@/store/profile'), async importOriginal => {
  const actual = await importOriginal()

  return {
    ...actual,
    invalidateProfileListFetches: vi.fn()
  }
})

const { invalidateProfileListFetches } = await import('@/store/profile')

describe('wipeSessionListsForGatewaySwitch', () => {
  beforeEach(() => {
    $gatewaySwitching.set(false)
    setSessions([{ id: 's1', title: 'old', profile: 'default' } as never])
    setSessionProfilesTruncated({ default: true })
    setSessionProfilesFailed([{ profile: 'work' }])
    setCronSessions([{ id: 'c1', title: 'cron', profile: 'default' } as never])
    setMessagingSessions([{ id: 'm1', title: 'tg', profile: 'default' } as never])
    $stalledSessionIds.set(['s1'])
    setSessionsLoading(false)
    setFreshDraftReady(false)
    $sessionsLimit.set(SIDEBAR_SESSIONS_PAGE_SIZE * 3)
  })

  afterEach(() => {
    resetSessionsLimit()
    setSessions([])
    setSessionProfilesFailed([])
    setCronSessions([])
    setMessagingSessions([])
    $stalledSessionIds.set([])
    setSessionsLoading(true)
    $gatewaySwitching.set(false)
    clearTranscriptTailPaging()
  })

  it('isolates new-chat history across live gateway picks and soft re-homes', async () => {
    const owner = completionOwner(null)
    const client = (text: string) =>
      ({ socketIdentity: {}, request: vi.fn().mockResolvedValue({ entries: [text] }) }) as unknown as HermesGateway
    const a = client('private on A')
    const b = client('private on B')

    loadPromptHistory(a, owner, 'default')
    await vi.waitFor(() => expect(promptHistoryEntries(owner, 'default', a)).toEqual(['private on A']))

    // A live pick changes sockets without wiping the other registered gateways.
    loadPromptHistory(b, owner, 'default')
    expect.soft(promptHistoryEntries(owner, 'default', b)).toEqual([])
    expect.soft(b.request).toHaveBeenCalledWith('prompt.history.list', { profile: 'default' })

    await vi.waitFor(() => expect(promptHistoryEntries(owner, 'default', b)).toEqual(['private on B']))

    // A Settings apply can reuse the same client for a different backend.
    wipeSessionListsForGatewaySwitch()
    expect(promptHistoryEntries(owner, 'default', a)).toEqual([])
    expect(promptHistoryEntries(owner, 'default', b)).toEqual([])
  })

  it('keeps open goal dialogs: each is keyed by its own machine and profile, and a recycle of the same backend must not close it', () => {
    const drafts = {
      'conn-a\u0000default\u0000s1': {
        edit: { id: 'd1', round: { createdAt: 1, title: 'Ship' }, selectionEnd: 0, selectionStart: 0, text: 'Ship it' }
      }
    }
    $goalDialogDrafts.set(drafts)
    wipeSessionListsForGatewaySwitch()
    expect($goalDialogDrafts.get()).toBe(drafts)
  })

  it("forgets the outgoing gateway's PR link previews", () => {
    vi.mocked(resetGithubPrPreviews).mockClear()
    wipeSessionListsForGatewaySwitch()
    expect(resetGithubPrPreviews).toHaveBeenCalledTimes(1)
  })

  it("forgets the outgoing gateway's Linear issue link previews", () => {
    vi.mocked(resetLinearIssuePreviews).mockClear()
    wipeSessionListsForGatewaySwitch()
    expect(resetLinearIssuePreviews).toHaveBeenCalledTimes(1)
  })

  it('clears lists and arms loading so sidebar skeletons retrigger', () => {
    restoreSessionTodosFromSnapshot(
      's1',
      {
        revision: 2,
        todos: [{ id: 'task', content: 'Old gateway task', status: 'in_progress' }]
      },
      false
    )
    wipeSessionListsForGatewaySwitch()

    expect($retainedTodosBySession.get().s1).toBeUndefined()

    expect($sessions.get()).toEqual([])
    expect($sessionProfilesTruncated.get()).toEqual({})
    // The outgoing gateway's failed scans must not hide the next one's empty profile sections.
    expect($sessionProfilesFailed.get()).toEqual([])
    expect($cronSessions.get()).toEqual([])
    expect($messagingSessions.get()).toEqual([])
    expect($stalledSessionIds.get()).toEqual([])
    expect($sessionsLoading.get()).toBe(true)
    expect($sessionsLimit.get()).toBe(SIDEBAR_SESSIONS_PAGE_SIZE)
  })

  it("drops the outgoing gateway's draft workspace so the next gateway seeds its own (#114306)", () => {
    setCurrentCwdTransient('/opt/data/profiles/tenant-a')
    setCurrentBranch('main')

    wipeSessionListsForGatewaySwitch()

    expect($currentCwd.get()).toBe('')
    expect($currentBranch.get()).toBe('')
  })

  it("leaves the outgoing backend's project scope so the next draft cannot start in it (#54990)", () => {
    $projectScope.set('p_old_backend')

    wipeSessionListsForGatewaySwitch()

    expect($projectScope.get()).toBe(ALL_PROJECTS)
  })

  it("forgets the previous backend's in-memory paging state", () => {
    const page = {
      messages: Array.from({ length: 120 }, (_, index) => ({
        id: index,
        role: 'user' as const,
        content: '',
        timestamp: 1
      })),
      pagination: { limit: 120, offset: 0, order: 'latest' as const, returned: 120 }
    }

    recordTranscriptTail('recycled-id', page, { connectionId: 'local', profile: 'default' })

    wipeSessionListsForGatewaySwitch()

    // A same-id session on the next backend must resolve its own tail alone.
    recordTranscriptTail('recycled-id', page, { connectionId: 'remote-1', profile: 'default' })
    expect(Object.keys($transcriptTailBySessionId.get())).toHaveLength(1)
    expect(transcriptTailState('recycled-id')?.possiblyTruncated).toBe(true)
  })

  it('strands in-flight profile-list fetches so the old backend cannot repaint the rail (#85731)', () => {
    // The soft re-home moves /api/profiles routing to the NEW backend; a
    // response still in flight from the previous one must be invalidated
    // here, in the same wipe every connection/mode apply funnels through.
    wipeSessionListsForGatewaySwitch()

    expect(invalidateProfileListFetches).toHaveBeenCalled()
  })

  it("drops the outgoing backend's star map so the next open (or an open view) scans the new one", () => {
    $starmapGraph.set({ edges: [], nodes: [{ id: 'old-backend-skill' }] } as unknown as StarmapGraph)

    wipeSessionListsForGatewaySwitch()

    expect($starmapGraph.get()).toBeNull()
  })
})

describe('star map across a connection switch', () => {
  afterEach(() => {
    $gatewaySwitching.set(false)
    setApiRequestConnection(null)
  })

  // A -> B with the same profile name: no profile change follows to reload it, so the switch
  // itself must, and only once requests route to B.
  it('reloads an open star map from the new connection only after the switch ends', async () => {
    setApiRequestConnection('conn-a')
    const unwatch = watchStarmapGraph()

    try {
      await vi.waitFor(() => expect(starmapFetchScopes).toEqual(['conn-a']))

      const token = beginGatewaySwitch()
      expect(starmapFetchScopes).toEqual(['conn-a'])

      setApiRequestConnection('conn-b')
      endGatewaySwitch(token)

      expect(starmapFetchScopes).toEqual(['conn-a', 'conn-b'])
    } finally {
      unwatch()
    }
  })
})

describe('beginGatewaySwitch / endGatewaySwitch — the shared switch commit point (#93937)', () => {
  beforeEach(() => {
    $gatewaySwitching.set(false)
    setSessions([{ id: 's1', title: 'old', profile: 'default' } as never])
    setActiveSessionId('a93bb39d')
    setSessionsLoading(false)
  })

  afterEach(() => {
    setSessions([])
    setActiveSessionId(null)
    setSessionsLoading(true)
    $gatewaySwitching.set(false)
  })

  it('raises the barrier, runs the registered machine-context reset, then wipes — synchronously, in that order', () => {
    const seen: string[] = []

    const off = registerGatewaySwitchLifecycle({
      beforeConnectionSwitch: () => {
        // The reset runs behind the barrier and BEFORE the wipe: it may still
        // read the outgoing session (to fresh-draft it), never a half-wiped one.
        seen.push(
          `switching=${$gatewaySwitching.get()} active=${$activeSessionId.get()} rows=${$sessions.get().length}`
        )
      },
      refreshSessions: async () => undefined
    })

    beginGatewaySwitch()

    expect(seen).toEqual(['switching=true active=a93bb39d rows=1'])
    expect($gatewaySwitching.get()).toBe(true)
    // The previous backend's runtime binding is gone before anything can dial.
    expect($activeSessionId.get()).toBeNull()
    expect($sessions.get()).toEqual([])
    expect($sessionsLoading.get()).toBe(true)

    endGatewaySwitch()
    expect($gatewaySwitching.get()).toBe(false)
    off()
  })

  it('keeps the lifecycle draft-vs-chat call across the wipe (#174092)', () => {
    // false: the address names a chat, kept un-bound for route resume.
    // true: an overlay / no routed chat, a ready blank draft.
    for (const ready of [false, true]) {
      setFreshDraftReady(!ready)

      const off = registerGatewaySwitchLifecycle({
        beforeConnectionSwitch: () => setFreshDraftReady(ready),
        refreshSessions: async () => undefined
      })

      beginGatewaySwitch()

      expect($activeSessionId.get()).toBeNull()
      expect($freshDraftReady.get()).toBe(ready)

      endGatewaySwitch()
      off()
    }
  })

  it('tears down its barrier when the registered lifecycle throws before the wipe', () => {
    const failure = new Error('machine-context reset failed')

    const off = registerGatewaySwitchLifecycle({
      beforeConnectionSwitch: () => {
        throw failure
      },
      refreshSessions: vi.fn(async () => undefined)
    })

    expect(() => beginGatewaySwitch()).toThrow(failure)
    expect($gatewaySwitching.get()).toBe(false)
    // No wipe started, so the still-active source remains intact and needs no
    // repaint. A later switch can acquire and release barrier ownership.
    expect($activeSessionId.get()).toBe('a93bb39d')
    expect($sessions.get()).toHaveLength(1)

    off()
    const next = beginGatewaySwitch()
    expect($gatewaySwitching.get()).toBe(true)
    endGatewaySwitch(next)
    expect($gatewaySwitching.get()).toBe(false)
  })

  it('does not disarm a newer switch while a partial-wipe recovery refresh is pending', async () => {
    const failure = new Error('profile fetch invalidation failed')
    let finishRefresh: () => void = () => undefined
    let refreshCompleted = false

    const refreshPending = new Promise<void>(resolve => {
      finishRefresh = resolve
    })

    const refreshSessions = vi.fn(async () => {
      await refreshPending
      refreshCompleted = true
    })

    const off = registerGatewaySwitchLifecycle({ beforeConnectionSwitch: () => undefined, refreshSessions })

    vi.mocked(invalidateProfileListFetches).mockImplementationOnce(() => {
      throw failure
    })

    expect(() => beginGatewaySwitch()).toThrow(failure)
    expect($gatewaySwitching.get()).toBe(false)
    await vi.waitFor(() => expect(refreshSessions).toHaveBeenCalledTimes(1))

    // A newer switch takes ownership while the old source repaint is still in
    // flight. Completing the old repaint must not lower the newer skeleton.
    const next = beginGatewaySwitch()
    expect($gatewaySwitching.get()).toBe(true)
    expect($sessionsLoading.get()).toBe(true)

    finishRefresh()
    await vi.waitFor(() => expect(refreshCompleted).toBe(true))
    await Promise.resolve()

    expect($sessionsLoading.get()).toBe(true)
    expect($gatewaySwitching.get()).toBe(true)

    endGatewaySwitch(next)
    expect($gatewaySwitching.get()).toBe(false)
    off()
  })

  it('does not refresh through a newer route when recovery is superseded before it starts', async () => {
    const failure = new Error('profile fetch invalidation failed')
    const refreshSessions = vi.fn(async () => undefined)
    const off = registerGatewaySwitchLifecycle({ beforeConnectionSwitch: () => undefined, refreshSessions })

    vi.mocked(invalidateProfileListFetches).mockImplementationOnce(() => {
      throw failure
    })

    expect(() => beginGatewaySwitch()).toThrow(failure)

    // Recovery is queued on a microtask. A newer switch that starts first owns
    // the active route, so the stale recovery must not issue a request through it.
    const next = beginGatewaySwitch()
    await Promise.resolve()
    await Promise.resolve()

    expect(refreshSessions).not.toHaveBeenCalled()
    expect($sessionsLoading.get()).toBe(true)

    endGatewaySwitch(next)
    off()
  })

  it('the barrier belongs to the LATEST switch: an older switch ending mid-commit of a newer one is a no-op', () => {
    const older = beginGatewaySwitch()
    const newer = beginGatewaySwitch()

    endGatewaySwitch(older)
    expect($gatewaySwitching.get()).toBe(true)

    endGatewaySwitch(newer)
    expect($gatewaySwitching.get()).toBe(false)

    // Host teardown forces it down regardless of ownership.
    beginGatewaySwitch()
    endGatewaySwitch()
    expect($gatewaySwitching.get()).toBe(false)
  })

  it('repeated overlapping commits safely re-run the lifecycle and wipe without losing barrier ownership', () => {
    const beforeConnectionSwitch = vi.fn()

    const off = registerGatewaySwitchLifecycle({
      beforeConnectionSwitch,
      refreshSessions: async () => undefined
    })

    const older = beginGatewaySwitch()
    // Simulate stale gateway-bound state racing back before the newer commit.
    setSessions([{ id: 'late', title: 'late old-source row', profile: 'default' } as never])
    setActiveSessionId('late-runtime')
    const newer = beginGatewaySwitch()

    expect(beforeConnectionSwitch).toHaveBeenCalledTimes(2)
    expect($sessions.get()).toEqual([])
    expect($activeSessionId.get()).toBeNull()

    endGatewaySwitch(older)
    expect($gatewaySwitching.get()).toBe(true)
    endGatewaySwitch(newer)
    expect($gatewaySwitching.get()).toBe(false)
    off()
  })

  it('still severs the bindings when no lifecycle is registered (windows that never mount the boot hook)', () => {
    beginGatewaySwitch()

    expect($gatewaySwitching.get()).toBe(true)
    expect($activeSessionId.get()).toBeNull()
    expect($sessions.get()).toEqual([])

    endGatewaySwitch()
    expect($gatewaySwitching.get()).toBe(false)
  })

  it('an unregistered lifecycle no longer runs, and a stale unregister cannot evict a newer one', () => {
    const first = vi.fn()
    const second = vi.fn()

    const offFirst = registerGatewaySwitchLifecycle({
      beforeConnectionSwitch: first,
      refreshSessions: async () => undefined
    })

    const offSecond = registerGatewaySwitchLifecycle({
      beforeConnectionSwitch: second,
      refreshSessions: async () => undefined
    })

    // Stale unregister from the older host: the newer registration stays.
    offFirst()
    beginGatewaySwitch()
    endGatewaySwitch()

    expect(first).not.toHaveBeenCalled()
    expect(second).toHaveBeenCalledTimes(1)

    offSecond()
    beginGatewaySwitch()
    endGatewaySwitch()

    expect(second).toHaveBeenCalledTimes(1)
  })

  it('recoverActiveSourceAfterFailedGatewaySwitch re-pulls the still-active source and disarms the skeleton', async () => {
    const refreshSessions = vi.fn(async () => undefined)
    const off = registerGatewaySwitchLifecycle({ beforeConnectionSwitch: () => undefined, refreshSessions })

    const token = beginGatewaySwitch()
    expect($sessionsLoading.get()).toBe(true)

    recoverActiveSourceAfterFailedGatewaySwitch(token)
    endGatewaySwitch(token)
    await vi.waitFor(() => expect($sessionsLoading.get()).toBe(false))

    expect(refreshSessions).toHaveBeenCalledTimes(1)
    off()
  })

  it('a failing repaint (or none registered) still disarms the skeleton', async () => {
    const off = registerGatewaySwitchLifecycle({
      beforeConnectionSwitch: () => undefined,
      refreshSessions: async () => {
        throw new Error('backend busy')
      }
    })

    setSessionsLoading(true)
    const failingToken = beginGatewaySwitch()
    recoverActiveSourceAfterFailedGatewaySwitch(failingToken)
    endGatewaySwitch(failingToken)
    await vi.waitFor(() => expect($sessionsLoading.get()).toBe(false))
    off()

    setSessionsLoading(true)
    const debug = vi.spyOn(console, 'debug').mockImplementation(() => undefined)
    const missingLifecycleToken = beginGatewaySwitch()

    recoverActiveSourceAfterFailedGatewaySwitch(missingLifecycleToken)
    endGatewaySwitch(missingLifecycleToken)
    await vi.waitFor(() => expect($sessionsLoading.get()).toBe(false))
    debug.mockRestore()
  })
})

describe('archive undo across a gateway switch', () => {
  afterEach(() => {
    resetArchiveUndoHistory()
    clearNotifications()
  })

  it('drops the outgoing backend’s pending restore and its toast', () => {
    rememberArchivedSession({ sessionId: 'old-archived' })
    notify({ durationMs: 5_000, message: 'Archived' })

    wipeSessionListsForGatewaySwitch()

    expect(takeLastArchivedSession()).toBeUndefined()
    expect($notifications.get()).toEqual([])
  })
})
