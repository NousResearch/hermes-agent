// @vitest-environment jsdom
import '@/store/review'

import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import type * as DesktopGit from '@/lib/desktop-git'
import { $reviewTurnRecords } from '@/store/review-range'
import { $connection, $sessions } from '@/store/session'
import { clearRuntimeSessionOwners } from '@/store/session-runtime-owners'
import { $sessionStates } from '@/store/session-states'

import type { SessionCreateOverrides } from '../use-session-actions/create-overrides'

import { useSubmitPrompt } from './submit'
import type { GatewayRequest } from './utils'

// The agent's first edit can land the instant prompt.submit is admitted, while the chat's folder
// reaches the runtime state only later (a new chat's held view publishes after the send; a tile's
// runtime info arrives on its own). Review's record of that turn must start from the tree as it was
// before the prompt left, or say its start is unavailable: never a snapshot holding the edit.

const bridges = vi.hoisted(() => new Map<string, { review: Record<string, ReturnType<typeof vi.fn>> }>())

vi.mock('@/lib/desktop-git', async importOriginal => ({
  ...(await importOriginal<typeof DesktopGit>()),
  desktopGitFor: (owner: { connectionId: string }) => bridges.get(owner.connectionId)
}))
vi.mock('@/lib/oneshot', () => ({ requestOneShot: vi.fn() }))
vi.mock('@/store/coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))
vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

type ClientSessionState = ReturnType<typeof createClientSessionState>

const west = { connectionId: 'gw-west', profile: 'default' }
const later = (ms = 5) => new Promise(resolve => setTimeout(resolve, ms))

/** A checkout whose tree the agent edits the moment its prompt is admitted. */
function repo() {
  const disk = { tree: 'before'.padEnd(40, '0') }

  const snapshot = vi.fn(async () => {
    const tree = disk.tree // read when the request arrives, answered a moment later

    await later(2)

    return { head: 'head', tree }
  })

  return { disk, snapshot }
}

let windowGit: ReturnType<typeof repo>
let westGit: ReturnType<typeof repo>

beforeEach(() => {
  window.localStorage.clear()
  windowGit = repo()
  westGit = repo()
  bridges.set('gw-west', { review: { revParse: vi.fn(async () => 'head'), snapshot: westGit.snapshot } })
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
    git: { review: { revParse: vi.fn(async () => 'head'), snapshot: windowGit.snapshot } }
  }
  clearRuntimeSessionOwners()
  $sessions.set([])
  $sessionStates.set({})
  $connection.set(null)
  $reviewTurnRecords.set([])
})

afterEach(() => {
  cleanup()
  bridges.clear()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

function patchState(sid: string, updater: (state: ClientSessionState) => ClientSessionState): ClientSessionState {
  const next = updater(($sessionStates.get()[sid] as ClientSessionState | undefined) ?? createClientSessionState())
  $sessionStates.set({ ...$sessionStates.get(), [sid]: next })

  return next
}

function submitHook(opts: {
  activeRuntimeId: null | string
  create?: (overrides?: SessionCreateOverrides) => Promise<null | string>
  onPrompt: () => void
}) {
  const activeSessionIdRef = { current: opts.activeRuntimeId }
  const selectedStoredSessionIdRef = { current: null as null | string }

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'prompt.submit') {
      opts.onPrompt()
    }

    return { session_id: params?.session_id, status: 'started', submission_id: params?.submission_id }
  }) as unknown as GatewayRequest

  const deps = {
    activeSessionIdRef,
    selectedStoredSessionIdRef,
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async (_preview: unknown, overrides?: SessionCreateOverrides) => {
      const id = await opts.create!(overrides)
      activeSessionIdRef.current = id

      return id
    }),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => null,
    getRouteToken: () => 'route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId, attachments: [] })),
    updateSessionState: vi.fn(patchState)
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  return (text: string) => result.current(text)
}

async function settle(runtimeId: string) {
  await later(10)
  patchState(runtimeId, state => ({ ...state, busy: false, awaitingResponse: false }))
  await later(10)
}

it("starts a new chat's first turn from the tree before its prompt, on the created machine", async () => {
  const send = submitHook({
    activeRuntimeId: null,
    onPrompt: () => {
      westGit.disk.tree = 'edited'.padEnd(40, '0')
    },
    create: async overrides => {
      patchState('rt-new', state => state)
      // The view, its folder and owner, publish after prompt.submit, and its runtime state lands later still.
      overrides!.holdViewPublish!(
        () => {
          setTimeout(() => {
            overrides!.onRuntimeCreated?.('rt-new', null)
            patchState('rt-new', state => ({ ...state, cwd: '/repo', owner: { ...west, targetProfile: undefined } }))
          }, 5)

          return true
        },
        () => undefined,
        { cwd: '/repo', owner: { ...west, targetProfile: undefined } }
      )

      return 'rt-new'
    }
  })

  await act(async () => {
    expect(await send('edit the file')).toBe(true)
  })
  await act(() => settle('rt-new'))

  expect($reviewTurnRecords.get()).toMatchObject([
    { cwd: '/repo', owner: west, start: { tree: 'before'.padEnd(40, '0') }, end: { tree: 'edited'.padEnd(40, '0') } }
  ])
  // One start snapshot (before the send) and one end: none on this window's git.
  expect(westGit.snapshot).toHaveBeenCalledTimes(2)
  expect(windowGit.snapshot).not.toHaveBeenCalled()
})

it("marks a tile turn's start unavailable when its folder arrives only after the prompt left", async () => {
  patchState('rt-tile', state => ({ ...state, owner: { ...west, targetProfile: undefined } }))

  const send = submitHook({
    activeRuntimeId: 'rt-tile',
    onPrompt: () => {
      westGit.disk.tree = 'edited'.padEnd(40, '0')
      // The tile's runtime info (its folder) lands after the edit.
      setTimeout(() => patchState('rt-tile', state => ({ ...state, cwd: '/repo' })), 3)
    }
  })

  await act(async () => {
    expect(await send('edit the file')).toBe(true)
  })
  await act(() => settle('rt-tile'))

  expect($reviewTurnRecords.get()).toMatchObject([{ cwd: '/repo', owner: west, start: null }])
  // Only the settle snapshot: the turn's start was never taken after its edit.
  expect(westGit.snapshot).toHaveBeenCalledTimes(1)
  expect(windowGit.snapshot).not.toHaveBeenCalled()
})
