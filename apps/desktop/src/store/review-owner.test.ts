// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import type * as DesktopGit from '@/lib/desktop-git'

import {
  $reviewOpen,
  $reviewScope,
  $reviewScopeCwd,
  clearReviewPin,
  openReviewForPath,
  pinnedReviewAccess,
  pinnedReviewEnds,
  pinReviewRange
} from './review'
import { $reviewPin, $reviewTurnRecords, recordedTurnForMessage, settledTurnsIn, turnPin } from './review-range'
import { $activeSessionId, $currentCwd } from './session'
import { clearRuntimeSessionOwners, recordRuntimeSessionEventScope } from './session-runtime-owners'
import { $sessionStates } from './session-states'

// Two gateways each run a chat in a checkout at the SAME absolute path. Every git read for a
// chat's turns — capture, pin, compare menu, diff, transcript link and the composer's review
// request — must go to the gateway that owns that chat, never this window's git nor the other one.

type Stub = Record<string, ReturnType<typeof vi.fn>>

const bridges = vi.hoisted(() => new Map<string, { review: Record<string, ReturnType<typeof vi.fn>> }>())

vi.mock('@/lib/desktop-git', async importOriginal => ({
  ...(await importOriginal<typeof DesktopGit>()),
  desktopGitFor: (owner: { connectionId: string; profile: string }) => bridges.get(owner.connectionId)
}))
vi.mock('@/lib/oneshot', () => ({ requestOneShot: vi.fn() }))
vi.mock('./coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

const flush = () => new Promise(resolve => setTimeout(resolve, 0))
const tree = (machine: string, n: number) => `${machine}${n}`.padEnd(40, '0')

/** Snapshot trees in order; a turn's end equals the next turn's start unless something else edited. */
function bridge(machine: string, trees = [1, 2, 2, 3, 3, 4]): Stub {
  let shot = 0

  const review: Stub = {
    diff: vi.fn(async () => `${machine} diff`),
    list: vi.fn(async () => ({ base: null, files: [] })),
    rangeAccess: vi.fn(async (_cwd: string, spec: string) => {
      const [base, head] = spec.split('..')

      return { base, head, objects: `/tmp-${machine}/hermes-review-objects-1000/store/objects` }
    }),
    revParse: vi.fn(async () => `${machine}-head`),
    resolveTarget: vi.fn(async () => ({ error: 'unknown' })),
    shipInfo: vi.fn(async () => ({ ghReady: false, pr: null })),
    snapshot: vi.fn(async () => ({ head: `${machine}-head`, tree: tree(machine, trees[shot++]) }))
  }

  return review
}

const state = (busy: boolean, prompt: string, replyId?: string): ClientSessionState =>
  ({
    busy,
    cwd: '/repo',
    messages: [
      { id: `u-${prompt}`, parts: [{ text: prompt, type: 'text' }], role: 'user' },
      ...(replyId ? [{ id: replyId, parts: [], role: 'assistant' }] : [])
    ]
  }) as unknown as ClientSessionState

async function playTurn(runtimeId: string, prompt: string) {
  $sessionStates.set({ ...$sessionStates.get(), [runtimeId]: state(true, prompt) })
  await flush()
  $sessionStates.set({ ...$sessionStates.get(), [runtimeId]: state(false, prompt, `reply-${prompt}`) })
  await flush()
  await flush()
}

const east = { connectionId: 'gw-east', profile: 'default' }
const west = { connectionId: 'gw-west', profile: 'default' }
let windowGit: Stub
let eastGit: Stub
let westGit: Stub

beforeEach(() => {
  windowGit = bridge('window')
  eastGit = bridge('east')
  westGit = bridge('west')
  bridges.set('gw-east', { review: eastGit })
  bridges.set('gw-west', { review: westGit })
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { git: { review: windowGit } }
  clearRuntimeSessionOwners()
  recordRuntimeSessionEventScope({ ...east, session_id: 'rt-east' })
  recordRuntimeSessionEventScope({ ...west, session_id: 'rt-west' })
  $reviewOpen.set(true)
  $reviewScope.set('uncommitted')
  $reviewScopeCwd.set(null)
  $currentCwd.set('/repo')
  $activeSessionId.set('rt-east')
  $sessionStates.set({})
  $reviewTurnRecords.set([])
  clearReviewPin()
})

afterEach(() => {
  bridges.clear()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('turn review on two machines with the same checkout path', () => {
  it('captures, lists, pins, diffs and links each turn on the gateway that ran it', async () => {
    await playTurn('rt-east', 'east one')
    await playTurn('rt-west', 'west one')
    await playTurn('rt-east', 'east two')

    expect(windowGit.snapshot).not.toHaveBeenCalled()
    expect(eastGit.snapshot).toHaveBeenCalledTimes(4)
    expect(westGit.snapshot).toHaveBeenCalledTimes(2)

    const records = $reviewTurnRecords.get()
    const eastTurns = settledTurnsIn('/repo', east, records)

    // The compare menu for the east chat lists only east turns, and the west turn in between is
    // not "an edit between turns" on east.
    expect(eastTurns.map(record => record.prompt)).toEqual(['east two', 'east one'])
    expect(settledTurnsIn('/repo', west, records).map(record => record.prompt)).toEqual(['west one'])

    const pin = turnPin(eastTurns[0], records)!
    expect(pin).toMatchObject({ base: tree('east', 2), changedBefore: false, head: tree('east', 3), owner: east })

    // Transcript link: the reply's recorded turn, bound to its owner.
    expect(recordedTurnForMessage(records, 'rt-east', '/repo', 'reply-east two')).toEqual(pin)

    pinReviewRange(pin)
    await flush()
    expect(eastGit.list).toHaveBeenLastCalledWith('/repo', 'range', `${pin.base}..${pin.head}`)
    expect(westGit.list).not.toHaveBeenCalled()
    expect(windowGit.list).not.toHaveBeenCalled()

    // The composer's review request names the same machine's immutable ends.
    await expect(pinnedReviewEnds()).resolves.toEqual({ base: pin.base, cwd: '/repo', head: pin.head, owner: east })
    // Pinning and reading never ask where the snapshots live...
    expect(eastGit.rangeAccess).not.toHaveBeenCalled()
    // ...the explicit click asks only that machine where its agent reads the snapshots.
    await expect(pinnedReviewAccess()).resolves.toEqual({
      base: pin.base,
      cwd: '/repo',
      head: pin.head,
      objects: '/tmp-east/hermes-review-objects-1000/store/objects'
    })
    expect(eastGit.rangeAccess).toHaveBeenCalledWith('/repo', `${pin.base}..${pin.head}`)
    expect(westGit.rangeAccess).not.toHaveBeenCalled()
    expect(windowGit.rangeAccess).not.toHaveBeenCalled()

    // The main chat moves to the west chat at the same path: the east pin does not follow it, and
    // an east pin offered to the west pane is refused rather than read from west's git.
    const pending = pinnedReviewAccess()
    $activeSessionId.set('rt-west')
    expect($reviewPin.get()).toBeNull()
    // A clone can have identical tree IDs. A late reply must not put east's private path in west's composer.
    pinReviewRange({ ...pin, owner: west })
    await expect(pending).resolves.toBeNull()
    clearReviewPin()
    await new Promise(resolve => setTimeout(resolve, 150))
    expect($reviewPin.get()).toBeNull()
    pinReviewRange(pin)
    expect($reviewPin.get()).toBeNull()
    expect(westGit.list).toHaveBeenLastCalledWith('/repo', 'uncommitted', null)
    expect(eastGit.list).toHaveBeenCalledTimes(1)
  })

  it("records a new chat's first turn on the gateway its create dialled, before any event proves it", async () => {
    // A new chat: the created view seeds the busy turn on a runtime state that has no folder yet,
    // then applies the runtime's info (folder + the create's route). No event has arrived yet.
    const seeded = { ...state(true, 'first'), cwd: undefined } as unknown as ClientSessionState
    $sessionStates.set({ 'rt-new': seeded })
    await flush()
    $sessionStates.set({ 'rt-new': { ...state(true, 'first'), owner: { ...west, targetProfile: undefined } } })
    await flush()
    recordRuntimeSessionEventScope({ ...west, session_id: 'rt-new' })
    $sessionStates.set({ 'rt-new': state(false, 'first', 'reply-first') })
    await flush()
    await flush()
    await playTurn('rt-new', 'second')

    expect(windowGit.snapshot).not.toHaveBeenCalled()
    expect(westGit.snapshot).toHaveBeenCalledTimes(4)
    expect(settledTurnsIn('/repo', west, $reviewTurnRecords.get()).map(record => record.prompt)).toEqual([
      'second',
      'first'
    ])
  })

  it('attaches a stopped tool-only tail to the reply the transcript actually renders', async () => {
    $sessionStates.set({ 'rt-east': state(true, 'edit') })
    await flush()
    const stopped = state(false, 'edit', 'sealed')
    stopped.messages!.push({
      id: 'tools',
      role: 'assistant',
      interrupted: true,
      parts: [{ type: 'tool-call', toolName: 'edit', toolCallId: 'edit-1', args: {} }]
    } as NonNullable<ClientSessionState['messages']>[number])
    $sessionStates.set({ 'rt-east': stopped })
    await flush()
    await flush()
    const records = $reviewTurnRecords.get()
    expect(recordedTurnForMessage(records, 'rt-east', '/repo', 'sealed')).toMatchObject({ owner: east })
    expect(recordedTurnForMessage(records, 'rt-east', '/repo', 'tools')).toBeNull()
    pinReviewRange(turnPin(records[0], records)!)
    await openReviewForPath('/repo/new.ts')
    expect($reviewPin.get()).toBeNull()
    expect(eastGit.list).toHaveBeenLastCalledWith('/repo', 'uncommitted', null)
  })

  it('never falls back to another machine when the owning gateway is unreachable', async () => {
    bridges.delete('gw-west')
    await playTurn('rt-west', 'orphan')

    expect(windowGit.snapshot).not.toHaveBeenCalled()
    expect(eastGit.snapshot).not.toHaveBeenCalled()
    expect(settledTurnsIn('/repo', west, $reviewTurnRecords.get())[0]).toMatchObject({ end: null, start: null })
  })
})
