import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesModule from '@/hermes'
import { getSession } from '@/hermes'
import { $activeGatewayProfile, $gatewaySwapTarget, $profiles } from '@/store/profile'
import { $projectTree } from '@/store/projects'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  _resetSessionOwnerHintsForTests,
  getSessionOwnerHint,
  setSessionOwnerHint
} from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { markSessionCreatedThisRun } from './created-this-run'
import { rememberedOwnerForResume } from './remembered-owner'
import { probeStoredSession } from './utils'

vi.mock('@/hermes', async importActual => ({
  ...(await importActual<typeof HermesModule>()),
  getSession: vi.fn()
}))

const mockGetSession = vi.mocked(getSession)

// The session lives on this device. A saved hint names another gateway, and no
// sidebar row is cached to contradict it (an older chat past the recents page,
// or one a plugin opened).
const STALE = { connectionId: 'mac-mini', profile: 'default' }

const NOT_FOUND = '404: {"detail":"Session not found"}'

const reset = () => {
  $gatewaySwapTarget.set(null)
  _resetSessionOwnerHintsForTests({ storage: true })
  $cronSessions.set([])
  $messagingSessions.set([])
  $sessions.set([])
  $projectTree.set([])
  $unlistedSessionOwnerRows.set([])
}

const answerFromStaleOwner = (failure: string) =>
  mockGetSession.mockImplementation(async (id, scope) => {
    if (scope && typeof scope === 'object' && scope.connectionId === STALE.connectionId) {
      throw new Error(failure)
    }

    return { id, profile: 'default' } as SessionInfo
  })

describe('a saved owner hint its own gateway denies', () => {
  beforeEach(() => {
    reset()
    $profiles.set([{ name: 'default' } as never])
    $activeGatewayProfile.set('default')
    mockGetSession.mockReset()
    answerFromStaleOwner(NOT_FOUND)
  })

  afterEach(() => {
    reset()
    $profiles.set([])
  })

  it('does not survive to route the next resume to the gateway that said not found', async () => {
    setSessionOwnerHint('stored-1', STALE)

    const first = rememberedOwnerForResume('stored-1')

    expect(first).toMatchObject(STALE)
    expect(await probeStoredSession('stored-1', first)).toEqual({ status: 'gone' })

    // The named owner answered an explicit session 404: the hint is disproved.
    expect(getSessionOwnerHint('stored-1')).toBeUndefined()
    expect(rememberedOwnerForResume('stored-1')).toBeUndefined()

    // With the hint gone, the retry resolves the session where it really is.
    expect(await probeStoredSession('stored-1', rememberedOwnerForResume('stored-1'))).toMatchObject({
      status: 'found'
    })
  })

  it('drops only the denied route and keeps another saved owner', async () => {
    const other = { connectionId: 'ssh-proxmox', profile: 'bot' }

    setSessionOwnerHint('stored-1', STALE)
    setSessionOwnerHint('stored-1', other)

    expect(await probeStoredSession('stored-1', STALE)).toEqual({ status: 'gone' })
    expect(getSessionOwnerHint('stored-1')).toMatchObject(other)
  })

  // A hidden Bot Chat or plugin-opened session has no sidebar row: its hint is
  // the only owner record, so only the owner's own explicit answer disproves it.
  it.each([
    ['a network failure', 'fetch failed: ECONNREFUSED'],
    ['a timeout', 'Request timed out after 15000ms'],
    ['an auth failure', '401: {"detail":"Unauthorized"}'],
    ['a server error', '500: Internal Server Error'],
    ['a bare 404 from a proxy', '404: Not Found']
  ])('keeps the hint through %s', async (_name, failure) => {
    answerFromStaleOwner(failure)
    setSessionOwnerHint('stored-1', STALE)

    expect(await probeStoredSession('stored-1', STALE)).toEqual({ status: 'inconclusive' })
    expect(getSessionOwnerHint('stored-1')).toMatchObject(STALE)
  })

  it('keeps the hint while a gateway swap is in flight', async () => {
    $gatewaySwapTarget.set('default')
    setSessionOwnerHint('stored-1', STALE)

    expect(await probeStoredSession('stored-1', STALE)).toEqual({ status: 'gone' })
    expect(getSessionOwnerHint('stored-1')).toMatchObject(STALE)
  })

  // The probe asks `targetProfile || profile`. A 404 for one backend profile
  // says nothing about a hint that was corrected to another while it ran.
  it('keeps a hint whose target profile is not the one that was probed', async () => {
    const corrected = { ...STALE, targetProfile: 'designer' }

    setSessionOwnerHint('stored-1', corrected)

    expect(await probeStoredSession('stored-1', STALE)).toEqual({ status: 'gone' })
    expect(getSessionOwnerHint('stored-1')).toMatchObject(corrected)
  })

  // A draft has no stored row until its first turn, so its owner 404s honestly.
  it('keeps the hint of a session created this run', async () => {
    markSessionCreatedThisRun('draft-1')
    setSessionOwnerHint('draft-1', STALE)

    expect(await probeStoredSession('draft-1', STALE)).toEqual({ status: 'gone' })
    expect(getSessionOwnerHint('draft-1')).toMatchObject(STALE)
  })
})
