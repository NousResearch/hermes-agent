import { afterEach, describe, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { $pinnedSessionIds } from '@/store/layout'
import { $sessions } from '@/store/session'
import {
  $unconfirmedPinWrites,
  isUnconfirmedPinWriteForRow,
  resetSessionPinMirror,
  settleRemotePinWrite
} from '@/store/session-pin-sync'
import { makeSessionInfo } from '@/test/session-info'

import { ambiguousSessionIds, simplifiedPins } from './simplified-session-model'

afterEach(() => {
  $apiRequestScope.set({ connectionId: null, profile: null })
  $pinnedSessionIds.set([])
  $sessions.set([])
  resetSessionPinMirror()
})

describe('ambiguousSessionIds', () => {
  it('does not flag an untagged ambient row and its local-tagged copy as twins', () => {
    $apiRequestScope.set({ connectionId: null, profile: 'default' })
    const bare = makeSessionInfo({ id: 'same', profile: 'default' })
    const local = makeSessionInfo({ connection_id: 'local', id: 'same', profile: 'default' })

    expect(ambiguousSessionIds([bare, local]).has('same')).toBe(false)
  })

  it('normalizes an untagged row to the ambient remote owner, not to local', () => {
    $apiRequestScope.set({ connectionId: 'remote-a', profile: 'default' })
    const bare = makeSessionInfo({ id: 'same', profile: 'default' })
    const remote = makeSessionInfo({ connection_id: 'remote-a', id: 'same', profile: 'default' })
    const local = makeSessionInfo({ connection_id: 'local', id: 'same', profile: 'default' })

    expect(ambiguousSessionIds([bare, remote]).has('same')).toBe(false)
    expect(ambiguousSessionIds([bare, local]).has('same')).toBe(true)
  })

  it('flags a local row and its same-id remote twin, however local is spelled', () => {
    const remote = makeSessionInfo({ connection_id: 'remote-b', id: 'same', profile: 'default' })

    for (const connectionId of [null, 'local']) {
      $apiRequestScope.set({ connectionId, profile: 'default' })

      expect(
        ambiguousSessionIds([makeSessionInfo({ id: 'same', profile: 'default' }), remote]).has('same')
      ).toBe(true)
      expect(
        ambiguousSessionIds([makeSessionInfo({ connection_id: 'local', id: 'same', profile: 'default' }), remote]).has(
          'same'
        )
      ).toBe(true)
    }
  })

  it('collapses a bare row and its local-tagged copy when local is spelled explicitly', () => {
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
    const bare = makeSessionInfo({ id: 'same', profile: 'default' })
    const local = makeSessionInfo({ connection_id: 'local', id: 'same', profile: 'default' })

    expect(ambiguousSessionIds([bare, local]).has('same')).toBe(false)
  })

  it('folds two connections that reach one gateway into one owner', () => {
    const installIds: Record<string, string> = { 'lan-direct': 'gw-shared', 'lan-ssh': 'gw-shared' }
    const installIdOf = (connectionId: string) => installIds[connectionId]

    expect(
      ambiguousSessionIds(
        [
          makeSessionInfo({ connection_id: 'lan-direct', id: 'same', profile: 'default' }),
          makeSessionInfo({ connection_id: 'lan-ssh', id: 'same', profile: 'default' })
        ],
        'local',
        installIdOf
      ).has('same')
    ).toBe(false)
  })

  it('still flags same-ID rows whose install ids differ or are unknown', () => {
    const installIds: Record<string, string> = { 'lan-direct': 'gw-shared' }
    const installIdOf = (connectionId: string) => installIds[connectionId]

    expect(
      ambiguousSessionIds(
        [
          makeSessionInfo({ connection_id: 'lan-direct', id: 'same', profile: 'default' }),
          makeSessionInfo({ connection_id: 'studio', id: 'same', profile: 'default' })
        ],
        'local',
        installIdOf
      ).has('same')
    ).toBe(true)

    expect(
      ambiguousSessionIds(
        [
          makeSessionInfo({ connection_id: 'lan-direct', id: 'same', profile: 'default' }),
          makeSessionInfo({ connection_id: 'lan-ssh', id: 'same', profile: 'default' })
        ],
        'local',
        () => undefined
      ).has('same')
    ).toBe(true)
  })

  it('still flags genuine same-ID twins on different machines and in different profiles', () => {
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })

    expect(
      ambiguousSessionIds([
        makeSessionInfo({ connection_id: 'remote-a', id: 'same', profile: 'default' }),
        makeSessionInfo({ connection_id: 'remote-b', id: 'same', profile: 'default' })
      ]).has('same')
    ).toBe(true)
    expect(
      ambiguousSessionIds([
        makeSessionInfo({ id: 'same', profile: 'default' }),
        makeSessionInfo({ id: 'same', profile: 'research' })
      ]).has('same')
    ).toBe(true)
  })
})

describe('simplifiedPins', () => {
  it('keeps an untouched remote twin in Pinned after the local twin unpins, while fencing stale local pages', () => {
    $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
    const installIds: Record<string, string> = { local: 'gw-local', 'remote-b': 'gw-remote', ssh: 'gw-local' }
    const installIdOf = (connectionId: string) => installIds[connectionId]
    const local = makeSessionInfo({ id: 'twin', pinned: true, profile: 'default' })
    const remote = makeSessionInfo({ connection_id: 'remote-b', id: 'twin', pinned: true, profile: 'default' })
    $sessions.set([local, remote])
    $pinnedSessionIds.set(['twin'])

    settleRemotePinWrite(local, false, undefined, installIdOf)

    const unconfirmed = $unconfirmedPinWrites.get()
    // Simulate a stale local list page still reporting `pinned: true` alongside the pinned remote twin.
    const staleLocal = makeSessionInfo({ id: 'twin', pinned: true, profile: 'default' })
    const staleSshAlias = makeSessionInfo({ connection_id: 'ssh', id: 'twin', pinned: true, profile: 'default' })
    const pinned = simplifiedPins(
      [staleLocal, staleSshAlias, remote],
      $pinnedSessionIds.get(),
      unconfirmed,
      undefined,
      'local',
      installIdOf,
      row => isUnconfirmedPinWriteForRow(row, unconfirmed, installIdOf)
    )

    expect(pinned.map(row => row.connection_id)).toEqual(['remote-b'])
  })
})
