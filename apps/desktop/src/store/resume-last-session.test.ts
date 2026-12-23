// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { savedResumeLastSession } from '@/app/contrib/hooks/use-resume-last-session'
import { connectionScopeSuffix } from '@/lib/connection-scoped'

import { $connectionsRegistry } from './connection-registry-state'
import { setConnection } from './session'
import { dropTilesForProfile, migrateTilesForProfile } from './session-states'

const KEY_PREFIX = 'hermes-desktop-resume-last-session-v1:'
const setSaved = (profile: string, value: boolean, connection?: Parameters<typeof connectionScopeSuffix>[0]) => {
  window.localStorage.setItem(`${KEY_PREFIX}${profile}${connectionScopeSuffix(connection, false)}`, value ? '1' : '0')
}

afterEach(() => {
  setConnection(null)
  $connectionsRegistry.set(null)
  window.localStorage.clear()
})

describe('cached resume_last_session follows its profile', () => {
  it('moves local entries on rename, drops stale targets, and leaves remote entries alone', async () => {
    const remote = { baseUrl: 'https://box.example', connectionId: 'box', mode: 'remote' as const }
    setSaved('alpha', false)
    setSaved('alpha', true, remote)

    await migrateTilesForProfile('alpha', 'renamed')

    expect(savedResumeLastSession('alpha')).toBeUndefined()
    expect(savedResumeLastSession('renamed')).toBe(false)
    expect(savedResumeLastSession('alpha', remote)).toBe(true)
    expect(savedResumeLastSession('renamed', remote)).toBeUndefined()

    // Renaming a profile with no saved preference clears any leftover under the destination name.
    setSaved('stale-dest', false)
    await migrateTilesForProfile('fresh', 'stale-dest')
    expect(savedResumeLastSession('stale-dest')).toBeUndefined()
  })

  it('drops only the local entry on a local delete, even while a remote connection is active', () => {
    const remote = { baseUrl: 'https://box.example', connectionId: 'box', mode: 'remote' as const }
    setSaved('alpha', false)
    setSaved('keep', true)
    setSaved('alpha', false, remote)
    setConnection({ ...remote, profile: 'alpha' } as never)

    dropTilesForProfile('alpha', { connectionId: 'local', profile: 'alpha' })
    expect(savedResumeLastSession('alpha')).toBeUndefined()
    expect(savedResumeLastSession('keep')).toBe(true)
    expect(savedResumeLastSession('alpha', remote)).toBe(false)

    // Empty connectionId on an explicit route also targets local.
    setSaved('alpha', true)
    dropTilesForProfile('alpha', { connectionId: '', profile: 'alpha' })
    expect(savedResumeLastSession('alpha')).toBeUndefined()
    expect(savedResumeLastSession('alpha', remote)).toBe(false)
  })

  it('drops only the matching remote entry on a remote delete and fails closed for unknown remotes', () => {
    const urlRemote = {
      baseUrl: 'https://box.example',
      connectionId: 'box',
      mode: 'remote' as const,
      remoteKind: 'url' as const
    }
    const otherRemote = {
      baseUrl: 'https://other.example',
      connectionId: 'other',
      mode: 'remote' as const,
      remoteKind: 'url' as const
    }
    const sshRemote = {
      connectionId: 'mini',
      mode: 'remote' as const,
      remoteHost: 'me@mini.local',
      remoteKind: 'ssh' as const,
      ssh: { port: 2222 }
    }
    const directRemote = { baseUrl: 'https://direct.example', mode: 'remote' as const }

    $connectionsRegistry.set({
      primary: 'local',
      secureTokenStorage: false,
      version: 2,
      connections: [
        { id: 'local', kind: 'local', label: 'Local', tokenPreview: null, tokenSet: false },
        { id: 'box', kind: 'remote', label: 'Box', tokenPreview: null, tokenSet: true, url: 'https://box.example/' },
        {
          id: 'mini',
          kind: 'ssh',
          label: 'Mini',
          host: 'mini.local',
          port: 2222,
          tokenPreview: null,
          tokenSet: false,
          user: 'me'
        }
      ]
    })

    setSaved('alpha', false)
    setSaved('alpha', false, urlRemote)
    setSaved('alpha', false, otherRemote)
    setSaved('research', false, sshRemote)
    setSaved('alpha', false, directRemote)

    // Delete inactive URL remote profile by registry id.
    setConnection({ connectionId: 'local', mode: 'local', profile: 'alpha' } as never)
    dropTilesForProfile('alpha', { connectionId: 'box', profile: 'alpha' })
    expect(savedResumeLastSession('alpha')).toBe(false)
    expect(savedResumeLastSession('alpha', urlRemote)).toBeUndefined()
    expect(savedResumeLastSession('alpha', otherRemote)).toBe(false)

    // Delete inactive SSH remote profile using targetProfile.
    dropTilesForProfile('display-name', { connectionId: 'mini', profile: 'display-name', targetProfile: 'research' })
    expect(savedResumeLastSession('research', sshRemote)).toBeUndefined()
    expect(savedResumeLastSession('alpha')).toBe(false)

    // Unknown remote connection id must not wipe local or other remotes.
    dropTilesForProfile('alpha', { connectionId: 'removed-remote', profile: 'alpha' })
    expect(savedResumeLastSession('alpha')).toBe(false)
    expect(savedResumeLastSession('alpha', otherRemote)).toBe(false)

    // Ambient delete on an active id-less direct remote removes only that direct remote's entry.
    setConnection({ ...directRemote, profile: 'alpha' } as never)
    dropTilesForProfile('alpha')
    expect(savedResumeLastSession('alpha', directRemote)).toBeUndefined()
    expect(savedResumeLastSession('alpha')).toBe(false)
    expect(savedResumeLastSession('alpha', otherRemote)).toBe(false)
  })
})
