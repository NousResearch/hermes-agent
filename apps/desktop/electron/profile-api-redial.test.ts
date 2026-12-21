import { expect, test } from 'vitest'

import { normalizeRemoteBaseUrl, type ProfileRouteOptions } from './connection-config'
import type { ResolvedConnectionDescriptor } from './connection-registry'
import type { DesktopRemoteRoute } from './desktop-remote-route'
import { backupSource, checkTransferBackend } from './profile-api-redial'
import { TransferDestinationMismatch } from './transfer-destination'

const remote = (url: string) => ({ authMode: 'token', kind: 'remote', source: 'profile', url }) as DesktopRemoteRoute

test('a backup inherited through the primary is pinned to the primary’s route, not the profile’s own', () => {
  const primary = { route: remote('https://one.example') }
  // `work` has no entry of its own: profile routing sends its backup through the remote primary.
  const resolve = (profile: null | string) => (profile ? null : primary.route)
  const inherited = (): ProfileRouteOptions => ({
    ownEntry: false,
    primaryProfile: 'default',
    primaryRemoteActive: true
  })
  const confirmed = backupSource('work', inherited, resolve)

  expect(confirmed).not.toBe('local')
  primary.route = remote('https://two.example')
  expect(backupSource('work', inherited, resolve)).not.toBe(confirmed)
  // A stored local entry keeps `work` on this computer's own backend.
  expect(backupSource('work', () => ({ ...inherited(), ownEntry: true }), resolve)).toBe('local')
})

test('each fetch is checked against the backend descriptor it actually uses', () => {
  const pin = backupSource(
    'work',
    () => ({ primaryProfile: 'default', primaryRemoteActive: true }),
    () => remote('https://one.example')
  )
  const at = (baseUrl: string) =>
    ({ baseUrl: normalizeRemoteBaseUrl(baseUrl), mode: 'remote', remoteKind: 'url' }) as ResolvedConnectionDescriptor

  expect(() => checkTransferBackend(pin, at('https://one.example'))).not.toThrow()
  expect(() => checkTransferBackend(pin, at('https://two.example'))).toThrow(TransferDestinationMismatch)
  expect(() => checkTransferBackend(pin, { mode: 'local' } as ResolvedConnectionDescriptor)).toThrow(
    TransferDestinationMismatch
  )
  expect(() => checkTransferBackend(undefined, at('https://two.example'))).not.toThrow()
})
