import { expect, it } from 'vitest'

import { rosterSourceStatus } from './roster-source-status'

it('does not report stale cached profiles as a reachable or signed-in gateway', () => {
  expect(rosterSourceStatus({ profiles: ['default'], error: 'OAuth expired', needsSignIn: true })).toEqual({
    reachable: false,
    error: 'OAuth expired',
    needsSignIn: true
  })
  expect(rosterSourceStatus({ profiles: ['default'], error: 'timed out' }).reachable).toBe(false)
  expect(rosterSourceStatus({ profiles: ['default'] }).reachable).toBe(true)
})

// A Cloud machine whose pass this Nous login is refused stays available in the sidebar (never
// "Offline"); a hand-added remote needing its own sign-in still reads unreachable.
it('keeps a Cloud machine waiting on a Nous sign-in available, not a remote needing one', () => {
  const refused = { profiles: ['default'], error: '409: cloud_signin_required', needsSignIn: true }

  expect(rosterSourceStatus({ ...refused, kind: 'cloud' }).reachable).toBe(true)
  expect(rosterSourceStatus({ ...refused, kind: 'remote' }).reachable).toBe(false)
})
