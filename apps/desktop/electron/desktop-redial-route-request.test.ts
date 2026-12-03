import { expect, test } from 'vitest'

import { resolveProfileBackendRoute } from './connection-config'

// B2-15: an unscopable mutating REST call keeps its pooled backend only while the routing decision
// sees the request; the stale-ticket redial (ensure + forget) must resolve that same route, or the
// retry lands on the shared primary home (wrong-profile write) and forget clears the primary.
test('the REST redial route resolves to pool for unscopable mutating requests and primary otherwise', () => {
  const opts = { primaryProfile: 'default', globalRemote: false, profileRemoteOverride: false, isolatedBackend: false }
  const write = { ...opts, requestMethod: 'POST', requestPath: '/api/not-a-real-route/destroy' }
  expect(resolveProfileBackendRoute('work', write).backend).toBe('pool')
  expect(resolveProfileBackendRoute('work', opts).backend).toBe('primary')
})
