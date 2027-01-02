import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { browserPageBasePath } from './browser-settings'
import { queryClient } from './query-client'
import { readKey, writeKey } from './storage'

// Browser gateways can share an origin. Use the serving path and the selected
// connection, never the foreground connection, machine label or browsing profile.
export function marketSkipKey(connectionId: string, profile: string) {
  return `hermes.desktop.marketSkips.v1:${JSON.stringify([browserPageBasePath(), connectionId, profile])}`
}

// A previous copy can still have cached setup reads from other browsing profiles
// or releases. Forget those alongside its decisions before exposing a new owner.
function clearMarketCache(connectionId: string, profile: string, client = queryClient) {
  client.removeQueries({ queryKey: ['market-decisions', marketSkipKey(connectionId, profile)] })
  client.removeQueries({ queryKey: ['market-setup', connectionId, profile] })
}

export function dropMarketSkips(connectionId: string, profile: string, client = queryClient) {
  writeKey(marketSkipKey(connectionId, profile), null)
  clearMarketCache(connectionId, profile, client)
}

export function migrateMarketSkips(from: string, to: string, connectionId: string = LOCAL_CONNECTION_ID) {
  const previous = marketSkipKey(connectionId, from)
  const next = marketSkipKey(connectionId, to)
  // Absence also replaces any skips left behind under the destination name.
  writeKey(next, readKey(previous))
  dropMarketSkips(connectionId, from)
  clearMarketCache(connectionId, to)
}
