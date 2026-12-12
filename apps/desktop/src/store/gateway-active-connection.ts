import type { HermesConnection } from '@/global'
import { gatewayState } from '@/store/gateway-registry-state'
import { setConnection } from '@/store/session'

// The active-connection descriptor the registry publishes to the window
// (config.onActiveConnectionChanged: $connection + Electron's recorded route).
const g = gatewayState()

// Electron records the last published descriptor as the window's route (New
// Window opens it), so showing the primary again must publish the primary's
// own descriptor -- every door and eviction fallback lands in applyActive.
// Only after another descriptor replaced it: primary -> primary is no churn.
export function republishPrimaryConnection(): void {
  const connection = g.foreignDescriptorPublished ? g.config?.primaryConnection?.() : null

  if (connection) {
    publishActiveConnection(connection, false)
  }
}

export function publishActiveConnection(connection: HermesConnection, foreign = true): void {
  g.foreignDescriptorPublished = foreign

  if (g.config?.onActiveConnectionChanged) {
    g.config.onActiveConnectionChanged(connection)
  } else {
    setConnection(connection)
  }
}
