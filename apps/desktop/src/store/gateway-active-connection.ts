import type { HermesConnection } from '@/global'
import { gatewayState } from '@/store/gateway-registry-state'
import { setComposerSelectionOwner, setConnection } from '@/store/session'

// The active-connection descriptor the registry publishes to the window
// (config.onActiveConnectionChanged: $connection + Electron's recorded route).
const g = gatewayState()

// Electron records the last published descriptor as the window's route (New
// Window opens it), so showing the primary again must publish the primary's
// own descriptor -- every door and eviction fallback lands in applyActive.
// Only after another descriptor replaced it: primary -> primary is no churn.
export function republishPrimaryConnection(registryOwner?: string, profile?: string): void {
  const connection = g.foreignDescriptorPublished ? g.config?.primaryConnection?.() : null

  if (connection) {
    publishActiveConnection(connection, false)
  }

  if (registryOwner && profile) {
    setComposerSelectionOwner(registryOwner, profile)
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

// A route riding the shared primary publishes its own descriptor. A failed
// remote probe still rides (#96493) but resolves none: fall back to the
// primary's own, never leave the previous agent's as the window's route.
export function publishRider(connection: HermesConnection | null): void {
  if (connection) {
    publishActiveConnection(connection)
  } else {
    republishPrimaryConnection()
  }
}
