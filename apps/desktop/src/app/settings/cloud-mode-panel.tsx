import { type ReactNode, useMemo } from 'react'

import type { DesktopRegistryConnection } from '@/global'

import type { CloudMachinesSnapshot } from '../../../electron/cloud-machines-types'

import { useCloudMachinesCopy } from './cloud-machines-copy'
import { CloudMachinesSection, type CloudUseMachine, UseMachineAction } from './cloud-machines-panel'
import { cloudConnectionOrigins, cloudMachinesBridge, isSelfMachine, useCloudMachines } from './cloud-machines-state'
import { ListRow } from './primitives'
import { SettingsCard } from './settings-card'

interface CloudModePanelProps extends CloudUseMachine {
  /** A pending browser re-sign-in for a saved row (native Desktop), shown above the list. */
  pending?: ReactNode
  savedConnections: DesktopRegistryConnection[]
}

const normalizedUrl = (url: null | string | undefined) => (url ?? '').trim().replace(/\/+$/, '').toLowerCase()

/** Saved `cloud` rows the account list does not already show: hand-saved ones, never "This device". */
export function handSavedCloudRows(
  saved: DesktopRegistryConnection[],
  snapshot: CloudMachinesSnapshot | null
): DesktopRegistryConnection[] {
  if (!snapshot) {
    return saved
  }

  const origins = cloudConnectionOrigins(snapshot)
  const listedUrls = new Set<string>()

  for (const { machines } of snapshot.accounts) {
    for (const machine of machines) {
      if (isSelfMachine(machine, snapshot) || machine.connectionId) {
        listedUrls.add(normalizedUrl(machine.dashboardUrl))
      }
    }
  }

  return saved.filter(row => !origins.has(row.id) && !listedUrls.has(normalizedUrl(row.url)))
}

/**
 * The Machines page's Hermes Cloud view, one implementation for native Desktop and the Webapp:
 * Saved Cloud machines (rows saved by hand), then every Nous account the gateway holds with its
 * machines (status, Use machine, Start, This device, Create machine), then Add another account,
 * or a single Sign in to Hermes Cloud row with no account yet.
 */
export function CloudModePanel({
  activeConnectionId,
  connectingId,
  onUse,
  pending,
  savedConnections
}: CloudModePanelProps) {
  const copy = useCloudMachinesCopy()
  const bridge = cloudMachinesBridge()
  const machines = useCloudMachines(bridge)
  const snapshot = machines.load.state === 'ready' ? machines.load.snapshot : null
  const handSaved = useMemo(() => handSavedCloudRows(savedConnections, snapshot), [savedConnections, snapshot])
  const use: CloudUseMachine = { activeConnectionId, connectingId, onUse }

  return (
    <div className="grid gap-4" data-slot="cloud-mode-panel">
      {pending}
      {handSaved.length > 0 && (
        <SettingsCard classicClassName="mt-5 grid gap-1" className="portal-connection-panel">
          <div className="grid gap-1">
            <div className="text-[length:var(--conversation-caption-font-size)] font-medium text-(--ui-text-secondary)">
              {copy.page.savedTitle}
            </div>
            <p className="mb-2 text-xs text-muted-foreground">{copy.page.savedDesc}</p>
            {handSaved.map(connection => (
              <div data-slot="saved-cloud-gateway" key={connection.id}>
                <ListRow
                  action={<UseMachineAction connectionId={connection.id} url={connection.url} use={use} />}
                  description={connection.url}
                  title={connection.label}
                />
              </div>
            ))}
          </div>
        </SettingsCard>
      )}
      {bridge && (
        <CloudMachinesSection
          bridge={bridge}
          load={machines.load}
          publish={machines.publish}
          retry={machines.retry}
          use={use}
        />
      )}
    </div>
  )
}
