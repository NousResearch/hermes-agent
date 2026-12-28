import { type ReactNode, useCallback, useMemo, useState } from 'react'

import { LightPortalConnect } from '@/components/remote-setup/light-portal-connect'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import type { DesktopRegistryConnection } from '@/global'
import { hostHas } from '@/lib/host-capabilities'
import { Loader2 } from '@/lib/icons'
import { notifyError } from '@/store/notifications'

import { cloudMachineLink, type CloudMachinesSnapshot } from '../../../electron/cloud-machines-types'

import { useCloudMachinesCopy } from './cloud-machines-copy'
import {
  type CloudDisconnectTarget,
  CloudMachinesSection,
  type CloudUseMachine,
  UseMachineAction
} from './cloud-machines-panel'
import {
  cloudConnectionOrigins,
  cloudMachinesBridge,
  isSelfMachine,
  normalizedUrl,
  useCloudMachines,
  withOwnConnectionIds
} from './cloud-machines-state'
import { disconnectSavedConnection } from './disconnect-connection'
import { ListRow } from './primitives'
import { SettingsCard } from './settings-card'

interface CloudModePanelProps extends CloudUseMachine {
  /** A pending browser re-sign-in for a saved row (native Desktop), shown above the list. */
  pending?: ReactNode
  /** This window's registry: Use machine selects only rows of it. */
  connections: DesktopRegistryConnection[]
}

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
 * Saved Cloud machines (rows saved by hand), then this Hermes's own Nous account with its machines
 * (status, Use machine, Start, This device), or how to sign in with no account yet.
 */
export function CloudModePanel({ activeConnectionId, connectingId, connections, onUse, pending }: CloudModePanelProps) {
  const copy = useCloudMachinesCopy()
  const bridge = cloudMachinesBridge()
  const machines = useCloudMachines(bridge)
  const [disconnectTarget, setDisconnectTarget] = useState<CloudDisconnectTarget | null>(null)
  const [disconnectingId, setDisconnectingId] = useState<null | string>(null)
  const canRemove = Boolean(window.hermesDesktop?.connections?.remove)
  const light = hostHas('gatewayManagement') && window.hermesDesktop?.remoteOnlyBackend

  const load = useMemo(
    () =>
      machines.load.state === 'ready'
        ? { ...machines.load, snapshot: withOwnConnectionIds(machines.load.snapshot, connections) }
        : machines.load,
    [machines.load, connections]
  )

  const snapshot = load.state === 'ready' ? load.snapshot : null

  const handSaved = useMemo(
    () =>
      handSavedCloudRows(
        connections.filter(connection => connection.kind === 'cloud'),
        snapshot
      ),
    [connections, snapshot]
  )

  const confirmDisconnect = useCallback(async () => {
    if (!disconnectTarget) {
      return
    }

    const target = disconnectTarget
    setDisconnectingId(target.connectionId)

    try {
      await disconnectSavedConnection(target.connectionId, { activeConnectionId })

      if (bridge) {
        try {
          await bridge.snapshot()
        } catch {
          // Connection is already removed; next snapshot poll refreshes the view.
        }
      }
    } catch (err) {
      notifyError(err, copy.disconnectFailed)
    } finally {
      setDisconnectingId(null)
      setDisconnectTarget(null)
    }
  }, [activeConnectionId, bridge, copy.disconnectFailed, disconnectTarget])

  const canDisconnectDiscovered = canRemove && Boolean(snapshot?.canDisconnect)
  const returnsToLocal = !light && activeConnectionId === disconnectTarget?.connectionId

  const use: CloudUseMachine = {
    activeConnectionId,
    connectingId,
    disconnectingId,
    onDisconnect: canDisconnectDiscovered ? setDisconnectTarget : undefined,
    onUse
  }

  return (
    <div className="grid gap-4" data-slot="cloud-mode-panel">
      {pending}
      {light && !pending && <LightPortalConnect />}
      {handSaved.length > 0 && (
        <SettingsCard classicClassName="mt-5 grid gap-1" className="portal-connection-panel">
          <div className="grid gap-1">
            <div className="text-[length:var(--conversation-caption-font-size)] font-medium text-(--ui-text-secondary)">
              {copy.page.savedTitle}
            </div>
            <p className="mb-2 text-xs text-muted-foreground">{copy.page.savedDesc}</p>
            {handSaved.map(connection => {
              const linked = Boolean(cloudMachineLink(connection))
              // Light removes saved links through native registry IPC; it has no local Cloud snapshot.
              const canDisconnectRow = linked && !light ? canDisconnectDiscovered : canRemove

              return (
                <div data-slot="saved-cloud-gateway" key={connection.id}>
                  <ListRow
                    action={
                      <div className="flex flex-wrap items-center justify-end gap-2">
                        <UseMachineAction connectionId={connection.id} url={connection.url} use={use} />
                        {canDisconnectRow && (
                          <Button
                            disabled={connectingId !== null || disconnectingId !== null}
                            onClick={() =>
                              setDisconnectTarget({
                                connectionId: connection.id,
                                handSaved: !linked,
                                label: connection.label
                              })
                            }
                            size="sm"
                            variant="outline"
                          >
                            {disconnectingId === connection.id ? <Loader2 className="animate-spin" /> : null}
                            {copy.disconnect}
                          </Button>
                        )}
                      </div>
                    }
                    description={connection.url}
                    title={connection.label}
                  />
                </div>
              )
            })}
          </div>
        </SettingsCard>
      )}
      {bridge && (
        <CloudMachinesSection bridge={bridge} load={load} publish={machines.publish} retry={machines.retry} use={use} />
      )}
      <ConfirmDialog
        confirmLabel={copy.disconnect}
        description={
          disconnectTarget
            ? disconnectTarget.handSaved
              ? copy.disconnectHandSavedDesc(disconnectTarget.label, returnsToLocal)
              : copy.disconnectConfirmDesc(disconnectTarget.label, returnsToLocal)
            : ''
        }
        destructive
        onClose={() => setDisconnectTarget(null)}
        onConfirm={confirmDisconnect}
        open={disconnectTarget !== null}
        title={copy.disconnectConfirmTitle}
      />
    </div>
  )
}
