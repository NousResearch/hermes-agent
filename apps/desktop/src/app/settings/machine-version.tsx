import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { windowPrimaryRowId } from '@/app/gateway/hooks/cloud-primary'
import { Button } from '@/components/ui/button'
import type { DesktopConnectionUpdateResult, DesktopRegistryConnection } from '@/global'
import { type Translations, useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'
import { confirm } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import {
  $machineVersions,
  isCloudMachineRow,
  type MachineVersion,
  refreshMachineVersion
} from '@/store/machine-versions'
import { notify, notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { openUpdateOverlayFor } from '@/store/updates'

import { connectionTargetKey } from '../../../electron/connection-target'

import { type MachineVersionCopy, useMachineVersionCopy } from './machine-version-copy'
import { Pill } from './primitives'

/** "v1.0.3", "v1.0.3 · Updated by Hermes Cloud", or the honest checking/unknown state. */
export function machineVersionLine(version: MachineVersion | undefined, copy: MachineVersionCopy): string {
  if (!version || version.state === 'checking') {
    return copy.checking
  }

  if (version.state === 'unknown' || !version.current) {
    return copy.unknown
  }

  const line = copy.version(version.current)

  return version.cloud ? `${line} · ${copy.cloudManaged}` : line
}

/** The waiting update, naming both ends when the machine's backend names its target. */
export function machineUpdateBadge(version: MachineVersion | undefined, copy: MachineVersionCopy): null | string {
  if (version?.state !== 'known' || !version.behind) {
    return null
  }

  return version.current && version.target
    ? copy.updateAvailableMove(version.current, version.target)
    : copy.updateAvailable
}

/** current → target for a confirm row, or what Update all does with a machine that is not behind. */
export function machineUpdatePlanLine(version: MachineVersion | undefined, copy: MachineVersionCopy): string {
  if (version?.state !== 'known') {
    return copy.updateAllUnknown
  }

  if (version.cloud) {
    return copy.cloudManaged
  }

  if (!version.checked) {
    return version.current ? `${copy.version(version.current)} · ${copy.updateAllUnknown}` : copy.updateAllUnknown
  }

  if (!version.behind) {
    return version.current ? `${copy.upToDate} (${copy.version(version.current)})` : copy.upToDate
  }

  return version.current && version.target
    ? `${copy.version(version.current)} → ${copy.version(version.target)}`
    : copy.updateAvailable
}

export interface UpdateAllPlan {
  /** Every saved machine, with the version the dialog names for it. */
  rows: { connection: DesktopRegistryConnection; version: MachineVersion | undefined }[]
  /** The ones Update all updates: behind, and updatable from the app (never a Hermes Cloud one). */
  run: DesktopRegistryConnection[]
}

/** What Update all does to each saved machine, by the version each machine's backend reported. */
export function updateAllPlan(
  connections: readonly DesktopRegistryConnection[],
  versions: Readonly<Record<string, MachineVersion>>
): UpdateAllPlan {
  const rows = connections.map(connection => ({ connection, version: versions[connection.id] }))

  return {
    rows,
    run: rows.flatMap(({ connection, version }) =>
      version?.state === 'known' && version.behind && version.updatable && !isCloudMachineRow(connection)
        ? [connection]
        : []
    )
  }
}

/** Every update-all row as its own toast, so one dead machine does not hide the others. */
export function notifyMachineUpdateResults(
  results: readonly DesktopConnectionUpdateResult[],
  s: Translations['settings']['connections']
): void {
  for (const row of results) {
    if (row.ok) {
      notify({ title: row.label, message: row.detail || s.updateAllDone })
    } else if (row.skipped && row.reason === 'cloud-managed') {
      notify({ title: row.label, message: s.updateSkippedCloud })
    } else if (row.skipped && row.reason === 'target-changed') {
      notify({ kind: 'warning', title: row.label, message: s.updateSkippedTargetChanged })
    } else if (
      row.skipped &&
      (row.reason === 'darwin-drain-unsupported' || row.reason === 'remote-gateway-attached') &&
      row.detail
    ) {
      // A deliberate per-row skip (a macOS SSH remote whose running serve Desktop cannot safely
      // stop, or a remote whose own gateway Desktop attached to and never restarts).
      notify({ title: row.label, message: row.detail })
    } else {
      notifyError(new Error(row.error || row.detail || row.reason || row.label), s.updateAllFailed)
    }
  }
}

/** The saved row this window is on (its live connection, else its primary row). */
export function windowMachineId(): null | string {
  return $activeConnectionId.get() ?? windowPrimaryRowId($connectionsRegistry.get(), $primaryGatewayRoute.get())
}

/** The saved name of the machine this window is on, for copy that names it. */
export function useWindowMachineLabel(): null | string {
  const registry = useStore($connectionsRegistry)
  const route = useStore($primaryGatewayRoute)
  const active = useStore($activeConnectionId)
  const id = active ?? windowPrimaryRowId(registry, route)

  return registry?.connections.find(row => row.id === id)?.label ?? null
}

// A machine restarts after its update; ask it again once it has had time to come back.
const RECHECK_AFTER_UPDATE_MS = 45_000

/**
 * Update one machine. The window's own machine goes through the updates window, which already
 * shows that update's progress; any other machine goes through the fleet updater with only that
 * machine listed (the same per-connection path Update all takes), after the user confirms it.
 */
export async function updateMachine(
  row: DesktopRegistryConnection,
  version: MachineVersion | undefined,
  copy: MachineVersionCopy,
  s: Translations['settings']['connections'],
  cancelLabel: string
): Promise<void> {
  if (row.id === windowMachineId()) {
    openUpdateOverlayFor($connection.get()?.mode === 'remote' ? 'backend' : 'client')

    return
  }

  const bridge = window.hermesDesktop?.connections

  if (!bridge?.updateAll) {
    return
  }

  const confirmed = await confirm({
    cancelLabel,
    confirmLabel: copy.update,
    description: copy.confirmDesc,
    destructive: true,
    details: [{ label: row.label, value: machineUpdatePlanLine(version, copy) }],
    title: copy.confirmTitle(row.label)
  })

  if (!confirmed) {
    return
  }

  try {
    const { results } = await bridge.updateAll({ onlyTargets: [{ id: row.id, target: connectionTargetKey(row) }] })

    notifyMachineUpdateResults(results, s)
  } catch (error) {
    notifyError(error, copy.failed)
  }

  globalThis.setTimeout(() => void refreshMachineVersion(row, { force: true }), RECHECK_AFTER_UPDATE_MS)
}

/** A row's waiting update: its badge and, when the app may update that machine, its Update action. */
export function MachineUpdateAction({ row }: { row: DesktopRegistryConnection }) {
  const { t } = useI18n()
  const copy = useMachineVersionCopy()
  const version = useStore($machineVersions)[row.id]
  const [busy, setBusy] = useState(false)
  const badge = machineUpdateBadge(version, copy)

  if (!badge || version?.state !== 'known') {
    return null
  }

  const run = async () => {
    setBusy(true)

    try {
      await updateMachine(row, version, copy, t.settings.connections, t.common.cancel)
    } finally {
      setBusy(false)
    }
  }

  return (
    <span className="flex items-center gap-2" data-slot="machine-update">
      <Pill tone="warn">{badge}</Pill>
      {version.updatable && (
        <Button disabled={busy} onClick={() => void run()} size="sm" variant="outline">
          {busy ? <Loader2 className="animate-spin" /> : null}
          {busy ? copy.updating : copy.update}
        </Button>
      )}
    </span>
  )
}
