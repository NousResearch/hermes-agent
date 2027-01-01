import { useStore } from '@nanostores/react'
import { useCallback, useState } from 'react'

import { windowPrimaryRowId } from '@/app/gateway/hooks/cloud-primary'
import { Button } from '@/components/ui/button'
import type { DesktopConnectionUpdateResult, DesktopRegistryConnection } from '@/global'
import { type Translations, useI18n } from '@/i18n'
import { sortConnectionsForDisplay } from '@/lib/connection-display'
import { Loader2 } from '@/lib/icons'
import { confirm } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import {
  $machineVersions,
  blockedMachines,
  type MachineVersion,
  recheckAfterUpdate,
  refreshMachineVersion,
  refreshMachineVersions,
  uncheckedMachines,
  updateAllPlan,
  type UpdateAllPlan
} from '@/store/machine-versions'
import { notify, notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import { $updateStatus, confirmRunningWork, openUpdateOverlayFor, startActiveUpdate } from '@/store/updates'

import { connectionTargetKey } from '../../../electron/connection-target'

import {
  blockedMachineNotice,
  machinePlanCopy,
  type MachinePlanCopy,
  type MachineVersionCopy,
  uncheckedMachineLine,
  useMachineVersionCopy
} from './machine-version-copy'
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
  // Hermes Cloud replaces its machines' images itself: nothing waits on the user there.
  if (version?.state !== 'known' || !version.behind || version.cloud) {
    return null
  }

  return version.current && version.target
    ? copy.updateAvailableMove(version.current, version.target)
    : copy.updateAvailable
}

/** current → target for a confirm row, or what Update all does with a machine that is not behind. */
export function machineUpdatePlanLine(version: MachineVersion | undefined, copy: MachinePlanCopy): string {
  if (version?.state !== 'known') {
    return copy.updateAllUnknown
  }

  if (version.cloud) {
    return copy.cloudManaged
  }

  if (!version.checked) {
    const line = uncheckedMachineLine(version, copy)

    return version.current ? `${copy.version(version.current)} · ${line}` : line
  }

  if (!version.behind) {
    return version.current ? `${copy.upToDate} (${copy.version(version.current)})` : copy.upToDate
  }

  if (version.blocker) {
    return copy.updateOnRemote
  }

  // Left out of Update all, so it keeps the version it has.
  if (version.failedStart && version.current) {
    return copy.version(version.current)
  }

  return version.current && version.target
    ? `${copy.version(version.current)} → ${copy.version(version.target)}`
    : copy.updateAvailable
}

/** Update all found nothing to run: say so only when every machine answered and none is behind;
 *  otherwise name each one it could not check (it may well be behind) or cannot update from here. */
export function notifyNothingToUpdate(plan: UpdateAllPlan, copy: MachinePlanCopy, title: string): void {
  const unchecked = uncheckedMachines(plan)
  const blocked = blockedMachines(plan)
  const failed = plan.rows.filter(({ version }) => version?.state === 'known' && version.behind && version.failedStart)

  if (unchecked.length === 0 && blocked.length === 0 && failed.length === 0) {
    notify({ title, message: copy.updateAllNothing })
  }

  for (const { connection } of failed) {
    notify({ title: connection.label, message: copy.updateAvailable })
  }

  for (const { connection, version } of unchecked) {
    notify({ title: connection.label, message: uncheckedMachineLine(version, copy) })
  }

  for (const machine of blocked) {
    notify(blockedMachineNotice(machine, copy))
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
    } else if (row.skipped && row.reason === 'active-work') {
      notify({ title: row.label, message: s.updateSkippedRunningWork })
      confirmRunningWork(row.activeWork ?? [], row.canStopActiveWork)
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

/** The saved row this window is on, kept current as the window moves. */
export function useWindowMachineId(): null | string {
  const registry = useStore($connectionsRegistry)
  const route = useStore($primaryGatewayRoute)
  const active = useStore($activeConnectionId)

  return active ?? windowPrimaryRowId(registry, route)
}

/** The saved name of the machine this window is on, for copy that names it. */
export function useWindowMachineLabel(): null | string {
  const registry = useStore($connectionsRegistry)
  const id = useWindowMachineId()

  return registry?.connections.find(row => row.id === id)?.label ?? null
}

/**
 * Update one machine. This device is the desktop app and its agent, so once the app's updater
 * answers for it its update is the app's own (one update brings both current, from whichever
 * machine the window is on). The window's own machine otherwise goes through the updates window,
 * which already shows that update's progress; any other machine goes through the fleet updater
 * with only that machine listed (the same per-connection path Update all takes), after the user
 * confirms it.
 */
export async function updateMachine(
  row: DesktopRegistryConnection,
  version: MachineVersion | undefined,
  copy: MachineVersionCopy,
  s: Translations['settings']['connections'],
  cancelLabel: string
): Promise<void> {
  if (version?.state === 'known' && version.viaApp) {
    startActiveUpdate('client')

    return
  }

  if (row.id === windowMachineId()) {
    openUpdateOverlayFor($connection.get()?.mode === 'remote' ? 'backend' : 'client')

    return
  }

  const bridge = window.hermesDesktop?.connections

  if (!bridge?.updateAll) {
    return
  }

  // The confirm names what the machine says now (asked even when no socket holds it open).
  const fresh = await refreshMachineVersion(row, { interactive: true })

  // A cold machine's refusal is known only once that ask connected to it.
  if (fresh.state === 'known' && fresh.blocker) {
    notify({ message: copy.updateOnRemote, title: row.label })

    return
  }

  const confirmed = await confirm({
    cancelLabel,
    confirmLabel: copy.update,
    description: copy.confirmDesc,
    destructive: true,
    details: [{ label: row.label, value: machineUpdatePlanLine(fresh.state === 'known' ? fresh : version, copy) }],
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

  recheckAfterUpdate([row])
}

/**
 * Update all: ask every machine for its version right before the confirm draws, then update only
 * the ones behind (Hermes Cloud updates its own); each result lands as its own toast so one dead
 * box doesn't hide the others. The plan the dialog names is the plan Electron runs: each listed id
 * rides with the endpoint it led to when the dialog drew, so a machine added meanwhile is not in it
 * and a listed id pointed elsewhere meanwhile is refused. Settings ▸ Machines and About & Updates
 * share it.
 */
export function useUpdateAllMachines(connections: readonly DesktopRegistryConnection[]) {
  const { locale, t } = useI18n()
  const s = t.settings.connections
  const versionCopy = useMachineVersionCopy()
  const redesign = usePortalShell()
  const [busy, setBusy] = useState(false)
  const updateAll = window.hermesDesktop?.connections?.updateAll

  const run = useCallback(async () => {
    if (!updateAll) {
      return
    }

    setBusy(true)
    // The plan reads these answers, not the shared cache a newer background probe may own.
    const answers = await refreshMachineVersions({ interactive: true }).finally(() => setBusy(false))
    // The confirm names the machines in the order both lists show them.
    const plan = updateAllPlan(sortConnectionsForDisplay(connections), answers)
    const planCopy = machinePlanCopy(locale, redesign, s)

    if (plan.run.length === 0) {
      notifyNothingToUpdate(plan, planCopy, s.updateAll)

      return
    }

    const confirmed = await confirm({
      cancelLabel: t.common.cancel,
      confirmLabel: redesign ? versionCopy.updateAllConfirm(plan.run.length) : s.updateAll,
      description: redesign ? versionCopy.updateAllDesc : s.updateAllConfirmDesc,
      destructive: true,
      details: plan.rows.map(({ connection, version }) => ({
        label: connection.label,
        value: machineUpdatePlanLine(version, planCopy)
      })),
      title: redesign ? versionCopy.updateAllTitle : s.updateAllConfirmTitle
    })

    if (!confirmed) {
      return
    }

    setBusy(true)

    try {
      const { results } = await updateAll({
        onlyTargets: plan.run.map(connection => ({ id: connection.id, target: connectionTargetKey(connection) }))
      })

      notifyMachineUpdateResults(results, s)
      recheckAfterUpdate(plan.run)
    } catch (error) {
      notifyError(error, s.updateAllFailed)
    } finally {
      setBusy(false)
    }
  }, [connections, locale, redesign, s, t.common.cancel, updateAll, versionCopy])

  return { available: Boolean(updateAll) && connections.length > 1, busy, run }
}

/** A row's waiting update: its badge and, when the app may update that machine, its Update action. */
export function MachineUpdateAction({ row }: { row: DesktopRegistryConnection }) {
  const { t } = useI18n()
  const copy = useMachineVersionCopy()
  const version = useStore($machineVersions)[row.id]
  const [busy, setBusy] = useState(false)
  const badge = machineUpdateBadge(version, copy)
  // The window's own machine updates through its own gateway, which the SSH updater's refusal is not about.
  const thisWindow = useWindowMachineId() === row.id
  // This device's update is the app's: a release already staged in the background installs on restart.
  const staged = Boolean(useStore($updateStatus)?.preparedVersion) && version?.state === 'known' && version.viaApp

  if (!badge || version?.state !== 'known') {
    return null
  }

  const blocked = Boolean(version.blocker) && !thisWindow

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
      {blocked && (
        <span className="text-xs text-(--ui-text-tertiary)" data-slot="machine-update-hint">
          {copy.updateOnRemote}
        </span>
      )}
      {version.updatable && !blocked && (
        <Button disabled={busy} onClick={() => void run()} size="sm" variant="outline">
          {busy ? <Loader2 className="animate-spin" /> : null}
          {busy ? copy.updating : staged ? t.updates.restartToUpdate : copy.update}
        </Button>
      )}
    </span>
  )
}
