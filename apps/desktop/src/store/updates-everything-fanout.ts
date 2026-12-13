/**
 * The "update everything" flow's fan-out to the other saved machines.
 *
 * It follows Settings' Update all rule (`updateAllPlan`): each machine is asked for its version
 * right now, only the ones behind are updated (an up-to-date one is skipped), and one that could
 * not be checked is left as is, said with the confirm's own words. Each machine's outcome lands as
 * its own toast, so one dead box does not hide the others.
 */

import { machineVersionCopy } from '@/app/settings/machine-version-copy'
import type { DesktopConnectionUpdateResult, DesktopRegistryConnection } from '@/global'
import { translateNow } from '@/i18n'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { $connectionsRegistry, refreshConnectionsRegistry } from '@/store/connections'
import { $machineVersions, refreshMachineVersion, type UpdateAllPlan, updateAllPlan } from '@/store/machine-versions'
import { notify } from '@/store/notifications'

import { connectionTargetKey } from '../../electron/connection-target'

async function fanOutPlan(connections: readonly DesktopRegistryConnection[]): Promise<UpdateAllPlan> {
  await Promise.all(connections.map(connection => refreshMachineVersion(connection)))
  const plan = updateAllPlan(connections, $machineVersions.get())
  const copy = machineVersionCopy(getRuntimeI18nLocale())

  for (const { connection, version } of plan.rows) {
    if (version?.state !== 'known' || (!version.checked && !version.cloud)) {
      notify({ title: connection.label, message: copy.updateAllUnknown })
    }
  }

  return plan
}

function notifyFanOutResult(row: DesktopConnectionUpdateResult): void {
  if (row.ok) {
    notify({ title: row.label, message: row.detail || translateNow('updates.everythingDispatched') })
  } else if (row.skipped) {
    notify({ title: row.label, message: row.detail || row.reason || translateNow('updates.everythingSkipped') })
  } else {
    notify({
      kind: 'warning',
      title: row.label,
      message: row.error || row.detail || translateNow('updates.everythingRowFailed')
    })
  }
}

/** Update every saved machine outside `excludeIds` that is behind. */
export async function runEverythingFanOut(excludeIds: string[]): Promise<void> {
  const bridge = window.hermesDesktop?.connections
  const registry = $connectionsRegistry.get() ?? (await refreshConnectionsRegistry().catch(() => null))
  const remaining = (registry?.connections ?? []).filter(connection => !excludeIds.includes(connection.id))

  if (!bridge?.updateAll || remaining.length === 0) {
    return
  }

  const plan = await fanOutPlan(remaining)

  if (plan.run.length === 0) {
    return
  }

  try {
    const { results } = await bridge.updateAll({
      excludeIds,
      onlyTargets: plan.run.map(connection => ({ id: connection.id, target: connectionTargetKey(connection) }))
    })

    results.forEach(notifyFanOutResult)
  } catch (error) {
    notify({
      kind: 'warning',
      title: translateNow('updates.everythingFanoutFailedTitle'),
      message: error instanceof Error ? error.message : String(error)
    })
  }
}
