/**
 * The "update everything" flow's fan-out to the other saved machines.
 *
 * It follows Settings' Update all rule (`updateAllPlan`): each machine is asked for its version
 * right now, only the ones behind are updated (an up-to-date one is skipped), and one that could
 * not be checked is left as is, said with the confirm's own words. Each machine is dispatched as
 * soon as its own answer lands; a URL machine's row then follows it and any other outcome is its own
 * toast, so one dead box neither holds up
 * nor hides the others.
 */

import { isAgentToolsOnlyConnection } from '@hermes/shared'

import { blockedMachineNotice, machinePlanCopy, uncheckedMachineLine } from '@/app/settings/machine-version-copy'
import type { DesktopConnectionUpdateResult, DesktopRegistryConnection } from '@/global'
import { translateNow } from '@/i18n'
import { currentShellWording, resolveTranslations } from '@/i18n/registry'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { $connectionsRegistry, refreshConnectionsRegistry } from '@/store/connections'
import { isMachineUpdating } from '@/store/machine-update-progress'
import { startMachineUpdates, type UpdateAllBridge } from '@/store/machine-update-start'
import { blockedMachines, refreshMachineVersion, uncheckedMachines, updateAllPlan } from '@/store/machine-versions'
import { notify } from '@/store/notifications'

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

function notifyFanOutFailure(error: unknown): void {
  notify({
    kind: 'warning',
    title: translateNow('updates.everythingFanoutFailedTitle'),
    message: error instanceof Error ? error.message : String(error)
  })
}

/** Ask one machine (the user is waiting, so a cold one is dialed, once and bounded) and update it
 *  right away when it is behind. */
async function fanOutOne(
  connection: DesktopRegistryConnection,
  excludeIds: string[],
  updateAll: UpdateAllBridge
): Promise<void> {
  const version = await refreshMachineVersion(connection, { interactive: true })
  const plan = updateAllPlan([connection], { [connection.id]: version })

  const unchecked = uncheckedMachines(plan)
  const blocked = blockedMachines(plan)

  if (unchecked.length || blocked.length) {
    const locale = getRuntimeI18nLocale()
    const copy = machinePlanCopy(
      locale,
      currentShellWording() === 'redesign',
      resolveTranslations(locale).settings.connections
    )

    for (const machine of unchecked) {
      notify({ title: machine.connection.label, message: uncheckedMachineLine(machine.version, copy) })
    }

    for (const machine of blocked) {
      notify(blockedMachineNotice(machine, copy))
    }
  }

  if (plan.run.length === 0) {
    return
  }

  try {
    const announced = await startMachineUpdates([connection], updateAll, { excludeIds })

    announced.forEach(notifyFanOutResult)
  } catch (error) {
    notifyFanOutFailure(error)
  }
}

/** Update every saved machine outside `excludeIds` that is behind. */
export async function runEverythingFanOut(excludeIds: string[]): Promise<void> {
  const bridge = window.hermesDesktop?.connections
  const registry = $connectionsRegistry.get() ?? (await refreshConnectionsRegistry().catch(() => null))
  const remaining = (registry?.connections ?? []).filter(
    connection =>
      !excludeIds.includes(connection.id) &&
      !isAgentToolsOnlyConnection(connection) &&
      !isMachineUpdating(connection.id)
  )
  const updateAll = bridge?.updateAll

  if (!updateAll) {
    return
  }

  await Promise.all(remaining.map(connection => fanOutOne(connection, excludeIds, updateAll)))
}
