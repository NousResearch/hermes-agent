/**
 * The one way an update of saved machines starts, whichever button asked: a machine's Update,
 * Update all, or the updates window's "update everything". A URL machine is followed from the
 * moment it is asked (`machine-update-progress.ts`), so its own row tells how it goes; an SSH
 * machine and this device still answer once, when they are through.
 */

import type { DesktopConnectionUpdateResult, DesktopRegistryConnection } from '@/global'
import { isLive } from '@/lib/machine-update-rules'
import {
  $machineUpdateRuns,
  adoptMachineUpdate,
  beginMachineUpdate,
  dropMachineUpdate,
  failMachineUpdate,
  followMachineUpdate
} from '@/store/machine-update-progress'
import { recheckAfterUpdate } from '@/store/machine-versions'

import { connectionTargetKey } from '../../electron/connection-target'

export type UpdateAllBridge = NonNullable<NonNullable<NonNullable<Window['hermesDesktop']>['connections']>['updateAll']>

export interface StartMachineUpdatesOptions {
  /** Machines the caller updates another way. */
  excludeIds?: string[]
}

type Ask = (rows: readonly DesktopRegistryConnection[]) => Promise<DesktopConnectionUpdateResult[]>

async function startFollowed(row: DesktopRegistryConnection, ask: Ask): Promise<DesktopConnectionUpdateResult[]> {
  const runId = beginMachineUpdate(row)

  try {
    const result = (await ask([row])).find(({ connectionId }) => connectionId === row.id)

    if (!result) {
      dropMachineUpdate(runId)
    } else if (result.ok) {
      followMachineUpdate(runId, { actionId: result.actionId ?? null })
    } else if (result.reason === 'target-changed') {
      dropMachineUpdate(runId)

      return [result]
    } else if (result.skipped) {
      failMachineUpdate(runId, 'refused', result.detail || result.reason || '')
    } else {
      await adoptMachineUpdate(runId, result.error ?? '')
    }
  } catch (error) {
    await adoptMachineUpdate(runId, error instanceof Error ? error.message : String(error))
  }

  return []
}

async function startOthers(rows: readonly DesktopRegistryConnection[], ask: Ask) {
  if (rows.length === 0) {
    return []
  }

  try {
    return await ask(rows)
  } finally {
    recheckAfterUpdate(rows)
  }
}

/** Start updates of machines the user confirmed. Resolves to the results no row will show, for the
 *  caller to announce. Each row rides with the endpoint it led to when it was confirmed. */
export async function startMachineUpdates(
  rows: readonly DesktopRegistryConnection[],
  updateAll: UpdateAllBridge,
  { excludeIds }: StartMachineUpdatesOptions = {}
): Promise<DesktopConnectionUpdateResult[]> {
  const ask: Ask = async asked => {
    const { results } = await updateAll({
      ...(excludeIds ? { excludeIds } : {}),
      onlyTargets: asked.map(row => ({ id: row.id, target: connectionTargetKey(row) }))
    })

    return results
  }

  const underWay = (row: DesktopRegistryConnection) => {
    const run = $machineUpdateRuns.get()[row.id]

    return run !== undefined && isLive(run)
  }

  // Asked one by one: a machine that takes its time to answer must not hold up the others' rows.
  const followed = rows.filter(row => row.kind === 'remote' && !underWay(row)).map(row => startFollowed(row, ask))

  const remote = await Promise.all([
    startOthers(
      rows.filter(row => row.kind !== 'remote' && row.kind !== 'local'),
      ask
    ),
    ...followed
  ])

  // Last: this device's update relaunches the app.
  const local = await startOthers(
    rows.filter(row => row.kind === 'local'),
    ask
  )

  return [...remote.flat(), ...local]
}
