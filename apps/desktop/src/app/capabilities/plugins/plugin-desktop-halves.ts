import type { DesktopHalfPlan } from './plugin-packages'

/** The slice of Electron's `hermes:plugin:installDesktop` result this runner reads. */
export interface DesktopHalfInstallResult {
  ok: boolean
  error?: string
}

export type DesktopHalfInstaller = (payload: {
  identifier: string
  sha: string
  force: boolean
  repairPackage: string
  repairPreviousSha?: string
}) => Promise<DesktopHalfInstallResult>

export interface DesktopHalfRunRow {
  key: string
  name: string
  status: 'installed' | 'failed'
  error?: string
}

export interface DesktopHalfRunSummary {
  installed: number
  failed: number
  rows: DesktopHalfRunRow[]
}

/** Install each planned Desktop half, one clone at a time: every install publishes under the
 *  plugin root's writer lock and the page rescans the folders afterwards, so a parallel burst
 *  would only queue on that lock. A failure is recorded and the rest still run, so one dead
 *  repository cannot block the others. */
export async function installDesktopHalves(
  plans: readonly DesktopHalfPlan[],
  install: DesktopHalfInstaller
): Promise<DesktopHalfRunSummary> {
  const rows: DesktopHalfRunRow[] = []

  for (const plan of plans) {
    try {
      // A stale copy exists and must be replaced; a missing one must not clobber a folder that
      // appeared between the scan and the click (the installer refuses then, and that is honest).
      const result = await install({
        force: plan.state === 'stale',
        identifier: plan.identifier,
        repairPackage: plan.key,
        ...(plan.previousSha ? { repairPreviousSha: plan.previousSha } : {}),
        sha: plan.sha
      })

      rows.push(
        result.ok
          ? { key: plan.key, name: plan.name, status: 'installed' }
          : { error: result.error, key: plan.key, name: plan.name, status: 'failed' }
      )
    } catch (error) {
      rows.push({
        error: error instanceof Error ? error.message : String(error),
        key: plan.key,
        name: plan.name,
        status: 'failed'
      })
    }
  }

  return {
    failed: rows.filter(row => row.status === 'failed').length,
    installed: rows.filter(row => row.status === 'installed').length,
    rows
  }
}
