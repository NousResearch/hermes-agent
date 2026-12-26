import fs from 'node:fs'
import path from 'node:path'

/** The latest pm/venv/plugin-operation receipt — the machine-readable
 *  surface every medium reads (CLI: `hermes pm status`). Returned as one
 *  parsed JSON object: { kind, outcome, venv_rebuild, plugin_bisect,
 *  plugin_checks, ... } or null when no operation has run yet. The file
 *  lives at <HERMES_HOME>/logs/update_receipts/latest.json — written by
 *  pm syncs (bisect disables, failed rebuilds), plugin update checks,
 *  and (embedded) updates. */
export function readLatestSyncReceipt(hermesHome: string): Record<string, unknown> | null {
  const receiptPath = path.join(hermesHome, 'logs', 'update_receipts', 'latest.json')

  try {
    const text = fs.readFileSync(receiptPath, 'utf8')
    // tolerate a BOM (hermes writes plain, but editors touch configs)
    const stripped = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text

    return JSON.parse(stripped)
  } catch {
    return null
  }
}
