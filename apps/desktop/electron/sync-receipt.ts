import fs from 'node:fs'
import path from 'node:path'

type Receipt = Record<string, unknown> | null

/** The latest pm/venv/plugin-operation receipt — the machine-readable
 *  surface every medium reads (CLI: `hermes pm status`). Returned as one
 *  parsed JSON object: { kind, outcome, venv_rebuild, plugin_bisect,
 *  plugin_checks, ... } or null when no operation has run yet. The file
 *  lives at <HERMES_HOME>/logs/update_receipts/latest.json — written by
 *  pm syncs (bisect disables, failed rebuilds), plugin update checks,
 *  and (embedded) updates. */
export function createSyncReceiptReader(home: string) {
  const file = path.join(home, 'logs', 'update_receipts', 'latest.json')
  let pending: Promise<Receipt> | undefined

  async function read(): Promise<Receipt> {
    try {
      const text = await fs.promises.readFile(file, 'utf8')
      return JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
    } catch {
      return null
    } finally {
      // Share concurrent opens, but never retain a result across updates.
      pending = undefined
    }
  }

  return () => (pending ??= read())
}
