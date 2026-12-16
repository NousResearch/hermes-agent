/** The pm receipt shape (pm/receipt.py schema 1) — one machine-readable
 *  surface for venv rebuilds, plugin bisects, and update checks. Fields
 *  are optional-typed: older/newer receipts may lack sections; readers
 *  must degrade gracefully (the derive-* module does). */
export interface DesktopSyncReceipt {
  schema?: number
  kind?: string
  outcome?: string
  exit_code?: number
  started_at?: string
  finished_at?: string
  steps?: Array<{ name: string; ok: boolean; detail?: string; at?: string }>
  venv_rebuild?: { ok: boolean; reason?: string } | null
  pm_sync_outcome?: string
  pm_steps?: DesktopSyncReceipt['steps']
  pm_venv_rebuild?: DesktopSyncReceipt['venv_rebuild']
  pm_plugin_bisect?: DesktopSyncReceipt['plugin_bisect']
  plugin_bisect?: Array<{ plugin: string; action: string; reason: string }>
  plugin_checks?: Array<{
    name: string
    class?: string
    current?: string | null
    latest?: string | null
    update_available?: boolean | null
    needs_fixing?: string | null
    reason?: string
  }>
  feature_list?: string[] | null
}
