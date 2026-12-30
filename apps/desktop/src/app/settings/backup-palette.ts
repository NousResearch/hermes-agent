import type { Translations } from '@/i18n'
import { servedByHermesCloud } from '@/lib/hermes-cloud-host'
import { Archive, CloudUpload, type IconComponent } from '@/lib/icons'

export const BACKUP_SETTINGS_HREF = '/settings?tab=backup'

/** The query param naming the cloud agent to preselect in the transfer list. */
export const CLOUD_AGENT_PARAM = 'cloudAgent'

/** `?section=transfer` lands on the Transfer to Hermes Cloud section (its machine step), not the top. */
export const BACKUP_SECTION_PARAM = 'section'
export const TRANSFER_SECTION = 'transfer'
export const TRANSFER_SECTION_ID = 'backup-transfer-to-cloud'
export const TRANSFER_SETTINGS_HREF = `${BACKUP_SETTINGS_HREF}&${BACKUP_SECTION_PARAM}=${TRANSFER_SECTION}`

/** The old `/move-to-cloud?agent=<name>` route (the portal's `hermes://open/move-to-cloud` link)
 *  → Settings ▸ Backup & Transfer, keeping the agent it names. */
export function backupSettingsHrefForLegacy(search: string): string {
  const agent = (new URLSearchParams(search).get('agent') ?? '').trim()

  return agent ? `${BACKUP_SETTINGS_HREF}&${new URLSearchParams({ [CLOUD_AGENT_PARAM]: agent })}` : BACKUP_SETTINGS_HREF
}

export interface BackupPaletteEntry {
  aliases: string[]
  context: string
  icon: IconComponent
  id: string
  keywords: string[]
  label: string
}

/** The ⌘K rows that open Settings ▸ Backup & Transfer: one per task. A Webapp Hermes Cloud serves
 *  is a cloud-hosted copy, so it gets the Backup entry only and the transfer words stay out. */
export function backupPaletteEntries(t: Translations): BackupPaletteEntry[] {
  const copy = t.settings.backup
  const context = t.settings.nav[servedByHermesCloud() ? 'backupOnly' : 'backup']

  return [
    {
      aliases: ['backup', 'backup & transfer', 'export backup'],
      context,
      icon: Archive,
      id: 'backup-agent',
      keywords: ['backup', 'export', 'save', 'download', 'settings'],
      label: copy.backupCommand
    },
    ...(servedByHermesCloud()
      ? []
      : [
          {
            aliases: ['transfer', 'transfer to cloud', 'migrate', 'migrate to cloud', 'move to cloud'],
            context,
            icon: CloudUpload,
            id: 'transfer-to-cloud',
            keywords: ['move', 'cloud', 'hermes cloud', 'upload', 'transfer', 'replace', 'settings'],
            label: copy.transferCommand
          }
        ])
  ]
}
