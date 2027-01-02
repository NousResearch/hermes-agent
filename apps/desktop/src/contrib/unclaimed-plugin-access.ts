/** Folder and page access that is saved under an id no installed plugin is known to have. Removing a plugin clears
 *  its own access by its id; when that id cannot be told, the user is shown what is left and decides. */

import { translateNow } from '@/i18n/runtime'
import { queryClient } from '@/lib/query-client'
import { notify, notifyError } from '@/store/notifications'
import { $previewScriptGrants, revokePreviewScript } from '@/store/plugin-preview-grants'

import { PLUGIN_FOLDER_GRANTS_KEY } from './plugin-files'
import { $pluginDecisions } from './plugins-store'
import { isDiskPluginInstalled, pluginIdsInUse } from './runtime-loader'

const COPY = 'skills.plugins.leftoverAccess'
const NOTICE = 'plugin-leftover-access'

/** The ids with saved access that no installed plugin is known to have, and what each may use: *earlierId*, and
 *  unless *onlyEarlier* every other one. A plugin whose module was never read is off by default or switched off, so
 *  its id has a saved choice if it ever had access. */
async function findUnclaimedAccess(
  earlierId?: string,
  onlyEarlier = false
): Promise<{ access: string[]; certain: boolean; ids: string[] }> {
  const { certain, ids: used } = await pluginIdsInUse()
  const pages = $previewScriptGrants.get()
  const others = onlyEarlier ? [] : [...Object.keys($pluginDecisions.get()), ...Object.keys(pages)]
  const candidates = new Set([...(earlierId ? [earlierId] : []), ...others])
  const ids: string[] = []
  const access: string[] = []

  for (const id of candidates) {
    if (used.has(id)) {
      continue
    }

    const folders = (await window.hermesDesktop?.pluginFiles?.grants(id)) ?? []
    const found = [...folders.map(folder => folder.path), ...(pages[id] ?? [])]

    if (found.length > 0) {
      ids.push(id)
      access.push(...found)
    }
  }

  return { access, certain, ids }
}

/** Clear the access of *ids*, except any that an installed plugin has by now, and none while a plugin folder scan
 *  does not end: an installed plugin could be missing from it. The outcome is a notice of its own:
 *  the one whose button was clicked is dismissed right after the click. */
async function clearAccess(ids: string[]): Promise<void> {
  const action = { label: translateNow(`${COPY}.clear`), onClick: () => void clearAccess(ids) }

  try {
    let cleared = false

    for (const id of ids) {
      const { complete, ids: used } = await pluginIdsInUse()

      if (complete && used.has(id)) {
        continue
      }

      if (!complete || !revokePreviewScript(id)) {
        throw new Error(translateNow(`${COPY}.clearFailed`))
      }

      await window.hermesDesktop?.pluginFiles?.revoke(id)
      cleared = true
    }

    if (cleared) {
      notify({ kind: 'success', message: translateNow(`${COPY}.cleared`) })
    }
  } catch (error) {
    notifyError(error, translateNow(`${COPY}.clearFailed`), { action })
  } finally {
    void queryClient.invalidateQueries({ queryKey: PLUGIN_FOLDER_GRANTS_KEY })
  }
}

/** After plugin *name* was removed from *file*: tell the user about access that no installed plugin is known to
 *  have, and clear it only when they ask. *earlierId*: what the file exported before it held this plugin.
 *  *onlyEarlier*: this plugin's own id was known, so only access under *earlierId* can be left. */
export async function offerUnclaimedAccess(
  file: string,
  name: string,
  earlierId?: string,
  onlyEarlier = false
): Promise<void> {
  if (isDiskPluginInstalled(file)) {
    return // Another profile still has it.
  }

  const { access, certain, ids } = await findUnclaimedAccess(earlierId, onlyEarlier)

  if (ids.length === 0) {
    return
  }

  const message = translateNow(`${COPY}.message`, name, ids.join(', '))

  notify({
    action: { label: translateNow(`${COPY}.clear`), onClick: () => void clearAccess(ids) },
    detail: access.join('\n'),
    detailOpen: true,
    id: NOTICE,
    kind: 'warning',
    message: certain ? message : `${message} ${translateNow(`${COPY}.uncertain`)}`,
    title: translateNow(`${COPY}.title`)
  })
}
