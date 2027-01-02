import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { SettingsOwner } from '@/app/settings/profile-scope'
import { revokeGrantsIfUninstalled } from '@/contrib/plugin-files'
import type { PluginRecord } from '@/contrib/plugins-store'
import {
  discoverRuntimePlugins,
  earlierPluginId,
  removablePluginGrantId,
  unidentifiedPluginFile,
  uninstallDiskPlugin
} from '@/contrib/runtime-loader'
import { offerUnclaimedAccess } from '@/contrib/unclaimed-plugin-access'
import type { Translations } from '@/i18n/types'
import { isBrowserHostedDesktop } from '@/lib/platform'
import {
  type AgentPluginRow,
  type GatewayRequest,
  isCurrentAgentPluginRequest,
  loadAgentPlugins,
  removeAgentPlugin,
  removeDesktopPluginHalf
} from '@/store/agent-plugins'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'

type PluginsCopy = Translations['skills']['plugins']

/** Only what lives under the profile's plugins dir ("user", or "git" when it was cloned there) can
 *  be uninstalled: bundled plugins are refused by the backend and entrypoint (pip-installed) ones go
 *  with their package. */
export const removableAgentPlugin = (agent: Pick<AgentPluginRow, 'source'>) =>
  agent.source === 'user' || agent.source === 'git'

/** The app's desktop halves are copied from THIS machine's plugins folder (Electron reconciles its own
 *  home; a browser-hosted tab's host is its local connection), so only a change to an agent here can
 *  have changed them. No owner = the page is not pinned to an agent: the window's own machine. */
const ownerOnThisMachine = (owner: SettingsOwner | undefined) =>
  !owner?.connectionId || owner.connectionId === LOCAL_CONNECTION_ID

/** After a plugin change: copy any changed unified desktop halves into the app root FIRST, then
 *  rescan the root (a concurrent scan would read the pre-copy state), then reload the list. The
 *  halves are refreshed even when the user has since opened another agent's page, because the change
 *  already happened; only the list reload is skipped then, so it cannot paint over the newer page. */
export async function rescanAll(
  requestGateway: GatewayRequest,
  scope: null | string,
  owner: SettingsOwner | undefined
) {
  if (ownerOnThisMachine(owner)) {
    await window.hermesDesktop?.reconcileDesktopPlugins?.().catch(() => undefined)
    await discoverRuntimePlugins()
  }

  if (isCurrentAgentPluginRequest(requestGateway)) {
    await loadAgentPlugins(requestGateway, scope)
  }
}

/** What removing row *rowId* can leave access behind for. Read while the row is still there. Returns how to say
 *  so once it is gone: for a plugin whose id cannot be told, and for the id its file exported earlier. */
function leftoverAccessOf(rowId: string, name: string, p: PluginsCopy): () => Promise<void> {
  const unidentified = unidentifiedPluginFile(rowId)
  const earlier = earlierPluginId(rowId)
  const file = unidentified ?? earlier?.file

  return async () => {
    if (file) {
      await offerUnclaimedAccess(file, name, earlier?.id, !unidentified).catch(error =>
        notifyError(error, p.folderAccess.loadFailed(name), { durationMs: 0 })
      )
    }
  }
}

/** Uninstall an agent plugin from one profile after the user confirms. The rescan prunes the
 *  app-level desktop half whose source package just went away; its folder grants go with it, and
 *  only then (another profile may still install the package). */
export async function runAgentPluginUninstall(
  request: GatewayRequest,
  row: Pick<AgentPluginRow, 'key' | 'name'>,
  desktop: null | Pick<PluginRecord, 'id'>,
  target: { owner: SettingsOwner | undefined; scope: null | string; scopeLabel: string },
  p: PluginsCopy
): Promise<boolean> {
  const { owner, scope, scopeLabel } = target
  const ok = await confirm({
    confirmLabel: p.uninstall,
    description: p.uninstallConfirmBody(row.name, scopeLabel),
    destructive: true,
    title: p.uninstallConfirmTitle(row.name)
  })

  if (!ok) {
    return false
  }

  // Read while its row is still there: the row can be named after the folder, the grants never are.
  const grants = desktop ? removablePluginGrantId(desktop.id) : null
  const offerLeftoverAccess = desktop ? leftoverAccessOf(desktop.id, row.name, p) : undefined

  // The row's canonical key names THIS plugin; two installs can share a manifest name.
  if (!(await removeAgentPlugin(request, row.key ?? row.name, p.uninstallFailed(row.name), scope))) {
    return false
  }

  notify({ kind: 'success', message: p.uninstalled(row.name) })
  void rescanAll(request, scope, owner)
    .then(() => (grants === null ? false : revokeGrantsIfUninstalled(grants)))
    .catch(error => notifyError(error, p.folderAccess.revokeFailed(row.name), { durationMs: 0 }))
    .then(offerLeftoverAccess)

  return true
}

/** Uninstall an app-wide desktop plugin after the user confirms. A browser-hosted tab has no
 *  Electron to delete the folder: the host that serves it does. */
export async function runDesktopPluginUninstall(
  request: GatewayRequest,
  record: Pick<PluginRecord, 'id' | 'name'>,
  scope: null | string,
  p: PluginsCopy
): Promise<boolean> {
  const ok = await confirm({
    confirmLabel: p.uninstall,
    description: p.uninstallDesktopConfirmBody(record.name),
    destructive: true,
    title: p.uninstallConfirmTitle(record.name)
  })

  if (!ok) {
    return false
  }

  // Read while its row is still there.
  const offerLeftoverAccess = leftoverAccessOf(record.id, record.name, p)

  const result = await uninstallDiskPlugin(
    record.id,
    isBrowserHostedDesktop() ? ({ name }) => removeDesktopPluginHalf(request, { name, profile: scope }) : undefined
  )

  if (result.ok) {
    notify({ kind: 'success', message: p.uninstalledDesktop(record.name) })
    void offerLeftoverAccess()
  } else {
    notifyError(result.error, p.uninstallFailed(record.name))
  }

  return result.ok
}
