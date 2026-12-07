import { type SettingsOwner, settingsOwnerElsewhere } from '@/app/settings/profile-scope'
import { revokeGrantsIfUninstalled } from '@/contrib/plugin-files'
import type { PluginRecord } from '@/contrib/plugins-store'
import { discoverRuntimePlugins, uninstallDiskPlugin } from '@/contrib/runtime-loader'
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

/** Copy any changed unified desktop halves into the app root FIRST, then
 *  rescan the root — a concurrent scan would read the pre-copy state. The app's desktop halves
 *  come from the gateway this window talks to, so an agent page owned by another machine only
 *  reloads its own list; one on this window's gateway refreshes the halves too. */
export async function rescanAll(requestGateway: GatewayRequest, scope: null | string, owner: SettingsOwner | undefined) {
  if (!isCurrentAgentPluginRequest(requestGateway)) {
    return
  }

  if (settingsOwnerElsewhere(owner)) {
    await loadAgentPlugins(requestGateway, scope)

    return
  }

  await window.hermesDesktop?.reconcileDesktopPlugins?.().catch(() => undefined)
  await discoverRuntimePlugins()
  await loadAgentPlugins(requestGateway, scope)
}

/** Uninstall an agent plugin from one profile after the user confirms. The rescan prunes the
 *  app-level desktop half whose source package just went away; its folder grants go with it, and
 *  only then (another profile may still install the package). */
export async function runAgentPluginUninstall(
  request: GatewayRequest,
  row: Pick<AgentPluginRow, 'name'>,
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

  if (
    !(await removeAgentPlugin(request, row.name, p.uninstallFailed(row.name), scope)) ||
    !isCurrentAgentPluginRequest(request)
  ) {
    return false
  }

  notify({ kind: 'success', message: p.uninstalled(row.name) })
  void rescanAll(request, scope, owner)
    .then(() => desktop && revokeGrantsIfUninstalled(desktop.id))
    .catch(error => notifyError(error, p.folderAccess.revokeFailed(row.name)))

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

  const result = await uninstallDiskPlugin(
    record.id,
    isBrowserHostedDesktop() ? ({ name }) => removeDesktopPluginHalf(request, { name, profile: scope }) : undefined
  )

  if (result.ok) {
    notify({ kind: 'success', message: p.uninstalledDesktop(record.name) })
  } else {
    notifyError(result.error, p.uninstallFailed(record.name))
  }

  return result.ok
}
