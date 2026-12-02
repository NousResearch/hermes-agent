import type { PluginsManageResult } from '@hermes/shared'

import { $pluginRecords } from '@/contrib/plugins-store'
import { discoverRuntimePlugins } from '@/contrib/runtime-loader'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $connection } from '@/store/session'

export function desktopBackendKey(): string | undefined {
  const connection = $connection.get()

  return connection?.connectionId || connection?.remoteIdentity || connection?.remoteHost || connection?.baseUrl
}

type Provenance = Pick<PluginsManageResult, 'has_desktop_half' | 'installed_repo' | 'installed_subdir' | 'installed_sha'>

/** Only the update reply can identify the newly installed tree. */
export async function refreshUpdatedDesktopHalf(
  provenance: Provenance,
  remote: boolean,
  fallbackHalf?: boolean,
  catalogName?: string,
  name?: string,
  overrideLinked = false
): Promise<boolean> {
  if (isBrowserHostedDesktop()) {return true}

  if (!remote) {
    if (!name || (provenance.has_desktop_half !== true && fallbackHalf !== true)) {return true}
    const claim = window.hermesDesktop?.claimDesktopHalf

    if (!claim) {return false}

    try {
      const report = await claim({ name, owner: 'local' })

      if (report.refused.some(entry => entry.name === name) || report.conflicts.some(entry => entry.name === name)) {return false}
      await discoverRuntimePlugins()

      return Object.values($pluginRecords.get()).some(record =>
        record.packageName === name && record.packageOwner?.kind === 'local' &&
        (record.status === 'loaded' || record.status === 'disabled') && !record.error
      )
    } catch {
      return false
    }
  }

  if (provenance.has_desktop_half === false) {
    // A removed half leaves the old app-level copy behind; do not call that fully updated.
    return fallbackHalf !== true
  }

  if (provenance.has_desktop_half == null && fallbackHalf === false) {
    return true
  }

  const { installed_repo: repo, installed_subdir: subdir, installed_sha: sha } = provenance
  const install = window.hermesDesktop?.installDesktopPlugin

  if (!repo || !sha || !/^[0-9a-f]{40}$/i.test(sha) || !install) {
    return false
  }

  try {
    const backend = desktopBackendKey()

    if (!backend) {return false}
    const result = await install({ identifier: subdir ? `${repo}#${subdir}` : repo, force: true, sha, catalogName, backend, ...(overrideLinked ? { overrideLinked: true } : {}) })

    if (!result.ok) {
      return false
    }

    await discoverRuntimePlugins()

    return Boolean(result.pluginName && Object.values($pluginRecords.get()).some(record =>
      record.packageName === result.pluginName &&
      (record.status === 'loaded' || record.status === 'disabled') &&
      (!record.packageOwner || (record.packageOwner.kind === 'remote' && record.packageOwner.backend === backend)) &&
      !record.error && record.packageOrigin?.sha?.toLowerCase() === sha.toLowerCase()
    ))
  } catch {
    return false
  }
}
