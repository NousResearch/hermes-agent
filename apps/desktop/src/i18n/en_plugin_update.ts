import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const enPluginUpdate: PluginUpdateTranslations = {
  capabilitiesTitle: 'Host capabilities',
  pinInspectionFailed: (pin, reason) => `Could not inspect commit ${pin}: ${reason}`,
  pinInspectionMismatch: pin => `Commit ${pin} has not been inspected. Retry the review before installing.`,
  folderAccess: {
    title: 'Folder access',
    hint: (name: string) => `${name} can read and change files in these folders. Revoking takes effect at once.`,
    revoke: 'Revoke',
    revokeLabel: (path: string) => `Revoke access to ${path}`,
    revoked: (name: string, path: string) => `${name} can no longer use ${path}.`,
    revokeFailed: (name: string) => `Could not revoke folder access for ${name}`,
    pickerTitle: (name: string) => `Choose a folder for ${name}`,
    pickerButton: 'Allow access',
    refusedProtected: (name: string) =>
      `${name} cannot use that folder: it holds Hermes settings, keys or plugin data. Choose a folder that does not contain them.`,
    loadFailed: (name: string) => `Could not load the folders shared with ${name}.`
  },
  leftoverAccess: {
    title: 'Saved access is still there',
    message: (name: string, ids: string) =>
      `${name} was removed, but folder or page access is still saved for: ${ids}. No installed plugin is known to use it.`,
    uncertain: 'It may belong to another plugin.',
    clear: 'Clear access',
    cleared: 'Saved access cleared.',
    clearFailed: 'Could not clear the saved access'
  },
  updateToPin: (sha: string) => `Update to ${sha}`,
  updateFailed: (name: string) => `Could not update ${name}`,
  updateDesktopHalfFailed: (name: string, reason: string) =>
    `${name} was updated in Hermes, but its page in this app was not: ${reason}`,
  updated: (name: string) => `${name} updated to the current catalog pin. Restart the gateway to apply.`,
  updateConsentTitle: (name: string) => `${name} asks for more`,
  updateConsentBody: (name: string, sha: string) =>
    `The new catalog pin of ${name} (${sha}) adds surfaces the installed version does not have. Apply it only if you trust them:`,
  updateConsentConfirm: 'Apply update',
  updateReviewBody: (name: string, sha: string) =>
    `The update of ${name} (${sha}) needs your approval. Apply it only if you trust the plugin.`,
  updateReviewPackages: (packages: string) => `Installs Python packages: ${packages}`,
  updateReviewPackaging: 'Installs Python packages declared in its pyproject.toml',
  updateReviewTurnsOn: (name: string) => `Turns ${name} on. It is not enabled now.`,
  updateReviewChanged: 'The update changed after you reviewed it, so nothing was installed.',
  updateScanTitle: (name: string) => `Security scan flagged ${name}`,
  updateScanBody: (name: string, count: number) =>
    `The update to ${name} got a caution verdict (${count} ${count === 1 ? 'finding' : 'findings'}). Every update is scanned. Apply it only if you trust the source:`,
  updateScanMore: (count: number) => `+ ${count} more`,
  updateScanConfirm: 'Update anyway',
  updateScanBlocked: (name: string) =>
    `The security scan blocked the update to ${name} (dangerous verdict). It cannot be overridden.`,
  updatedGit: (name: string) => `${name} updated to the latest commit.`
}
