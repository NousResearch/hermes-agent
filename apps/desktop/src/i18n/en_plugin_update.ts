import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const enPluginUpdate: PluginUpdateTranslations = {
  capabilitiesTitle: 'Host capabilities',
  pinInspectionFailed: (pin, reason) => `Could not inspect commit ${pin}: ${reason}`,
  pinInspectionMismatch: pin => `Commit ${pin} has not been inspected. Retry the review before installing.`,
  folderAccess: {
    title: 'Folder access',
    hint: (name: string) =>
      `${name} can read and change files in these folders, except what each one keeps out below. Revoking takes effect at once.`,
    revoke: 'Revoke',
    revokeLabel: (path: string) => `Revoke access to ${path}`,
    revoked: (name: string, path: string) => `${name} can no longer use ${path}.`,
    revokeFailed: (name: string) => `Could not revoke folder access for ${name}`,
    excludedLabel: 'Kept out:',
    excludedReasonSensitive: 'keys or credentials',
    excludedReasonProtected: 'file access restricted',
    excludedMore: (count: number) => `and ${count} more`,
    excludedNone: 'No excluded paths found in this scan.',
    excludedTruncated: 'Only part of this folder was checked; the same rules still apply to everything in it.',
    excludedLoadFailed: 'Could not check what this folder keeps out.',
    enforcementScope: (name: string) =>
      `These limits apply when ${name} opens files through its folder access. The plugin's own code is not sandboxed and is not held to them.`,
    pickerTitle: (name: string) => `Choose a folder for ${name}`,
    pickerButton: 'Allow access',
    refusedProtected: (name: string) =>
      `${name} cannot use that folder: it holds Hermes settings, keys or plugin data. Choose a folder that does not contain them.`,
    loadFailed: (name: string) => `Could not load the folders shared with ${name}.`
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
  updateScanTitle: (name: string) => `Security scan flagged ${name}`,
  updateScanBody: (name: string, count: number) =>
    `The update to ${name} got a caution verdict (${count} ${count === 1 ? 'finding' : 'findings'}). Every update is scanned. Apply it only if you trust the source:`,
  updateScanMore: (count: number) => `+ ${count} more`,
  updateScanConfirm: 'Update anyway',
  updateScanBlocked: (name: string) =>
    `The security scan blocked the update to ${name} (dangerous verdict). It cannot be overridden.`,
  updatedGit: (name: string) => `${name} updated to the latest commit.`
}
