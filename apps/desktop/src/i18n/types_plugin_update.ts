/** Plugins tab copy for the folders a plugin may use (`ctx.files`): the app's
 *  picker, the per-plugin grant list and its Revoke action. */
export interface PluginFolderAccessTranslations {
  title: string
  hint: (name: string) => string
  revoke: string
  revokeLabel: (path: string) => string
  revoked: (name: string, path: string) => string
  revokeFailed: (name: string) => string
  pickerTitle: (name: string) => string
  pickerButton: string
  refusedProtected: (name: string) => string
  loadFailed: (name: string) => string
}

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override,
 *  plus the plugin's folder access. */
export interface PluginUpdateTranslations {
  capabilitiesTitle: string
  pinInspectionFailed: (pin: string, reason: string) => string
  pinInspectionMismatch: (pin: string) => string
  folderAccess: PluginFolderAccessTranslations
  updateToPin: (sha: string) => string
  updateFailed: (name: string) => string
  updated: (name: string) => string
  updateConsentTitle: (name: string) => string
  updateConsentBody: (name: string, sha: string) => string
  updateConsentConfirm: string
  updateScanTitle: (name: string) => string
  updateScanBody: (name: string, count: number) => string
  updateScanMore: (count: number) => string
  updateScanConfirm: string
  updateScanBlocked: (name: string) => string
  updatedGit: (name: string) => string
}

/** Copy for the Plugins tab's "Update all" action and its auto-update switch (`plugins.auto_apply`). */
export interface PluginUpdateAllTranslations {
  updateAll: string
  updatingAll: string
  updateAllTip: string
  updateAllDone: (updated: number, review: number, failed: number) => string
  updateAllNone: string
  updateAllFailed: string
  checkForUpdates: string
  checkingForUpdates: string
  updatesAvailable: (count: number) => string
  checkFailed: string
  /** The backend predates `plugins.manage check`. */
  checkUnsupported: string
  autoUpdate: string
  autoUpdateTip: (hours: number) => string
  autoUpdateFailed: string
}

/** Copy for an agent whose installed package differs from the app's one copy of its desktop half. */
export interface DesktopHalfMismatchTranslations {
  /** "work has v2.0.0 · the app is running v1.0.0" */
  desktopHalfMismatch: (agent: string, agentVersion: string, appVersion: string) => string
  /** The explicit action that makes the app run the agent's copy. */
  useDesktopHalfInApp: (version: string) => string
  desktopHalfInApp: (name: string, version: string) => string
  desktopHalfAdoptFailed: (name: string) => string
  /** The app kept its copy because the package's new desktop half was refused. */
  desktopHalfRefused: (name: string, reason: string) => string
}

/** Plugins a plugin requires (``requires_plugins``): the approval before enabling it, and the warning
 *  before turning off or uninstalling a plugin others require. */
export interface PluginPrerequisitesTranslations {
  prerequisitesTitle: (name: string) => string
  prerequisitesBody: (name: string, profileHome: string) => string
  prerequisiteEnable: (key: string, requiredBy: string) => string
  prerequisiteInstall: (key: string, pin: string, requiredBy: string) => string
  prerequisiteSource: (source: string) => string
  prerequisiteAdds: (adds: string) => string
  prerequisitesOptional: (ids: string) => string
  prerequisitesConfirm: string
  prerequisitesLeftOff: (name: string) => string
  dependentsTitle: (name: string, verb: 'disable' | 'remove') => string
  dependentsBody: (name: string, dependents: string) => string
  dependentsDisableConfirm: string
  dependentsRemoveConfirm: string
}
