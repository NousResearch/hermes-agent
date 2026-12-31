/** A file's saved versions: compare one with the file on disk, then restore it (`preview.versionHistory`). */
export interface VersionHistoryTranslations {
  title: string
  previewFile: string
  loading: string
  loadFailed: (reason: string) => string
  retry: string
  emptyTitle: string
  emptyBody: string
  disabledTitle: string
  disabledBody: string
  openSettings: string
  unsupportedTitle: string
  unsupportedBody: string
  noSessionTitle: string
  noSessionBody: string
  sandboxTitle: string
  sandboxBody: string
  current: string
  beforeEdit: string
  beforeCommand: (command: string) => string
  beforeRestore: string
  changes: string
  changesHint: string
  same: string
  unavailable: string
  restore: string
  restoring: string
  confirmTitle: (name: string) => string
  confirmBody: (when: string) => string
  restored: (when: string) => string
  conflict: string
  restoreFailed: (reason: string) => string
  unsaved: string
  saveCopy: string
  copySaved: (when: string) => string
  copyFailed: (reason: string) => string
}
