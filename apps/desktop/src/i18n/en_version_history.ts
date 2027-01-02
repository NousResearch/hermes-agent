import type { VersionHistoryTranslations } from './types_version_history'

export const enVersionHistory: VersionHistoryTranslations = {
  title: 'Version history',
  previewFile: 'Preview file',
  loading: 'Loading versions',
  loadFailed: reason => `Could not load the versions: ${reason}`,
  retry: 'Try again',
  emptyTitle: 'No saved versions yet',
  emptyBody: 'Hermes saves a version before it changes a file. None of them include this file yet.',
  disabledTitle: 'Checkpoints are off',
  disabledBody: 'Turn on Checkpoints in Settings → Safety, and Hermes saves a version before it changes a file.',
  openSettings: 'Open Checkpoints settings',
  unsupportedTitle: 'Version history is not available here',
  unsupportedBody: 'This conversation runs on an older Hermes. Update it to see and restore file versions.',
  noSessionTitle: 'Open the conversation first',
  noSessionBody: 'Open a conversation in the same project folder to see its saved versions.',
  sandboxTitle: 'No versions for this folder',
  sandboxBody:
    'This conversation works in a container or over SSH. Hermes keeps versions only for folders on the computer it runs on.',
  current: 'Current',
  beforeEdit: 'Before a file edit',
  beforeCommand: command => `Before running: ${command}`,
  beforeRestore: 'Before a restore',
  changes: 'Changes',
  changesHint: 'What restoring changes: green lines come back, red lines go away.',
  same: 'Same as the file now.',
  unavailable: 'This version cannot be previewed.',
  restore: 'Restore this version',
  restoring: 'Restoring…',
  confirmTitle: name => `Restore ${name}?`,
  confirmBody: when =>
    `The file goes back to the version from ${when}. Its current contents are replaced. Other files and this conversation stay as they are.`,
  restored: when => `Restored the version from ${when}.`,
  conflict:
    'Nothing was restored, because the file changed after you opened this comparison. The comparison is up to date now: check it, then restore again.',
  restoreFailed: reason => `The file was not restored. ${reason}`,
  unsaved: 'This file has unsaved edits in its preview. Save or cancel them before you restore a version.',
  saveCopy: 'Save a copy',
  copySaved: when => `Saved a copy of the version from ${when}.`,
  copyFailed: reason => `The copy was not saved. ${reason}`
}
