// Settings > Memory & Context > Persistent memory: "Import from another assistant" — copy an export
// prompt into another assistant, paste its answer, preview and pick facts for one agent's USER.md;
// `Translations.settings.preferenceImport`.
export interface PreferenceImportTranslations {
  rowTitle: string
  rowDesc: string
  open: string
  title: string
  description: string
  promptLabel: string
  /** The message the user pastes into the other assistant. Keep the "- " bullet instruction. */
  exportPrompt: string
  copyPrompt: string
  targetLabel: string
  targetHint: string
  pasteLabel: string
  pastePlaceholder: string
  untrustedNote: string
  preview: string
  previewing: string
  back: string
  cancel: string
  close: string
  previewTitle: (agent: string) => string
  nothingFound: string
  userProfileOff: string
  usage: (used: number, limit: number) => string
  kind: {
    new: string
    duplicate: string
    conflict: string
    action: string
    refused: string
  }
  savedAs: (entry: string) => string
  actionHint: string
  refusedReason: {
    unsafe: string
    too_long: string
  }
  conflictKeep: string
  conflictReplace: string
  conflictBoth: string
  save: (count: number) => string
  saving: string
  savedTitle: string
  saved: (added: number, replaced: number, agent: string) => string
  skippedDuplicates: (count: number) => string
  newChatsNote: string
  stagedTitle: string
  staged: (agent: string) => string
  failedTitle: string
  previewFailed: string
}
