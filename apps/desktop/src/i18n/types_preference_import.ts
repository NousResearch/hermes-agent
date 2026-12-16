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
  /** Badge for a fact already awaiting approval (not saved yet). */
  kindPending: string
  kindRepeated: string
  /** The awaiting-approval write a pending duplicate matches. */
  pendingAs: (entry: string) => string
  /** Badge for a line that another line of the same paste contradicts (nothing saved is involved). */
  kindInPaste: string
  /** The other pasted line an in-paste conflict disagrees with. */
  inPasteAs: (entry: string) => string
  /** Under an in-paste conflict: tick at most one of the disagreeing lines, or none. */
  inPasteHint: string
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
  /** A save refused (409) because its preview is no longer current. */
  stalePreview: string
  /** The target machine's backend predates the import (no route, or no preview token). */
  unsupported: string
  /** The connection (machine) or embedded agent changed while a preview was open or being read. */
  machineChanged: string
  /** A save refused (409) because two picked lines give one subject different values. */
  conflictingPicks: string
}
