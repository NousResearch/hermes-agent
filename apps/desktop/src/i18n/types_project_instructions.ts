// The project instructions dialog's copy shape; `Translations.sidebar.projects.instructions`.
export interface ProjectInstructionsTranslations {
  menu: string
  title: string
  description: string
  loading: string
  loadFailed: string
  conflict: string
  primary: string
  missingFolder: string
  noRules: string
  status: {
    loaded: string
    truncated: string
    flagged: string
    shadowed: string
    blocked: string
    empty: string
    unreadable: string
    skipped: string
    suppressed: string
  }
  tokens: (count: number) => string
  fileLabel: (name: string) => string
  editHint: string
  editPlaceholder: string
  notCreated: string
  saved: string
  saveFailed: string
  stale: string
  reload: string
  linked: string
  managed: string
}
