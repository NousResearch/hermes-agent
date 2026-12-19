/** Keeping a generated page as a personal app (`artifactPreview.keepApp`) and the Library's Apps tab. */
export interface KeptAppsCopy {
  keep: string
  keepTip: string
  update: string
  updateTip: (revision: number) => string
  dialogTitle: string
  dialogUpdateTitle: string
  dialogDescription: string
  nameLabel: string
  upkeepLabel: string
  staticLabel: string
  staticHint: string
  statefulLabel: string
  statefulHint: string
  networkLabel: string
  networkHint: string
  /** What "internet off" does not stop; shown wherever the off state is chosen or shown. */
  offlineLimit: string
  costNote: string
  sourceNote: string
  confirm: string
  confirmUpdate: string
  keeping: string
  kept: string
  keptMessage: (title: string, path: string) => string
  failed: string
  tab: string
  search: string
  emptyTitle: string
  emptyDescription: string
  upkeep: { static: string; stateful: string }
  networkOn: string
  networkOff: string
  revision: (revision: number) => string
  updated: string
  sourcePath: string
  copySourcePath: string
  remove: string
  removeTitle: (title: string) => string
  removeDescription: string
  listFailed: string
  loadFailed: string
  saveFailed: string
}
