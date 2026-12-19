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
  /** Host-rendered approved buttons and read-only snapshots of a kept app. */
  actions: KeptAppActionsCopy
  /** Host-rendered buttons that file one GitHub issue per confirmation (owner only). */
  issues: KeptAppIssuesCopy
}

export interface KeptAppIssuesCopy {
  bind: string
  bindTitle: string
  bindDescription: (host: string, agent: string) => string
  bindConfirm: string
  labelField: string
  repoField: string
  composeDescription: (repo: string, app: string) => string
  titleField: string
  bodyField: string
  titleRequired: string
  review: string
  previewTitle: string
  previewEffect: (repo: string, host: string, agent: string) => string
  emptyBody: string
  fileConfirm: string
  filed: (repo: string, number: number) => string
  unknown: (repo: string) => string
  receipts: string
  receiptsTitle: string
  receiptsDescription: string
  close: string
  noButtons: string
  buttonLine: (label: string, repo: string, host: string, status: string) => string
  revoke: string
  revokeTitle: (label: string) => string
  revokeDescription: (label: string, repo: string) => string
  noReceipts: string
  receiptLine: (title: string, repo: string, result: string, when: string) => string
  statusUnknown: string
}

export interface KeptAppActionsCopy {
  approve: string
  approveTitle: string
  approveDescription: string
  labelField: string
  targetField: string
  approveConfirm: string
  runEffect: (target: string, app: string, agent: string) => string
  valueField: string
  valueRequired: string
  runConfirm: string
  proposed: (target: string) => string
  snapshot: string
  snapshotTitle: string
  snapshotDescription: string
  snapshotPanel: (source: string, agent: string, when: string, entries: number) => string
  snapshotSave: string
  /** Toast title: the page's latest change did not save, so no snapshot was taken. */
  snapshotUnsaved: string
  snapshotFailed: string
  proposals: string
  proposalsTitle: string
  proposalsDescription: string
  proposalsFailed: string
  buttonsHeading: string
  noButtons: string
  buttonLine: (label: string, target: string, when: string) => string
  revoke: string
  revokeTitle: (label: string) => string
  revokeDescription: (label: string, target: string) => string
  itemsHeading: string
  noProposals: string
  proposalLine: (value: string, target: string, agent: string, when: string) => string
}
