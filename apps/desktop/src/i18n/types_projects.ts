// The sidebar projects section's copy shape; `Translations.sidebar.projects`.
export interface SidebarProjectsTranslations {
  showAllSessions: string
  sectionLabel: string
  home: string
  autoDiscovered: string
  newButton: string
  createTitle: string
  createDesc: string
  renameTitle: string
  addFolderTitle: string
  namePlaceholder: string
  foldersLabel: string
  ideaLabel: string
  ideaPlaceholder: string
  ideaGenerate: string
  ideaGenerating: string
  ideaShuffle: string
  noFolders: string
  addFolder: string
  primaryBadge: string
  removeFolder: string
  create: string
  menu: string
  menuRename: string
  menuAppearance: string
  noColor: string
  defaultIcon: string
  menuAddFolder: string
  menuSetActive: string
  /** The active project's menu: clears the active pointer again. */
  menuClearActive: string
  menuDelete: string
  moveToProject: string
  movedTo: (name: string) => string
  moveFailed: string
  moveNoFolder: string
  moveBusy: string
  moveNoProjects: string
  reveal: string
  copyPath: string
  removeFromSidebar: string
  createdInPreviousContext: string
  hiddenFromSidebar: string
  undoHide: string
  createFailed: string
  staleBackend: string
  deleteConfirm: string
  startWork: string
  newWorktreeTitle: string
  laneSetupOptIn: (count: number) => string
  laneSetupOptInHint: string
  laneSetupTitle: string
  laneSetupRunning: (branch: string) => string
  laneSetupReady: (branch: string, count: number) => string
  laneSetupNotReady: (branch: string) => string
  /** Lead-in for the retry command; `host` names the remote machine it must run on, null = this computer. */
  laneSetupRetry: (host: null | string) => string
  laneSetupReason: (status: string) => string
  newWorktreeDesc: string
  branchPlaceholder: string
  branchOff: () => { after: string; before: string }
  baseBranchPlaceholder: string
  baseBranchNone: string
  startWorkFailed: string
  worktreeStaleBackend: string
  lowDiskTitle: string
  lowDiskBody: (free: string, need: string) => string
  lowDiskFree: string
  lowDiskNeeded: string
  lowDiskRepo: string
  lowDiskCreateAnyway: string
  lowDiskCreating: string
  worktreeProjectLabel: string
  worktreeProjectPlaceholder: string
  worktreeProjectNone: string
  convertBranch: string
  convertBranchTitle: string
  convertBranchDesc: string
  convertBranchPlaceholder: string
  convertBranchInstead: string
  branchOpenExisting: string
  branchSwitchHome: string
  branchCreateWorktree: string
  branchTrackRemote: string
  branchesLoading: string
  noBranches: string
  removeWorktree: string
  removeWorktreeFailed: string
  removeWorktreeConfirm: string
  removeWorktreeDirty: string
  forceRemove: string
  enter: (label: string) => string
  reorder: (label: string) => string
  toggle: (label: string, open: boolean) => string
  showAllCount: (count: number) => string
  back: string
}
