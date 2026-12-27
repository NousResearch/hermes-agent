// Settings > Memory & Context and Command Center > Maintenance:
// the active (saved) memory provider, a selected-but-unsaved one, and the
// built-in MEMORY.md / USER.md layer; `Translations.settings.memoryLayers`.
export interface MemoryLayersTranslations {
  activeProvider: string
  selectedProvider: string
  /** `current` is the active provider's name or `builtinMemory`. */
  selectedDesc: (current: string) => string
  builtinMemory: string
  noProvider: string
  noProviderDesc: string
  providerDesc: (name: string) => string
  providerNotReadyDesc: (name: string) => string
  providerUnknownDesc: (name: string) => string
  statusUnavailable: string
  statusUnavailableDesc: string
  retry: string
  status: {
    ready: string
    needs_config: string
    unavailable: string
    missing: string
  }
  builtinLayer: string
  onByDefault: string
  on: string
  off: string
  onlyFile: (file: string) => string
  builtinDesc: string
  pendingMemory: {
    /** Dialog and Settings row title. */
    title: string
    description: string
    loading: string
    emptyTitle: string
    emptyDescription: string
    originBackground: string
    originForeground: string
    /** Origin token the list does not recognize. */
    originUnknown: string
    targetMemory: string
    targetUser: string
    actionAdd: string
    actionEdit: string
    actionRemove: string
    before: string
    after: string
    stale: string
    unpinned: string
    staleWhy: string
    unpinnedWhy: string
    approve: string
    discard: string
    approveAll: string
    discardAll: string
    done: string
    retry: string
    approvalGateOn: string
    approvalGateOff: string
    loadFailed: string
    approveFailed: string
    discardFailed: string
    /** How many changes the server refused; they stay in the list. */
    partialFailure: (count: number) => string
    /** Settings row: how many changes wait for review. */
    pendingRowDesc: (count: number) => string
    pendingRowAction: string
    reviewChanges: string
  }
}
