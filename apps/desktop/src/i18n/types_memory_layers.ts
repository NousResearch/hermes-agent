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
  details: RememberedDetailsTranslations
}

/** Settings > Memory & Context: the searchable list of MEMORY.md / USER.md entries, read from
 *  the same data as the Journey (star map) panel. */
export interface RememberedDetailsTranslations {
  title: string
  desc: (count: number) => string
  descEmpty: string
  open: string
  dialogTitle: string
  dialogDesc: string
  searchPlaceholder: string
  filters: {
    all: string
    profile: string
    environment: string
    unverified: string
  }
  loading: string
  loadFailed: string
  retry: string
  empty: string
  noMatches: string
  clearSearch: string
  /** Shown on a row whose match sits past the visible preview. */
  matchFurther: string
  sourceLabel: { profile: string; memory: string }
  dateUnverified: string
  dateUnverifiedDesc: string
  dateUnknown: string
  savedOn: (date: string) => string
  back: string
  edit: string
  cancel: string
  save: string
  saving: string
  loadingEntry: string
  entryFailed: string
}
