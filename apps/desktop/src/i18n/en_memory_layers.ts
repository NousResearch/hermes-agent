import type { MemoryLayersTranslations } from './types_memory_layers'

// Settings > Memory & Context and Command Center > Maintenance (#145175).
export const enMemoryLayers: MemoryLayersTranslations = {
  activeProvider: 'Active memory provider',
  selectedProvider: 'Selected memory provider',
  selectedDesc: current => `Not active yet: sessions keep using ${current} until this choice is saved.`,
  builtinMemory: 'built-in memory only',
  noProvider: 'None — built-in memory only',
  noProviderDesc:
    'Hermes uses only the built-in layer below. Choose an external provider under Settings › Memory & Context to add one.',
  providerDesc: name => `${name} adds its own recall to every session, on top of the built-in layer.`,
  providerNotReadyDesc: name =>
    `${name} is the saved provider but adds no recall until it is ready. The built-in layer works either way.`,
  providerUnknownDesc: name => `${name} is the saved provider; Hermes couldn't read whether it is ready.`,
  statusUnavailable: 'Memory status unavailable',
  statusUnavailableDesc: "Couldn't read which memory provider is active or whether it is ready.",
  retry: 'Retry',
  status: {
    ready: 'ready',
    needs_config: 'needs setup',
    unavailable: 'unavailable',
    missing: 'not installed'
  },
  builtinLayer: 'Built-in layer',
  onByDefault: 'On by default',
  on: 'On',
  off: 'Off',
  onlyFile: file => `${file} only`,
  builtinDesc:
    'MEMORY.md and USER.md are Hermes’s own memory, separate from any external provider. Both load into sessions by default; the memory and user profile toggles in Settings › Memory & Context turn each off. A provider adds to this layer; it never replaces it.',
  details: {
    title: 'Remembered details',
    desc: n => `Search the ${n} saved details from Journey: facts about you, environment notes and entries with unverified dates.`,
    descEmpty: 'Search what Hermes has saved about you and your setup, the same entries Journey shows.',
    open: 'Search',
    dialogTitle: 'Remembered details',
    dialogDesc: 'Facts about you (USER.md) and environment notes (MEMORY.md). Search covers each entry’s full text, not just its preview.',
    searchPlaceholder: 'Search remembered details',
    filters: {
      all: 'All',
      profile: 'About you',
      environment: 'Environment notes',
      unverified: 'Unverified dates',
    },
    loading: 'Loading remembered details…',
    loadFailed: 'Couldn\'t load remembered details.',
    retry: 'Retry',
    empty: 'Nothing saved yet.',
    noMatches: 'No entries match.',
    clearSearch: 'Clear search and filter',
    matchFurther: 'Match further in:',
    sourceLabel: { profile: 'About you', memory: 'Environment note' },
    dateUnverified: 'Date unverified',
    dateUnverifiedDesc: 'This date is when the memory file was last saved, not when Hermes learned this entry.',
    dateUnknown: 'Date unknown',
    savedOn: date => `File saved ${date}`,
    back: 'Back to results',
    edit: 'Edit',
    cancel: 'Cancel',
    save: 'Save',
    saving: 'Saving…',
    loadingEntry: 'Loading entry…',
    entryFailed: 'Couldn\'t load the full entry; showing the saved preview.'
  }
}
