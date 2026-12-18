export interface CatalogTranslations {
  add: string
  added: string
  discover: string
  featured: string
  explorePlugins: string
  exploreSkills: string
  mostStarred: string
  newest: string
  recentlyUpdated: string
  mostUsed: string
  relevance: string
  updateAvailable: string
  updatesAvailable: (count: number) => string
  alphabetical: string
  sortBy: string
  seeAll: string
  related: string
  tags: string
  screenshots: string
  listView: string
  cardView: string
  installTitle: (name: string) => string
  installDescription: string
  installTo: string
  thisComputer: string
  installing: string
  installComplete: (name: string) => string
  destinationChanged: string
  install: string
  installed: string
  searchSkills: string
  searchCategories: string
  noCategoryMatches: (query: string) => string
  clearSearch: string
  showAllCategories: (count: number) => string
  searchPlugins: string
  allSources: string
  allCategories: string
  about: string
  author: string
  source: string
  category: string
  version: string
  platforms: string
  requires: string
  tools: string
  hooks: string
  middleware: string
  commands: string
  license: string
  addedDate: string
  updatedDate: string
  repository: string
  documentation: string
  noResults: string
  tryAnother: string
  clearFilters: string
  filters: string
  /** The point count on the toolbar's Filters control ("Filters (2 active)"). */
  filtersActive: (count: number) => string
  /** A removable chip labelling a non-default sort ("Sort: Name"). */
  sortedBy: (label: string) => string
  /** The Updates quick filter with its pending count ("Updates 3"). */
  updatesFilter: (count: number) => string
  /** The contextual updates bar's action ("Update all (3)"). */
  updateAllCount: (count: number) => string
  loadFailed: string
  retry: string
  more: string
  pinned: string
  snapshotHint: string
  installHint: string
  starterTitle: string
  starterBlocked: (name: string) => string
  starterChecking: (name: string) => string
  starterNeedsConnect: (name: string) => string
  starterReady: string
  starterUninstalled: (name: string) => string
  starterOff: (name: string) => string
  results: (count: number) => string
  back: string
  tier: string
  previousSlide: string
  nextSlide: string
  slideOf: (index: number, count: number) => string
  tierLabels: Record<'official' | 'verified' | 'community', string>
  tiers: {
    official: { title: string; blurb: string }
    verified: { title: string; blurb: string }
  }
  moreToExplore: string
  moreToExploreBlurb: string
  skillsFor: (category: string) => string
  discoverKind: (kind: string) => string
  developer: {
    heading: string
    title: string
    pitch: string
    pitchFollowUp: string
    submit: string
    docs: string
  }
  toolsets: {
    mostUsed: string
    mostUsedBlurb: string
    essentials: string
    essentialsBlurb: string
    toolCount: (count: number) => string
    callCount: (count: string, calls: number) => string
    themes: Record<'work' | 'create' | 'recall' | 'connect' | 'more', { label: string; blurb: string }>
  }
}
