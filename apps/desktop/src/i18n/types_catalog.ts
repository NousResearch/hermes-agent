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
  /** The plugin inspector's "What's inside" section: the listing's declared inventory. */
  components: {
    title: string
    declared: (sha: string) => string
    unknown: string
    notListed: string
    none: string
    skills: string
    mcpServers: string
    rules: string
    preview: string
    hidePreview: string
    previewLoading: string
    previewFailed: string
    previewTruncated: string
    outdatedTitle: string
    outdated: (listed: string, pinned: string) => string
    compare: string
    reviewedPin: (pinned: string) => string
    reviewFirst: string
  }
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
  provider: {
    review: (action: string) => string
    confirm: (action: string) => string
    actions: Record<'install' | 'update' | 'uninstall', string>
    managed: string
    loading: string
    empty: string
    signIn: string
    unavailable: string
    incomplete: string
    changed: string
    unknown: string
    recover: string
    setup: string
    more: (source: string) => string
    scanVerdict: string
    verdicts: Record<'safe' | 'caution' | 'dangerous' | 'unknown', string>
    preview: string
    status: Record<'not_installed' | 'installed' | 'removed' | 'unmanaged_local' | 'pending' | 'unavailable' | 'unknown' | 'completed' | 'failed', string>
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
