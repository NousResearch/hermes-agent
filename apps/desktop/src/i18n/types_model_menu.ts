export interface ModelMenuTranslations {
  /** A pick made while a turn runs: the owner records it for the next turn. */
  pickDeferred: (model: string) => string
  search: string
  noModels: string
  editModels: string
  followDefault: string
  refreshModels: string
  refreshModelsUpdated: string
  refreshModelsUnchanged: string
  refreshModelsFailed: string
  refreshModelsUnreachable: (names: string) => string
  favorites: string
  addFavorite: string
  removeFavorite: string
  favoriteShortcut: string
  fast: string
  free: string
  cacheRead: string
  priceTitle: (input: string, output: string, cache: string) => string
  localSetup: { title: string; text: (model: string, size: string) => string; action: string }
  limited: string
  limitedUntil: (time: string) => string
  limitedTip: (provider: string, time: null | string) => string
  /** Row tag for a model whose provider published a retirement date still ahead / already past. */
  retiring: string
  retired: string
  retiresOn: (date: string) => string
  retiredOn: (date: string) => string
  modelResets: (time: string) => string
  modelLimitedTip: (time: string) => string
  allowanceUsed: (percent: string) => string
  allowanceRemaining: (percent: string) => string
  modelShares: string
  usageUnavailable: string
  usageLastKnown: (percent: number, ago: string) => string
  usageLeft: (percent: number, time: null | string) => string
  poolAccounts: (count: number) => string
  poolLimited: (limited: number, total: number) => string
  poolAccount: (number: number) => string
  poolUnknown: string
  sessionExpired: string
  sessionExpiredDetail: string
  signInExpired: (provider: string) => string
  poolUnavailable: string
  usageTip: (provider: string) => string
  usageWindow: (label: string, percent: number, time: null | string) => string
}
