export interface ModelMenuTranslations {
  /** A pick made while a turn runs: the owner records it for the next turn. */
  pickDeferred: (model: string) => string
  /** A pick that leaves the session's route: the context its next reply re-reads uncached (cost may be ''). */
  /** Before a pick: what switching re-reads uncached (model and cost may be ''). */
  preSwitch: (tokens: string, model: string, cost: string) => string
  pickRereads: (model: string, tokens: string, cost: string) => string
  search: string
  noModels: string
  editModels: string
  followDefault: string
  refreshModels: string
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
  modelResets: (time: string) => string
  modelLimitedTip: (time: string) => string
  allowanceUsed: (percent: string) => string
  allowanceRemaining: (percent: string) => string
  modelShares: string
  usageUnavailable: string
  usageLeft: (percent: number, time: null | string) => string
  poolAccounts: (count: number) => string
  poolLimited: (limited: number, total: number) => string
  poolAccount: (number: number) => string
  poolUnknown: string
  poolUnavailable: string
  usageTip: (provider: string) => string
  usageWindow: (label: string, percent: number, time: null | string) => string
}
