export interface OnboardingTranslations {
  headerTitle: string
  headerDesc: string
  preparingInstall: string
  starting: string
  setupSlowTitle: string
  setupSlowBody: string
  continueWithoutSetup: string
  lookingUpProviders: string
  collapse: string
  otherProviders: string
  haveApiKey: string
  chooseLater: string
  recommended: string
  connected: string
  featuredPitch: string
  fireworksPitch: string
  localModelsTitle: string
  localModelsPitch: string
  openRouterPitch: string
  apiKeyOptions: Record<string, { short: string; description: string }>
  backToSignIn: string
  getKey: string
  replaceCurrent: string
  pasteApiKey: string
  localApiKeyPlaceholder: string
  localModelNamePlaceholder: string
  couldNotSave: string
  connecting: string
  update: string
  flowSubtitles: Record<string, string>
  startingSignIn: (provider: string) => string
  verifyingCode: (provider: string) => string
  connectedProvider: (provider: string) => string
  connectedPicking: (provider: string) => string
  signInFailed: string
  signInExpired: string
  signInDidNotFinish: (provider: string) => string
  tryAgain: string
  useApiKeyInstead: string
  errorDetails: string
  pickDifferentProvider: string
  signInWith: (provider: string) => string
  openedBrowser: (provider: string) => string
  authorizeThere: string
  copyAuthCode: string
  pasteAuthCode: string
  reopenAuthPage: string
  waitingAuthorize: string
  runOnMachine: (machine: string) => string
  externalPending: (provider: string) => string
  qwenOAuthDiscontinued: string
  signedIn: string
  deviceCodeOpened: (provider: string) => string
  reopenVerification: string
  copy: string
  defaultModel: string
  defaultReadyDesc: string
  defaultUnchangedDesc: string
  freeTier: string
  pro: string
  free: string
  price: (input: string, output: string) => string
  change: string
  startChatting: string
  docs: (provider: string) => string
  /** Descriptive provider titles keyed by provider id (`anthropic`, `openai-codex`…);
   *  bare brand names (Nous Portal, xAI Grok) stay in `PROVIDER_DISPLAY_NAMES`. */
  providerNames: Record<string, string>
  /** The API-key picker's self-hosted entry (vLLM, llama.cpp, Ollama…). */
  customEndpointName: string
  /** Description for an API-key provider the backend lists without curated copy. */
  directApiAccess: (provider: string) => string
  cliSignIn: {
    intro: string
    runYourself: string
    starting: string
    opened: string
    startButton: string
    rowSubtitle: string
    codeLabel: string
    codePlaceholder: string
    reopen: string
    waiting: string
    accountAddedTitle: string
    signedInAgainTitle: string
    accountAdded: (provider: string) => string
    signedInAgain: (provider: string) => string
    accountsTitle: string
    accountsIntro: string
    addAccount: (provider: string) => string
    stateActive: string
    stateReady: string
    stateSignedOut: string
    stateRateLimited: (time: string) => string
    signInAgain: string
    remove: (label: string) => string
    removeDetail: string
  }
}
