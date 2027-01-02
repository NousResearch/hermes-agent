export interface ToolsetTranslations {
  loadingConfig: string
  savedTitle: string
  savedMessage: (key: string) => string
  removedTitle: string
  removedMessage: (key: string) => string
  failedSave: (key: string) => string
  failedRemove: (key: string) => string
  failedReveal: (key: string) => string
  removeConfirm: (key: string) => string
  set: string
  notSet: string
  selectedTitle: string
  selectedMessage: (provider: string) => string
  failedSelect: (provider: string) => string
  failedLoad: string
  noProviderOptions: string
  noProviders: string
  ready: string
  needsSignIn: string
  needsSetup: string
  activeBackend: string
  activeBackendHint: string
  browserAxesHint: string
  useBackend: string
  nousIncluded: string
  nousAuthNeededTitle: string
  nousAuthNeededMessage: (provider: string) => string
  nousAuthSignIn: string
  nousAuthDoneTitle: string
  nousAuthDoneMessage: string
  nousAuthFailed: string
  nousAuthFailedMessage: string
  nousAuthTryAgain: string
  oauthAuthDoneTitle: (provider: string) => string
  oauthAuthDoneMessage: string
  oauthAuthFailed: (provider: string) => string
  noApiKeyRequired: string
  postSetupHint: (step: string) => string
  postSetupInstalledHint: string
  postSetupRun: string
  postSetupRerun: string
  postSetupInstalled: string
  postSetupRunning: string
  postSetupStarting: string
  postSetupCompleteTitle: string
  postSetupCompleteMessage: (step: string) => string
  postSetupErrorTitle: string
  postSetupErrorMessage: (step: string) => string
  postSetupOpenLogs: string
  postSetupRunAgain: string
  postSetupFailed: (step: string) => string
  webSearchActive: (backend: string) => string
  webExtractActive: (backend: string) => string
  webCapabilityUnset: string
  webUseForSearch: string
  webUseForExtract: string
  webUsedForSearch: string
  webUsedForExtract: string
  webCapabilitySelectedMessage: (provider: string, capability: string) => string
  failedSelectCapability: (provider: string) => string
  loadingModels: string
  modelSectionTitle: string
  modelCount: (count: number) => string
  modelInUse: string
  modelDefault: string
  modelInactiveHint: string
  modelSelectedTitle: string
  modelSelectedMessage: (model: string) => string
  failedSelectModel: (model: string) => string
  terminalBackend: {
    sectionTitle: string
    loading: string
    failedLoad: string
    ready: string
    needsSetup: string
    unavailable: string
    inUse: string
    selectedTitle: string
    selectedMessage: (backend: string) => string
    failedSelect: (backend: string) => string
    needsSetupHint: string
    needsSetupConfirmTitle: (backend: string) => string
    needsSetupConfirmDescription: (detail: string) => string
    needsSetupConfirmDescriptionGeneric: string
    needsSetupConfirmAction: string
    unavailableTitle: string
    unavailableMessage: (backend: string) => string
    openBackendSettings: string
    useLocal: string
    switchedToLocal: string
  }
  browserRealProfile: {
    label: string
    description: string
    enabledTitle: string
    enabledMessage: string
    disabledTitle: string
    disabledMessage: string
    failedSave: string
    /** Shown, with the switch off, when the machine running Hermes has no default Chromium. */
    unavailable: string
    /** Shown instead when that machine's default Chromium has never been launched (no profile yet). */
    unavailableNoProfile: string
    reimportSignins: string
    /** In place of the re-import action while an import runs (it starts a browser, so it takes seconds). */
    importingSignins: string
    signinsImportedTitle: string
    signinsImported: (count: number) => string
    signinsRemote: string
    signinsFailed: string
    picker: {
      browserLabel: string
      browserDescription: string
      profileLabel: string
      profileDescription: string
      systemDefault: string
      systemDefaultNamed: (browser: string) => string
      lastUsed: string
      lastUsedNamed: (profile: string) => string
      notInstalled: string
      noProfile: string
      noAccess: string
      noAccessHelp: (browser: string) => string
      failedLoad: string
      browsingAs: (target: string) => string
    }
    prompt: {
      title: string
      body: string
      bulletSnapshot: string
      bulletLiveProfile: string
      bulletLocal: string
      bulletTarget: (target: string) => string
      dontShowAgain: string
      notNow: string
      enable: string
    }
  }
}
