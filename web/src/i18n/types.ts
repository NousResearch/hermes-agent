export type Locale =
  | "en"
  | "zh"
  | "zh-hant"
  | "ja"
  | "de"
  | "es"
  | "fr"
  | "tr"
  | "uk"
  | "af"
  | "ko"
  | "it"
  | "ga"
  | "pt"
  | "ru"
  | "hu"
  | "ar"
  | "sv";

export interface Translations {
  // ── Common ──
  common: {
    save: string;
    saving: string;
    cancel: string;
    close: string;
    confirm: string;
    delete: string;
    refresh: string;
    retry: string;
    /** Optional — English fallback until translated. "{what}" = the noun that failed to load. */
    loadFailed?: string;
    loadFailedDetails?: string;
    search: string;
    loading: string;
    create: string;
    creating: string;
    set: string;
    replace: string;
    clear: string;
    live: string;
    off: string;
    enabled: string;
    disabled: string;
    active: string;
    inactive: string;
    unknown: string;
    untitled: string;
    none: string;
    form: string;
    noResults: string;
    of: string;
    page: string;
    msgs: string;
    tools: string;
    match: string;
    other: string;
    configured: string;
    removed: string;
    failedToToggle: string;
    failedToRemove: string;
    failedToReveal: string;
    collapse: string;
    expand: string;
    general: string;
    messaging: string;
    // Optional: non-English locales fall back to the English literal in the
    // component until translated, matching the enriched-profiles keys.
    gateway?: string;
    gatewayHint?: string;
    pluginLoadFailed: string;
    pluginNotRegistered: string;
  };

  // ── Webhooks page ──
  // Optional while locales are introduced incrementally. Components fall back
  // to the English catalog until a locale supplies this group.
  webhooksUi?: {
    copy: string;
    failedToLoad: string;
    gatewayRestartFailedExit: string;
    gatewayRestartFailedManual: string;
    gatewayRestarting: string;
    failedToRestart: string;
    webhooksEnabledRestarting: string;
    webhooksEnabledRestartFailed: string;
    failedToEnableWebhooks: string;
    nameRequired: string;
    created: string;
    failedToCreate: string;
    deletedNamed: string;
    enabledNamed: string;
    disabledNamed: string;
    error: string;
    newSubscription: string;
    deleteWebhook: string;
    deleteDescriptionNamed: string;
    deleteDescription: string;
    close: string;
    createdCopySecret: string;
    webhookUrl: string;
    secretShownOnce: string;
    done: string;
    name: string;
    namePlaceholder: string;
    description: string;
    descriptionPlaceholder: string;
    events: string;
    eventsPlaceholder: string;
    deliverTo: string;
    log: string;
    githubComment: string;
    deliverOnly: string;
    skipAgent: string;
    prompt: string;
    promptPlaceholder: string;
    webhookReceiverDisabled: string;
    webhookReceiverDisabledHint: string;
    enabling: string;
    enableWebhooks: string;
    enable: string;
    disable: string;
    restartNeeded: string;
    restarting: string;
    restartGateway: string;
    subscriptions: string;
    subscriptionsHint: string;
    noSubscriptions: string;
    allEvents: string;
    deliverOnlyStatus: string;
    disabledStatus: string;
  };

  channelsRelayUi?: {
    copied: string;
    copyFailed: string;
    teamGateway: string;
    managedHint: string;
    linkHint: string;
    unlink: string;
    linkInPortal: string;
    qrCodeAlt: string;
    scanOrOpen: string;
    openBot: string;
    sendMessage: string;
    openPlatform: string;
    copyMessage: string;
    cancel: string;
    waiting: string;
    linkAnother: string;
    link: string;
    linkRefused: string;
    accountLinked: string;
    codeExpired: string;
    inactiveCode: string;
  };

  channelsUi?: {
    state: {
      connected: string;
      pendingRestart: string;
      gatewayStopped: string;
      startFailed: string;
      disconnected: string;
      notConfigured: string;
      disabled: string;
      error: string;
      viaTeamGateway: string;
      managedByTeamGateway: string;
    };
    loadFailed: string;
    nothingToSave: string;
    fixFields: string;
    saved: string;
    savedConnecting: string;
    savedNeedsSetup: string;
    saveFailed: string;
    updateFailed: string;
    testFailed: string;
    restarting: string;
    restartGateway: string;
    restartRequired: string;
    restartNow: string;
    gatewayStoppedHint: string;
    configuredSummary: string;
    relayManagedNotice: string;
    failedToRestart: string;
    requiredField: string;
    callbackUrl: string;
    enablePlatform: string;
  };

  channelsSetup?: {
    close: string;
    configureTelegramBot: string;
    configureChannel: string;
    botFatherGuide: string;
    setupGuide: string;
    telegramIntro: string;
    telegramCreateBot: string;
    telegramCopyToken: string;
    telegramFindUser: string;
    openBotFather: string;
    findMyUserId: string;
    telegramPairingHint: string;
    keepExistingValue: string;
    cancel: string;
    saving: string;
    starting: string;
    saveEnable: string;
    saveAndRestart: string;
    test: string;
    configure: string;
    expired: string;
    telegramTokenInvalid: string;
    telegramUserIdNotNumeric: string;
    slackTokenPrefix: string;
    slackUserIdInvalid: string;
    whatsapp: {
      setupFailed: string;
      setupExpired: string;
      stillWaiting: string;
      statusPreparing: string;
      statusStarting: string;
      statusWaiting: string;
      restartFailedExit: string;
      savedRestarting: string;
      savedRestartFailed: string;
      linkedButNotListening: string;
      preparingBridge: string;
      startingBridge: string;
      openLinkedDevices: string;
      linkedAccountDetailPhone: string;
      linkedAccountDetailName: string;
      afterRestartSelfChat: string;
      afterRestartBotChat: string;
      keepAllowlist: string;
      selfChatAllowlist: string;
      pairingCodeHint: string;
      pairWithQr: string;
      repairWithQr: string;
      configured: string;
      replaceLinkTitle: string;
      replaceLinkDescription: string;
      repairConfirm: string;
      mode: string;
      botMode: string;
      selfChatMode: string;
      allowedNumbers: string;
      connected: string;
      afterSavingHint: string;
      linkedAs: string;
      deviceLinked: string;
      saveAndRestart: string;
      openChat: string;
      qrAlt: string;
      linked: string;
      existingSession: string;
      waitingForQr: string;
      scanWithLinkedDevices: string;
    };
    telegram: {
      pairingExpired: string;
      stillWaiting: string;
      invalidUserIds: string;
      addAllowedUser: string;
      restartFailedExit: string;
      savedRestarting: string;
      savedRestartFailed: string;
      chooseConnection: string;
      ownBotCredentials: string;
      quickSetup: string;
      recommended: string;
      quickSetupHint: string;
      createWithQr: string;
      useOwnBot: string;
      ownBotHint: string;
      manualSetup: string;
      configured: string;
      finishOrCancel: string;
      ready: string;
      allowedUsers: string;
      ownerDetected: string;
      addUserIdHint: string;
      userIdPlaceholder: string;
      add: string;
      waiting: string;
      openTelegram: string;
      qrAlt: string;
    };
  };

  // ── App shell ──
  app: {
    brand: string;
    brandShort: string;
    closeNavigation: string;
    closeModelTools: string;
    footer: {
      org: string;
    };
    activeSessionsLabel: string;
    gatewayStatusLabel: string;
    gatewayStrip: {
      degraded?: string;
      failed: string;
      heartbeatStale?: string;
      off: string;
      running: string;
      starting: string;
      stopped: string;
    };
    nav: {
      analytics: string;
      chat: string;
      config: string;
      cron: string;
      documentation: string;
      keys: string;
      logs: string;
      models: string;
      profiles: string;
      plugins: string;
      sessions: string;
      skills: string;
    };
    modelToolsSheetSubtitle: string;
    modelToolsSheetTitle: string;
    navigation: string;
    openDocumentation: string;
    openNavigation: string;
    pluginNavSection: string;
    sessionsActiveCount: string;
    statusOverview: string;
    system: string;
    webUi: string;
    /** Optional — fall back to English literals until translated. */
    managingProfile?: string;
    currentProfileOption?: string;
    managingProfileBanner?: string;
    /** NS-656 memory-pressure banner — optional, English fallback. */
    memoryOomRestartBanner?: string;
    memoryCriticalBanner?: string;
    memoryElevatedBanner?: string;
    /** NS-656 disk-usage banner — optional, English fallback. */
    diskCriticalBanner?: string;
    diskElevatedBanner?: string;
    /** Multi-profile host whose gateway boots standalone on a guard — optional, English fallback. */
    multiplexStandaloneBanner?: string;
    dashboardDeprecatedBanner?: string;
    dismiss?: string;
    /** First-run shared-metrics offer — optional, English fallback. */
    sharedMetricsTitle?: string;
    sharedMetricsBody?: string;
    sharedMetricsReaskBody?: string;
    sharedMetricsShare?: string;
    sharedMetricsOff?: string;
    sharedMetricsDetails?: string;
    sharedMetricsSaveFailed?: string;
    /** Hermes Cloud "dashboard is moving" modal — optional, English fallback. */
    dashboardMovingMeta?: string;
    dashboardMovingNotice?: string;
    dashboardMovingTitle?: string;
    dashboardMovingBody?: string;
    dashboardMovingMachineTitle?: string;
    dashboardMovingMachineDetail?: string;
    dashboardMovingMachineReady?: string;
    dashboardMovingMachineStarting?: string;
    dashboardMovingMachineDown?: string;
    dashboardMovingMachineNotAvailable?: string;
    dashboardMovingMachineNotAvailableDetail?: string;
    dashboardMovingSettingsTitle?: string;
    dashboardMovingSettingsDetail?: string;
    dashboardMovingOpen?: string;
    dashboardMovingLater?: string;
  };

  // ── System page: Memory section ──
  systemMemory: {
    activeProvider: string;
    noProvider: string;
    builtinLayer: string;
    builtinNote: string;
  };

  // ── Status page ──
  status: {
    actionFailed: string;
    actionFinished: string;
    actionFinishedOwed: string;
    actions: string;
    agent: string;
    connected: string;
    connectedPlatforms: string;
    disabled?: string;
    disconnected: string;
    error: string;
    failed: string;
    gateway: string;
    gatewayFailedToStart: string;
    lastUpdate: string;
    noneRunning: string;
    notRunning: string;
    pid: string;
    platformDisconnected: string;
    platformError: string;
    activeSessions: string;
    recentSessions: string;
    restartGateway: string;
    restartGatewayConfirmMessage?: string;
    restartGatewayConfirmTitle?: string;
    restartingGateway: string;
    running: string;
    runningRemote: string;
    startFailed: string;
    starting: string;
    startedInBackground: string;
    stopped: string;
    updateHermes: string;
    updateHermesConfirmMessage?: string;
    updateHermesConfirmNow?: string;
    updateHermesConfirmTitle?: string;
    updatingHermes: string;
    waitingForOutput: string;
  };

  // ── Sessions page ──
  sessions: {
    title: string;
    history: string;
    overview: string;
    filterChats: string;
    filterAutomation: string;
    filterAll: string;
    sourceFilter: string;
    anySource: string;
    searchPlaceholder: string;
    noSessions: string;
    noSessionsInFilter: string;
    noMatch: string;
    startConversation: string;
    noMessages: string;
    showEarlier: string;
    untitledSession: string;
    deleteSession: string;
    confirmDeleteTitle: string;
    confirmDeleteMessage: string;
    sessionDeleted: string;
    failedToDelete: string;
    deleteEmpty: string;
    deleteEmptyConfirmTitle: string;
    deleteEmptyConfirmMessage: string;
    emptySessionsDeleted: string;
    failedToDeleteEmpty: string;
    selectSession: string;
    selectAllOnPage: string;
    clearSelection: string;
    selectedCount: string;
    deleteSelected: string;
    deleteSelectedConfirmTitle: string;
    deleteSelectedConfirmMessage: string;
    selectedSessionsDeleted: string;
    selectedSessionsSkippedActive: string;
    failedToDeleteSelected: string;
    resumeInChat: string;
    newChat: string;
    workspace: string;
    workspaceDefault: string;
    workspaceRescan: string;
    workspaceCustom: string;
    previousPage: string;
    nextPage: string;
    roles: {
      user: string;
      assistant: string;
      system: string;
      tool: string;
    };
  };

  /** Optional while existing locales adopt the extended sessions-page strings. */
  sessionsUi?: {
    contextHandoff: string;
    toolCallNamed: string;
    localSource: string;
    renameSession: string;
    exportSession: string;
    exportSessionJson: string;
    sessionTitle: string;
    saveTitle: string;
    cancelRename: string;
    anyChatSource: string;
    anyAutomationSource: string;
    chatSources: string;
    automationSources: string;
    noSources: string;
    sourceCount: string;
    pruneOldSessions: string;
    pruneDescription: string;
    olderThanDays: string;
    prune: string;
    sessionRenamed: string;
    sessionRenameFailed: string;
    sessionExportFailed: string;
    validNumberOfDays: string;
    sessionsPruneFailed: string;
    importExportedSessions: string;
    importExportedSessionsHint: string;
    importSessions: string;
    total: string;
    activeInStore: string;
    archived: string;
    messages: string;
    sources: string;
    apiServer: string;
    toolSource: string;
    vulcanDelegate: string;
  };

  /** Optional while existing locales adopt the pairing-page strings. */
  pairingUi?: {
    failedToLoad: string;
    missingRequest: string;
    approved: string;
    failedToApprove: string;
    confirmClearPending: string;
    clearedPending: string;
    failedToClear: string;
    revoked: string;
    failedToRevoke: string;
    clearPending: string;
    revokeAccess: string;
    revokeUserDescription: string;
    revokeDescription: string;
    revoke: string;
    pendingRequests: string;
    noPendingRequests: string;
    minutesAgo: string;
    approve: string;
    approvedUsers: string;
    noApprovedUsers: string;
  };

  /** Optional while existing locales adopt the extended models-page strings. */
  modelsUi?: {
    cacheRead: string;
    reasoning: string;
    input: string;
    output: string;
    tools: string;
    vision: string;
    useAs: string;
    mainModel: string;
    current: string;
    auxiliaryTask: string;
    allAuxiliaryTasks: string;
    missingProviderModel: string;
    expensiveModelWarning: string;
    expensivePricing: string;
    switchAnyway: string;
    cancel: string;
    main: string;
    auxiliary: string;
    context: string;
    outputTokens: string;
    close: string;
    auxiliaryTasks: string;
    resetAllToAuto: string;
    auxiliaryTasksDescription: string;
    providerDefault: string;
    autoUsesMain: string;
    inherits: string;
    follow: string;
    change: string;
    setAuxiliary: string;
    resetAuxiliaryModels: string;
    resetAuxiliaryDescription: string;
    resetAll: string;
    configureMoaPresets: string;
    moaDescription: string;
    setDefault: string;
    delete: string;
    newPresetName: string;
    addPreset: string;
    default: string;
    referenceModels: string;
    remove: string;
    addReferenceModel: string;
    aggregator: string;
    save: string;
    saving: string;
    selectMoaModel: string;
    moaNoRecursive: string;
    modelSettings: string;
    appliesToNewSessions: string;
    unset: string;
    overridesAndAuto: string;
    tasksAllAuto: string;
    configure: string;
    mixtureOfAgents: string;
    moaSummary: string;
    notLoaded: string;
    setMainModel: string;
    providerPlaceholder: string;
    modelPlaceholder: string;
    tokenAnalyticsHiddenBefore: string;
    tokenAnalyticsHiddenAfter: string;
    in: string;
    config: string;
  };

  /** Optional while existing locales adopt the MCP-page strings. */
  mcpUi?: {
    loadServersFailed: string;
    loadCatalogFailed: string;
    invalidServer: string;
    addedOAuth: string;
    added: string;
    addFailed: string;
    toolCount: string;
    failed: string;
    testFailed: string;
    oauthComplete: string;
    signInFailed: string;
    restartNote: string;
    updateFailed: string;
    deleted: string;
    removeFailed: string;
    installingBackground: string;
    installed: string;
    installFailed: string;
    required: string;
    addServer: string;
    removeServer: string;
    removeNamed: string;
    removeDescription: string;
    close: string;
    name: string;
    transport: string;
    url: string;
    authentication: string;
    none: string;
    bearerToken: string;
    tokenPlaceholder: string;
    tokenHint: string;
    oauthHint: string;
    command: string;
    args: string;
    environment: string;
    adding: string;
    add: string;
    installNamed: string;
    installRequires: string;
    installing: string;
    install: string;
    serverCount: string;
    noServers: string;
    browseCatalog: string;
    disabled: string;
    environmentVariable: string;
    environmentVariables: string;
    connectedNoTools: string;
    tools: string;
    connectionFailed: string;
    authenticate: string;
    authenticateWithOAuth: string;
    enable: string;
    disable: string;
    testConnection: string;
    delete: string;
    catalogCount: string;
    catalogDescription: string;
    noCatalogEntries: string;
    source: string;
    authLabel: string;
    installedLabel: string;
    endpoint: string;
    runs: string;
    installsFrom: string;
    bootstrapCommands: string;
    setupNotes: string;
  };

  // ── Files page ──
  /** Optional while existing locales adopt the files-page strings. */
  files?: {
    title: string;
    refresh: string;
    path: string;
    go: string;
    upload: string;
    create: string;
    uploadFiles: string;
    uploading: string;
    releaseToUpload: string;
    dropFilesHere: string;
    chooseFiles: string;
    name: string;
    size: string;
    modified: string;
    actions: string;
    loadingFiles: string;
    noFiles: string;
    brokenSymbolicLink: string;
    brokenLink: string;
    openNamed: string;
    downloadNamed: string;
    deleteNamed: string;
    createFolder: string;
    target: string;
    folderName: string;
    pathRequired: string;
    directoryUnavailable: string;
    folderNameRequired: string;
    folderCreated: string;
    createFailed: string;
    file: string;
    files: string;
    filesUploaded: string;
    uploadFailed: string;
    downloadFailed: string;
    deleted: string;
    deleteFailed: string;
    deleteItemTitle: string;
    deleteFileDescription: string;
    deleteFolderDescription: string;
  };

  // ── Analytics page ──
  analytics: {
    period: string;
    totalTokens: string;
    totalSessions: string;
    apiCalls: string;
    dailyTokenUsage: string;
    dailyBreakdown: string;
    perModelBreakdown: string;
    topSkills: string;
    skill: string;
    loads: string;
    edits: string;
    lastUsed: string;
    input: string;
    output: string;
    total: string;
    noUsageData: string;
    startSession: string;
    date: string;
    model: string;
    tokens: string;
    perDayAvg: string;
    acrossModels: string;
    inOut: string;
  };

  // ── Models page ──
  models: {
    modelsUsed: string;
    tokens: string;
    sessions: string;
    avgPerSession: string;
    apiCalls: string;
    toolCalls: string;
    noModelsData: string;
    startSession: string;
  };

  // ── Logs page ──
  logs: {
    title: string;
    autoRefresh: string;
    file: string;
    level: string;
    component: string;
    lines: string;
    noLogLines: string;
  };

  // ── Cron page ──
  cron: {
    /** Optional — English fallback until translated. */
    loadWhat?: string;
    scriptRequired?: string;
    confirmDeleteMessage: string;
    confirmDeleteTitle: string;
    newJob: string;
    nameOptional: string;
    namePlaceholder: string;
    prompt: string;
    promptPlaceholder: string;
    schedule: string;
    schedulePlaceholder: string;
    scheduleMode: string;
    scheduleModes: {
      interval: string;
      daily: string;
      weekly: string;
      monthly: string;
      once: string;
      custom: string;
      intervalEvery: string;
      intervalUnit: string;
      unitMinutes: string;
      unitHours: string;
      unitDays: string;
      timeOfDay: string;
      weekdays: string;
      weekdaysShort: [string, string, string, string, string, string, string];
      dayOfMonth: string;
      onceAt: string;
      customLabel: string;
      customPlaceholder: string;
      customHint: string;
      preview: string;
      previewEmpty: string;
    };
    scheduleDescribe: {
      none: string;
      everyMinutes: string;
      everyHours: string;
      everyDays: string;
      dailyAt: string;
      weeklyAt: string;
      monthlyAt: string;
      onceAt: string;
    };
    deliverTo: string;
    scheduledJobs: string;
    noJobs: string;
    last: string;
    next: string;
    overdueSince?: string;
    schedulerLastTicked?: string;
    pause: string;
    resume: string;
    triggerNow: string;
    delivery: {
      local: string;
      telegram: string;
      discord: string;
      slack: string;
      email: string;
      needsHomeChannel?: string;
      noneConfigured?: string;
    };
  };

  // ── Plugins page ──
  pluginsPage: {
    contextEngineLabel: string;
    dashboardSlots: string;
    disableRuntime: string;
    enableAfterInstall: string;
    enableRuntime: string;
    toggleTakesEffectAfterRestart: string;
    forceReinstall: string;
    headline: string;
    identifierLabel: string;
    inactive: string;
    installBtn: string;
    installHeading: string;
    installHint: string;
    memoryProviderLabel: string;
    missingEnvWarn: string;
    noDashboardTab: string;
    openTab: string;
    orphanHeading: string;
    pluginListHeading: string;
    providerDefaults: string;
    providersHeading: string;
    providersHint: string;
    refreshDashboard: string;
    removeConfirm: string;
    removeHint: string;
    rescanHeading: string;
    rescanHint: string;
    runtimeHeading: string;
    saveProviders: string;
    savedProviders: string;
    sourceBadge: string;
    authRequired: string;
    authRequiredHint: string;
    updateGit: string;
    updateAll: string;
    updatingAll: string;
    updateAllDone: (updated: number, needsReview: number, failed: number) => string;
    autoUpdate: string;
    autoUpdateDesc: (hours: number) => string;
    /** Optional: locales without it fall back to the English body at the call site. */
    updateConsentBody?: (name: string, sha: string) => string;
    /** Optional, English fallback: the scan rated an update caution; confirming retries with force. */
    updateScanBody?: (name: string, count: number) => string;
    /** Optional, English fallback: the scan rated an update dangerous; never overridable. */
    updateScanBlocked?: (name: string) => string;
    versionBadge: string;
    showInSidebar: string;
    hideFromSidebar: string;
    // Catalog section (en-only fallback convention — optional keys).
    catalogHeading?: string;
    catalogHint?: string;
    catalogSearchPlaceholder?: string;
    catalogEmpty?: string;
    catalogEmptyDocsLink?: string;
    catalogInstallBtn?: string;
    catalogInstalledBadge?: string;
    catalogUpdateBtn?: string;
    catalogRemovedBadge?: string;
    catalogConfirmTitle?: string;
    catalogConfirmInstallNote?: string;
    catalogRequiresEnv?: string;
    removedFromCatalog?: string;
  };

  // ── Profiles page ──
  profiles: {
    newProfile: string;
    name: string;
    namePlaceholder: string;
    nameRequired: string;
    nameRule: string;
    invalidName: string;
    cloneFrom: string;
    cloneFromNone: string;
    allProfiles: string;
    noProfiles: string;
    defaultBadge: string;
    hasEnv: string;
    model: string;
    skills: string;
    rename: string;
    editSoul: string;
    soulSection: string;
    soulPlaceholder: string;
    saveSoul: string;
    soulSaved: string;
    openInTerminal: string;
    commandCopied: string;
    copyFailed: string;
    confirmDeleteTitle: string;
    confirmDeleteMessage: string;
    created: string;
    deleted: string;
    renamed: string;
    // Optional keys added for the enriched profiles experience. Non-English
    // locales fall back to the English literal in the component until
    // translated, so these are optional to avoid churning every locale file.
    activeProfile?: string;
    activeBadge?: string;
    setActive?: string;
    activeSet?: string;
    gatewayRunning?: string;
    gatewayStopped?: string;
    gatewayRunningWarning?: string;
    aliasBadge?: string;
    description?: string;
    descriptionPlaceholder?: string;
    noDescription?: string;
    editDescription?: string;
    descriptionSaved?: string;
    reviewBadge?: string;
    unfinishedDelete?: string;
    autoGenerate?: string;
    generating?: string;
    describeFailed?: string;
    distribution?: string;
    advancedOptions?: string;
    cloneAll?: string;
    noSkillsOption?: string;
    descriptionOptional?: string;
    modelOptional?: string;
    modelInherit?: string;
    modelLoading?: string;
    modelNone?: string;
    editModel?: string;
    modelSaved?: string;
    modelSelect?: string;
    actions?: string;
    manageSkills?: string;
    activeSetHint?: string;
  };

  // ── Skills page ──
  skills: {
    title: string;
    searchPlaceholder: string;
    /** Optional — English fallback until translated. */
    loadWhat?: string;
    browseHub?: string;
    createSkill?: string;
    enabledOf: string;
    all: string;
    categories: string;
    filters: string;
    noSkills: string;
    noSkillsMatch: string;
    skillCount: string;
    resultCount: string;
    noDescription: string;
    toolsets: string;
    toolsetLabel: string;
    noToolsetsMatch: string;
    setupNeeded: string;
    disabledForCli: string;
    more: string;
    /** Optional — fall back to English literals until translated. */
    profileSelector?: string;
    currentProfile?: string;
    managingProfile?: string;
  };

  /** Optional while existing locales adopt the Skills-page controls. */
  skillsUi?: {
    browseHub: string;
    learnSkill: string;
    newSkill: string;
    configure: string;
    editNamed: string;
    learnDescription: string;
    localSource: string;
    localSourcePlaceholder: string;
    url: string;
    urlPlaceholder: string;
    additionalSource: string;
    additionalSourcePlaceholder: string;
    cancel: string;
    learnIt: string;
    saved: string;
  };

  /** Optional while existing locales adopt Skills Hub strings. */
  skillsHubUi?: {
    searchFailed: string;
    installing: string;
    installFailed: string;
    updating: string;
    updateFailed: string;
    searchPlaceholder: string;
    search: string;
    updateAll: string;
    running: string;
    done: string;
    dismiss: string;
    starting: string;
    featured: string;
    featuredHint: string;
    emptyHub: string;
    noMatches: string;
    connecting: string;
    resultsFrom: string;
    connectedHubs: string;
    githubRateLimited: string;
    indexUnavailable: string;
    rateLimited: string;
    resultCountOne: string;
    resultCountOther: string;
    timedOut: string;
    openNamed: string;
    installed: string;
    details: string;
    install: string;
    previewFailed: string;
    scanFailed: string;
    previewDescription: string;
    readSkill: string;
    rescan: string;
    securityScan: string;
    files: string;
    emptySkillFile: string;
    sourceLoadFailed: string;
    fetchingAndScanning: string;
    scanPrompt: string;
    installAllowed: string;
    needsConfirmation: string;
    installBlocked: string;
    verdict: string;
    findingsSummaryOne: string;
    findingsSummaryOther: string;
    noRiskyPatterns: string;
    safe: string;
    caution: string;
    dangerous: string;
    trusted: string;
    builtin: string;
    community: string;
  };

  // ── Config page ──
  config: {
    configPath: string;
    filters: string;
    sections: string;
    exportConfig: string;
    importConfig: string;
    resetDefaults: string;
    resetScopeTooltip: string;
    confirmResetScope: string;
    resetScopeToast: string;
    rawYaml: string;
    searchResults: string;
    fields: string;
    noFieldsMatch: string;
    configSaved: string;
    yamlConfigSaved: string;
    failedToSave: string;
    failedToSaveYaml: string;
    failedToLoadRaw: string;
    configImported: string;
    invalidJson: string;
    categories: {
      general: string;
      agent: string;
      terminal: string;
      display: string;
      delegation: string;
      memory: string;
      compression: string;
      security: string;
      browser: string;
      voice: string;
      tts: string;
      stt: string;
      logging: string;
      discord: string;
      auxiliary: string;
    };
  };

  // ── Env / Keys page ──
  env: {
    changesNote: string;
    confirmClearMessage: string;
    confirmClearTitle: string;
    description: string;
    enterValue: string;
    getKey: string;
    hideAdvanced: string;
    hideValue: string;
    keysCount: string;
    llmProviders: string;
    notConfigured: string;
    notSet: string;
    providersConfigured: string;
    replaceCurrentValue: string;
    showAdvanced: string;
    showLess: string;
    showMore: string;
    showValue: string;
    customTitle: string;
    customHint: string;
    customConfigured: string;
    addCustomKey: string;
    customKeyName: string;
    customKeyNamePlaceholder: string;
    add: string;
    invalidKeyName: string;
  };

  // ── OAuth ──
  oauth: {
    title: string;
    providerLogins: string;
    description: string;
    connected: string;
    expired: string;
    notConnected: string;
    runInTerminal: string;
    noProviders: string;
    login: string;
    disconnect: string;
    managedExternally: string;
    copied: string;
    copyCode: string;
    copyFailed: string;
    cli: string;
    copyCliCommand: string;
    connect: string;
    sessionExpires: string;
    sessionExpiredNoError: string;
    initiatingLogin: string;
    exchangingCode: string;
    connectedClosing: string;
    loginFailed: string;
    sessionExpired: string;
    reOpenAuth: string;
    reOpenVerification: string;
    submitCode: string;
    pasteCode: string;
    waitingAuth: string;
    enterCodePrompt: string;
    pkceStep1: string;
    pkceStep2: string;
    pkceStep3: string;
    flowLabels: {
      pkce: string;
      device_code: string;
      external: string;
    };
    expiresIn: string;
  };

  // ── Language switcher ──
  language: {
    switchTo: string;
  };

  // ── Theme switcher ──
  theme: {
    title: string;
    switchTheme: string;
    /** Font-override section (optional — locales fall back to English). */
    fontTitle?: string;
    fontDefault?: string;
    fontDefaultHint?: string;
    fontSans?: string;
    fontSerif?: string;
    fontMono?: string;
  };

  // ── Achievements plugin (plugins/hermes-achievements) ──
  achievements: {
    hero: {
      kicker: string;
      title: string;
      subtitle: string;
      scan_subtitle: string;
    };
    actions: {
      rescan: string;
    };
    stats: {
      unlocked: string;
      unlocked_hint: string;
      discovered: string;
      discovered_hint: string;
      secrets: string;
      secrets_hint: string;
      highest_tier: string;
      highest_tier_hint: string;
      latest: string;
      latest_hint_empty: string;
      none_yet: string;
    };
    state: {
      unlocked: string;
      discovered: string;
      secret: string;
    };
    tier: {
      target: string;
      hidden: string;
      complete: string;
      objective: string;
    };
    progress: {
      hidden: string;
    };
    scan: {
      building_headline: string;
      building_detail: string;
      starting_headline: string;
      progress_detail: string;
      idle_detail: string;
    };
    guide: {
      tiers_header: string;
      secret_header: string;
      secret_body: string;
      scan_status_header: string;
      scan_status_body: string;
      what_scanned_header: string;
      what_scanned_body: string;
    };
    card: {
      share_title: string;
      share_label: string;
      share_text: string;
      how_to_reveal: string;
      what_counts: string;
      evidence_label: string;
      evidence_session_fallback: string;
      no_evidence: string;
    };
    latest: {
      header: string;
    };
    empty: {
      no_secrets_header: string;
      no_secrets_body: string;
    };
    filters: {
      all_categories: string;
      visibility_all: string;
      visibility_unlocked: string;
      visibility_discovered: string;
      visibility_secret: string;
    };
    share: {
      dialog_label: string;
      header: string;
      close: string;
      rendering: string;
      card_alt: string;
      error_generic: string;
      x_title: string;
      x_button: string;
      copy_title: string;
      copy_button: string;
      copied: string;
      download_button: string;
      hint: string;
      clipboard_unsupported: string;
      tweet_text: string;
    };
  };

  // ── Kanban ──
  kanban: {
    loading: string;
    loadFailed: string;
    loadFailedHint: string;
    board: string;
    newBoard: string;
    newBoardTitle: string;
    newBoardDescription: string;
    slug: string;
    slugHint: string;
    displayName: string;
    displayNameHint: string;
    description: string;
    descriptionHint: string;
    icon: string;
    iconHint: string;
    switchAfterCreate: string;
    cancel: string;
    creating: string;
    createBoard: string;
    search: string;
    filterCards: string;
    tenant: string;
    allTenants: string;
    assignee: string;
    allProfiles: string;
    showArchived: string;
    lanesByProfile: string;
    nudgeDispatcher: string;
    refresh: string;
    selected: string;
    complete: string;
    archive: string;
    apply: string;
    clear: string;
    createTask: string;
    noTasks: string;
    unassigned: string;
    needsAssignee?: string;
    needsAssigneeHint?: string;
    untitled: string;
    loadingDetail: string;
    addComment: string;
    comment: string;
    status: string;
    workspace: string;
    skills: string;
    createdBy: string;
    result: string;
    comments: string;
    events: string;
    runHistory: string;
    workerLog: string;
    loadingLog: string;
    noWorkerLog: string;
    noDescription: string;
    noComments: string;
    edit: string;
    save: string;
    dependencies: string;
    parents: string;
    children: string;
    none: string;
    addParent: string;
    addChild: string;
    removeDependency: string;
    block: string;
    unblock: string;
    notifyHomeChannels: string;
    diagnostics: string;
    hide: string;
    show: string;
    attention: string;
    tasksNeedAttention: string;
    taskNeedsAttention: string;
    diagnostic: string;
    open: string;
    close: string;
    reassignTo: string;
    copied: string;
    copyCommand: string;
    reclaim: string;
    reassign: string;
    renderingError: string;
    reloadView: string;
    wsAuthFailed: string;
    markDone: string;
    markArchived: string;
    warning: string;
    phantomIds: string;
    active: string;
    ended: string;
    noProfile: string;
    showAllAttempts: string;
    sendingUpdates: string;
    sendNotifications: string;
    archiveBoardConfirm: string;
    archiveBoardTitle: string;
    boardSwitcherHint: string;
    taskCreatedWarning: string;
    moveFailed: string;
    bulkFailed: string;
    completionBlockedHallucination: string;
    suspectedHallucinatedReferences: string;
    pickProfileFirst: string;
    unblockedMessage: string;
    unblockFailed: string;
    reclaimedMessage: string;
    reclaimFailed: string;
    reassignedMessage: string;
    reassignFailed: string;
    selectForBulk: string;
    clickToEdit: string;
    clickToEditAssignee: string;
    emptyAssignee: string;
    columnLabels: {
      triage: string;
      todo: string;
      scheduled: string;
      ready: string;
      running: string;
      blocked: string;
      done: string;
      archived: string;
    };
    columnHelp: {
      triage: string;
      todo: string;
      scheduled: string;
      ready: string;
      running: string;
      blocked: string;
      done: string;
      archived: string;
    };
    confirmDone: string;
    confirmArchive: string;
    confirmBlocked: string;
    confirmScheduled?: string;
    confirmDoneMany: string;
    confirmArchiveMany: string;
    confirmBlockedMany: string;
    completionSummary: string;
    completionSummaryRequired: string;
    triagePlaceholder: string;
    taskTitlePlaceholder: string;
    specifier: string;
    assigneePlaceholder: string;
    priority: string;
    skillsPlaceholder: string;
    noParent: string;
    workspacePathDir: string;
    workspacePathOptional: string;
    logTruncated: string;
    logAt: string;
    // Optional keys added with the modal create-task dialog, board-settings
    // dialog, and comment workflow hint. Non-English locales fall back to
    // the English literal in the plugin bundle until translated, so these
    // are optional to avoid churning every locale file.
    newTaskTitle?: string;
    taskTitleLabel?: string;
    assigneeLabel?: string;
    assigneeLabelHint?: string;
    skillsLabel?: string;
    skillsLabelHint?: string;
    parentLabel?: string;
    parentLabelHint?: string;
    create?: string;
    boardSettings?: string;
    boardSettingsTitle?: string;
    boardSettingsTitleFor?: string;
    projectDirectoryOverrideHint?: string;
    saving?: string;
    commentHint?: string;
    commentHintTitle?: string;
    // Optional in-app confirm-dialog strings for the trash/delete flow;
    // non-English locales fall back to the English literals in the bundle.
    trash?: {
      confirmTitle?: string;
      confirmManyTitle?: string;
    };
  };

  // ── Channels page: catalog platforms not installed yet ──
  mcpSignIn: {
    kept: (name: string) => string;
    keep: string;
    signOut: string;
    signedOut: (name: string) => string;
  };
  channelsCatalog: {
    title: string;
    hint: string;
    badgeOfficial: string;
    badgeVerified: string;
    disclosure: string;
    lazyInstallsOff: string;
    pluginNeedsPackage: (module: string) => string;
    pluginNotLoaded: string;
    run: string;
    install: string;
    installing: string;
    installed: (title: string) => string;
    installFailed: (title: string) => string;
  };
}
