import type { ErrorCodeKey } from '@/lib/error-surface'
import type { TipId } from '@/lib/tips/catalog'

// health: allow FILE_LINES -- the copy contract for the usage-window plan keys every locale adds (allowance gauges, multiplier/Free chips, the limit card)
// Desktop i18n type contract.
//
// `Translations` is the single source of truth for every translatable string
// surface. Fully translated locale files may satisfy this interface directly;
// partial locales should use `defineLocale()` so missing desktop-only strings
// fall back to English while new keys remain type-checked.
import type { PortalComposerCopy } from './portal-composer-types'
import type { SimplifiedAgentsCopy } from './simplified-agents'
import type { AppTourTranslations } from './types_app_tour'
import type { ApprovalCopy } from './types_approval'
import type { BackupTransferTranslations } from './types_backup_transfer'
import type { BillingTranslations } from './types_billing'
import type { BootTranslations } from './types_boot'
import type { CatalogTranslations } from './types_catalog'
import type { CatalogInstallTranslations } from './types_catalog_install'
import type { ClarifyCopy } from './types_clarify'
import type { CloudBrowserSignInCopy } from './types_cloud_sign_in'
import type { ConnectorAccountsTranslations, ConnectorCardTranslations } from './types_connectors'
import type { CronControlCopy } from './types_cron_control'
import type { DataPolicyErrorCopy } from './types_data_policy'
import type { GatewayGroupOpenCopy, SkillDeepLinkCopy } from './types_deep_links'
import type { ExternalOpenFailedCopy } from './types_external_open'
import type { FirstRunCopy } from './types_first_run'
import type { GatewayAutostartCopy } from './types_gateway_autostart'
import type { GatewayHostTranslations } from './types_gateway_host'
import type { GithubPrLinkCopy } from './types_github_pr'
import type { InboxCopy } from './types_inbox'
import type { LinearIssueLinkCopy } from './types_linear_issue'
import type { MemoryLayersTranslations } from './types_memory_layers'
import type { ModelMenuTranslations } from './types_model_menu'
import type { ModelSettingsTranslations } from './types_model_settings'
import type { NoticeTranslations } from './types_notices'
import type { NotificationSettingsTranslations } from './types_notifications'
import type { OnboardingTranslations } from './types_onboarding'
import type { PersonalitiesTranslations } from './types_personalities'
import type { PluginPreviewAccessTranslations } from './types_plugin_preview_access'
import type {
  DesktopHalfMismatchTranslations,
  PluginUpdateAllTranslations,
  PluginUpdateTranslations
} from './types_plugin_update'
import type { SidebarProjectsTranslations } from './types_projects'
import type { PromptCacheCopy } from './types_prompt_cache'
import type { ReviewContextCopy } from './types_review_context'
import type { RightSidebarTranslations } from './types_right_sidebar'
import type { SandboxCopy } from './types_sandbox'
import type { SharedMetricsTranslations } from './types_shared_metrics'
import type { ThemePickerCopy } from './types_theme_picker'
import type { UninstallSectionTranslations } from './types_uninstall_section'
import type { UpdateChannelCopy } from './types_update_channel'
import type { UpdateWaitCopy } from './types_update_wait'
import type { VersionHistoryTranslations } from './types_version_history'

/** The locales whose catalogs the app bundles: English in the boot graph, the
 *  rest code-split behind `loadBundledCatalog` (`./catalog`). */
export type BundledLocale = 'en' | 'zh' | 'zh-hant' | 'ja' | 'ar' | 'ru' | 'fr' | 'de' | 'es'

/** Any language id the app can render: a bundled locale, or one a plugin /
 *  the backend registered at runtime (`registerAppLocale`). Lowercase
 *  BCP-47-ish (`pl`, `pt-br`). Resolve strings through the registry, never
 *  by indexing a bundled catalog directly. */
export type Locale = string

/** One error-card entry: a short title and one plain sentence. Either may
 *  take the failing provider's display name (falls back to "the AI service"). */
export interface ErrorCardCopy {
  title: string | ((provider: string, model: string) => string)
  body: string | ((provider: string, model: string) => string)
  /** Body when the failure says a retry will not help (`retryable: false`), for a code whose body
   *  otherwise tells the user to retry. */
  bodyNoRetry?: string | ((provider: string, model: string) => string)
}

export type CronRowAction = 'create' | 'pause' | 'remove' | 'resume' | 'update'

export type ToolTitleKey =
  | 'browser_click'
  | 'browser_fill'
  | 'browser_navigate'
  | 'browser_snapshot'
  | 'browser_take_screenshot'
  | 'browser_type'
  | 'clarify'
  | 'cronjob'
  | 'edit_file'
  | 'execute_code'
  | 'image_generate'
  | 'list_files'
  | 'memory'
  | 'patch'
  | 'read_file'
  | 'search_files'
  | 'session_search_recall'
  | 'terminal'
  | 'todo'
  | 'vision_analyze'
  | 'web_extract'
  | 'web_search'
  | 'write_file'

interface ToolTitleCopy {
  done: string
  /** The row's title when its own status is an error (never the completed wording). */
  failed?: string
  pending: string
  pendingAction: string
}

interface ModeOptionCopy {
  label: string
  description: string
}

export interface Translations extends NoticeTranslations, BillingTranslations {
  simplifiedAgents: SimplifiedAgentsCopy
  /** Shared-metrics consent: first-run dialog + Settings › Safety toggles. */
  sharedMetrics: SharedMetricsTranslations
  /** A profile a plugin runs in a sandbox: its planned start, restart and stop. */
  sandbox: SandboxCopy
  /** This computer's gateway login service: onboarding checkbox + Settings row. */
  gatewayAutostart: GatewayAutostartCopy
  appTour: AppTourTranslations
  inbox: InboxCopy
  firstRun: FirstRunCopy
  externalOpenFailed: ExternalOpenFailedCopy
  githubPrLink: GithubPrLinkCopy
  linearIssueLink: LinearIssueLinkCopy
  intro: {
    stock: Record<string, string[]>
    custom: (label: string) => string[]
  }
  connectors: ConnectorCardTranslations
  catalog: CatalogTranslations
  connectorsPage: {
    title: string
    searchPlaceholder: (count: number) => string
    filterCategory: string
    categoryAll: string
    uncategorised: string
    residencyLocal: string
    segment: {
      all: string
      available: string
      connected: string
      off: string
    }
    group: {
      connected: string
      connectedNote: string
      available: string
      off: string
      offNote: string
    }
    card: {
      kindManaged: string
      kindCustom: string
      kindPlugin: (plugin: string) => string
      inCatalog: string
      open: (name: string) => string
      turnServerOn: (name: string) => string
      turnServerOff: (name: string) => string
      state: {
        accessExpired: string
        available: string
        connected: string
        connecting: string
        connectionUnknown: string
        couldNotConnect: string
        offByYourOrganisation: string
        offForYou: string
        serverConnecting: string
        serverError: string
        serverNeedsAuth: string
        serverOff: string
        serverOn: string
        serverOnUnused: string
      }
      fact: {
        tools: (count: number) => string
        toolsOff: (count: number) => string
        toolsOn: (count: number) => string
        toolsSomeOn: (total: number, on: number) => string
      }
      verb: {
        authenticate: string
        connect: string
        openLogs: string
        reconnect: string
        stopWaiting: string
        tryAgain: string
        turnBackOn: string
      }
      reason: {
        finishSignIn: string
        reconnect: string
        serverError: string
        serverNeedsAuth: string
      }
    }
    page: {
      loading: string
      emptyTitle: string
      noMatchTitle: string
      noMatchBody: string
      clearSearch: string
      hostedFailedTitle: string
      hostedFailedBody: string
      retry: string
      matchesElsewhere: (count: number) => string
      showAllMatches: string
      segmentNoMatch: (segment: string) => string
      freeTierNote: string
      signInLine: string
      signIn: string
      managedUnavailable: string
      writeFailed: string
      refreshFailed: string
      disconnectNoAccount: string
      disconnectRefused: string
    }
    add: {
      action: string
      title: string
      hint: string
      pasteLabel: string
      pastePlaceholder: string
      pasteNoMatch: string
      name: string
      nameTaken: string
      type: string
      typeStdio: string
      typeHttp: string
      command: string
      args: string
      addArg: string
      envVars: string
      addEnvVar: string
      passthrough: string
      addPassthrough: string
      cwd: string
      url: string
      headers: string
      addHeader: string
      auth: string
      authNone: string
      authOauth: string
      authBearer: string
      keyPlaceholder: string
      valuePlaceholder: string
      removeRow: string
      editJson: string
      saveFailed: string
    }
    dialog: {
      disconnect: string
      disconnectTitle: (name: string) => string
      disconnectBody: string
      menuRefreshTools: string
      moreActions: string
      removeServerTitle: (name: string) => string
      removeServerBody: string
      appSwitch: (name: string) => string
      providedByPlugin: (plugin: string) => string
      openPlugins: string
      nousLine: string
      rulesReadOnly: string
      rulesAppOff: (name: string) => string
      rulesSignIn: string
      orgNote: (count: number) => string
      orgLink: string
      connectEnded: string
      connectOpenAgain: string
      tokensPerCall: string
      usesPerMonth: string
      advanced: string
      advancedHint: string
    }
    accounts: ConnectorAccountsTranslations
    tools: {
      title: string
      summaryTitle: (name: string) => string
      summaryPreviewTitle: (name: string) => string
      summaryCount: (count: number) => string
      summaryAllTools: string
      summaryOther: string
      allToolsSwitch: string
      summaryAllOn: string
      summarySomeOn: (on: number, total: number) => string
      summaryOff: string
      showAllTools: (count: number) => string
      showSummary: string
      facetSwitch: (facet: string) => string
      moreHints: (count: number) => string
      staleSignIn: string
      searchCountPlaceholder: (count: number) => string
      toolList: (name: string) => string
      categorySelect: (count: number) => string
      showDeprecated: (count: number) => string
      hideDeprecated: (count: number) => string
      quickReadOnly: string
      quickNoDestructive: string
      quickEverythingOn: string
      lockedHint: string
      turnToolOn: (tool: string) => string
      turnToolOff: (tool: string) => string
      showDetails: (tool: string) => string
      hideDetails: (tool: string) => string
      noMatch: string
      loading: string
      unavailableLine: string
      needsAuthTitle: (name: string) => string
      needsAuthBody: string
      retry: string
      goneTitle: (name: string) => string
      goneBody: string
      remove: string
      offTitle: (name: string) => string
      offBody: string
      signedOutTitle: string
      signedOutBody: string
      conflictTitle: string
      conflictBody: (theyOff: number, theyOn: number) => string
      conflictReload: string
      conflictSave: string
      saveFailed: string
      footerDirty: (off: number, backOn: number) => string
      discard: string
      save: string
      saving: string
    }
    vocabulary: Record<
      | 'facetDestructive'
      | 'facetRead'
      | 'facetUnclassified'
      | 'facetWrite'
      | 'hintCreate'
      | 'hintDelete'
      | 'hintDestructive'
      | 'hintIdempotent'
      | 'hintOpenWorld'
      | 'hintReadOnly'
      | 'hintUpdate',
      { label: string; long: string }
    >
  }
  sessionImport: {
    title: string
    subtitle: string
    action: string
    readingFrom: string
    connectedComputer: string
    destination: string
    all: string
    search: string
    scanning: string
    scanError: string
    scanHelp: string
    empty: string
    emptyHelp: string
    noMatches: string
    searchHelp: string
    skipped: string
    more: string
    messages: string
    choose: string
    chooseHelp: string
    previewLoading: string
    previewError: string
    previewHelp: string
    previewLimit: string
    you: string
    snapshot: string
    copyNotice: string
    importing: string
    open: string
    continue: string
    importError: string
  }
  common: {
    moreActions: string
    apply: string
    invert: string
    randomArtwork: string
    scrollTabsLeft: string
    scrollTabsRight: string
    zoomIn: string
    zoomOut: string
    back: string
    save: string
    saving: string
    cancel: string
    change: string
    choose: string
    clear: string
    close: string
    collapse: string
    confirm: string
    connect: string
    connecting: string
    continue: string
    bots: string
    copied: string
    copy: string
    copyFailed: string
    delete: string
    docs: string
    done: string
    error: string
    expand: string
    failed: string
    formatJson: string
    free: string
    loading: string
    notSet: string
    refresh: string
    remove: string
    replace: string
    retry: string
    run: string
    send: string
    set: string
    skip: string
    /** Read by screen readers only: the name of a list of completions beside a text field. */
    suggestions: string
    update: string
    tryHint: (term: string) => string
    on: string
    off: string
  }

  /** The chat stage's floating agent identity chip (HADESK-397). */
  chatAgentChip: {
    hideAgentName: string
    showAgentName: string
  }

  fileMenu: {
    revealFinder: string
    revealExplorer: string
    revealFileManager: string
    revealInSidebar: string
    copyPath: string
    copyRelativePath: string
    download: string
    downloadSaved: string
    downloadFailed: string
    openAudioFile: string
    openVideoFile: string
    openName: (name: string) => string
    couldntFetch: (name: string) => string
    rename: string
    delete: string
    renameTitle: string
    renameLabel: string
    deleteTitle: (name: string) => string
    deleteBody: string
    pathCopied: string
    revealMissing: string
    revealUnavailable: string
  }

  boot: BootTranslations

  notifications: {
    region: string
    providerAuth: {
      signInExpired: (provider: string) => string
    }
    hide: string
    show: string
    more: (count: number) => string
    clearAll: string
    dismiss: string
    details: string
    copyDetail: string
    compressDeferredDone: string
    copyDetailFailed: string
    backendOutOfDateTitle: string
    backendOutOfDateMessage: string
    desktopOutOfDateTitle: string
    desktopOutOfDateMessage: string
    updateDesktopApp: string
    installMethodUnsupportedTitle: string
    updateHermes: string
    updateReadyTitle: string
    updateReadyMessage: (count: number) => string
    updateReadyMessageUnknown: string
    updateReadyMessageAppInstaller: string
    seeWhatsNew: string
    mcp: {
      needsAuthTitle: string
      needsAuthMessage: (name: string) => string
      errorTitle: string
      errorMessage: (name: string) => string
      signIn: string
      view: string
      disable: string
      disabledMessage: (name: string) => string
      disableFailed: (name: string) => string
    }
    configIssues: {
      title: string
      message: (count: number) => string
    }
    errors: {
      elevenLabsNeedsKey: string
      noSttProvider: string
      elevenLabsRejectedKey: string
      diskFull: string
      storageFailure: string
      gatewayAuthFailed: string
      methodNotAllowed: string
      microphonePermission: string
      tooLarge: string
      errorPage: (status: null | number) => string
      openaiRejectedApiKey: string
      openaiTtsNeedsKey: string
      codeSkewRestartRequired: string
      rpcOutOfSync: string
      gatewayNoReply: string
      gatewayDisconnected: string
      gatewayConnectionChanged: string
      gatewayNotConnected: string
      gatewayUnreachable: string
      gatewayRestarting: string
      restartHermesFailed: string
    }
    actions: {
      restartHermes: string
      openKeys: string
      openGateways: string
      openMaintenance: string
      undoArchive: string
    }
    voice: {
      configureSpeechToText: string
      couldNotStartSession: string
      /** Auto's engine refused to start; the call moved to `next`. */
      autoFallback: (engine: string, vendor: string, next: string) => string
      /** A live call moved off the subscription onto the API key. */
      authFallbackQuota: (engine: string, account: string, vendor: string) => string
      authFallbackRefused: (engine: string, account: string, vendor: string) => string
      /** The plan (`fromKey` false) or the API key could not take the call (refused it, ran out, or
       *  was unavailable or unreachable; the notice detail says which) and Auto moved it to Nous. */
      authFallbackToNous: (engine: string, account: string, vendor: string, fromKey: boolean) => string
      /** A chosen engine's subscription call was refused and nothing took over. */
      subscriptionRefused: (engine: string, account: string, vendor: string, hasKey: boolean) => string
      useApiKey: (vendor: string) => string
      microphoneAccessDenied: string
      microphoneConstraintsUnsupported: string
      microphoneFailed: string
      microphoneInUse: string
      microphoneNeedsHttps: string
      microphonePermissionDenied: string
      microphoneBlockedByWindows: string
      microphoneStartFailed: string
      microphoneUnsupported: string
      noMicrophone: string
      chosenMicrophoneMissing: (name: string) => string
      noSpeechDetected: string
      playbackFailed: string
      ackCode: string
      ackDefault: string
      /** Said when words spoken mid-task join the running turn. */
      ackSteer: string
      ackWeb: string
      promptApproval: (what: string) => string
      promptChoices: (list: string) => string
      promptNotChosen: string
      fullAnswerInChat: string
      /** Progress lines: plain words for where the task is, never a tool's name. Each kind has a
       *  second line (`…Later`) for the next one, so the same words never come twice in a row. */
      progressCode: string
      progressCodeLater: string
      progressDefault: string
      progressDefaultLater: string
      progressRead: string
      progressReadLater: string
      progressSearch: string
      progressSearchLater: string
      speechFailed: (provider: string) => string
      speechKeyRejected: (provider: string) => string
      speechProviderUnknown: string
      speechUnavailable: string
      recordingFailed: string
      sayStopToEnd: (phrase: string) => string
      transcriptionFailed: string
      transcriptionUnavailable: string
      tryRecordingAgain: string
      unavailable: string
      liveEnded: string
      liveEndedConnectionLost: string
      liveEndedClosed: string
      liveEndedSessionLimit: string
      liveCallAgain: string
      liveError: string
      liveDelegationFailed: string
      liveUnavailable: (reason: string) => string
    }
    // Native OS notification copy (titles + generic fallback bodies). Dynamic
    // bodies (the agent's reply, a command, an error) are passed through raw.
    native: {
      approvalTitle: string
      approvalTitleNamed: (session: string) => string
      approveAction: string
      rejectAction: string
      accessTitle: string
      accessTitleNamed: (session: string) => string
      accessReadBody: (folder: string) => string
      accessReadWriteBody: (folder: string) => string
      networkTitle: string
      networkTitleNamed: (session: string) => string
      scheduleTitle: string
      scheduleTitleNamed: (session: string) => string
      scheduleEditTitle: string
      scheduleEditTitleNamed: (session: string) => string
      spendTitle: string
      spendTitleNamed: (session: string) => string
      allowAction: string
      denyAction: string
      inputTitle: string
      inputTitleNamed: (session: string) => string
      inputBody: string
      turnDoneTitle: string
      turnDoneBody: string
      turnErrorTitle: string
      backgroundDoneTitle: string
      backgroundFailedTitle: string
      creditsTitle: string
    }
  }

  sendDiagnostics: {
    title: string
    privacyNotice: string
    upload: string
    uploading: string
    cancel: string
    close: string
    copyLink: string
    uploadIdFallback: (id: string) => string
    doneTitle: string
    doneDescription: string
    failedTitle: string
    failedHint: string
    handoffLead: string
    links: {
      discord: string
      github: string
      portal: string
    }
  }

  titlebar: {
    hideSidebar: string
    showSidebar: string
    search: string
    searchTitle: string
    swapSidebarSides: string
    hideRightSidebar: string
    showRightSidebar: string
    unreadSessions: (count: number) => string
    muteHaptics: string
    unmuteHaptics: string
    openSettings: string
    openStarmap: string
    enterHud: string
    exitHud: string
    resetHudLayout: string
    layoutEditor: string
    layoutEditorTitle: (modifier: string) => string
  }

  keybinds: {
    title: string
    subtitle: (open: string) => string
    search: string
    rebind: string
    reset: string
    resetAll: string
    clear: string
    pressKey: string
    set: string
    conflictWith: (label: string) => string
    categories: Record<string, string>
    actions: Record<string, string>
  }

  // Find-in-page bar (⌘F). `close` reuses common.close.
  findInPage: {
    next: string
    previous: string
  }

  language: {
    label: string
    description: string
    saving: string
    saveError: string
    switchTo: string
    searchPlaceholder: string
    noResults: string
  }

  settings: {
    subpages: Record<string, string>
    closeSettings: string
    noMatchingAgents: string
    exportConfig: string
    importConfig: string
    resetToDefaults: string
    resetConfirm: string
    exportFailed: string
    resetFailed: string
    pluginPages: Record<'agentSettings' | 'blurb' | 'empty' | 'manage' | 'missing', string> & {
      pageCount: (n: number) => string
    }
    nav: {
      providers: string
      providerAccounts: string
      providerApiKeys: string
      providerCustomEndpoints: string
      providerLocalModels: string
      gateway: string
      apiKeys: string
      keybinds: string
      keysTools: string
      keysSettings: string
      keysCustom: string
      mcp: string
      archivedChats: string
      sessions: string
      usage: string
      system: string
      backup: string
      backupOnly: string
      about: string
      billing: string
      notifications: string
      vault: string
      plugins: string
      backupDescription: string
      apiKeysDescription: string
      pluginsDescription: string
    }
    plugins: {
      title: string
      openFolder: string
      rescan: string
      reveal: string
      failed: string
      kinds: { bundled: string; disk: string; runtime: string }
      installModal: {
        runInBackground: string
        installFromGit: string
        reviewRepository: string
        repoPlaceholder: string
        title: string
        description: string
        repoLabel: string
        verified: string
        unverified: string
        reviewedByNous: string
        installsAndEnables: (profile: string) => string
        installsOnly: (profile: string) => string
        advanced: string
        versionLabel: string
        reviewedPin: (sha: string) => string
        latestCommit: string
        sourceMoved: (sha: string) => string
        legacyBackendConfirm: string
        installAnyway: string
        partialInstall: (sha: string) => string
        nothingToInstall: string
        includesHeading: string
        agentLabel: string
        desktopLabel: string
        profileLabel: string
        agentTargetLocal: (profile: string, dir: string) => string
        agentTargetRemote: (profile: string) => string
        toolsConnected: (n: number) => string
        skillsReady: (names: string[]) => string
        nextChat: string
        serverNotConnected: (server: string, reason: string) => string
        missingEnvAction: string
        alreadyInstalled: (name: string) => string
        desktopTarget: string
        desktopTargetFromPackage: string
        desktopOnlyNote: string
        insecureWarning: string
        securityIntro: string
        sourceHeading: string
        viewRepository: string
        viewPluginFiles: string
        enableAgent: string
        forceReinstall: string
        pinToCommit: string
        pinToCommitPlaceholder: string
        pinToCommitHint: string
        pinToCommitInvalid: string
        install: string
        installing: string
        probing: string
        probeUnavailable: string
        desktopUnavailable: string
        selectComponent: string
        agentSuccess: (name: string) => string
        desktopSuccess: (name: string) => string
        agentFailed: string
        installUncertain: string
        desktopFailed: string
        missingEnv: (name: string, vars: string) => string
      }
    }
    vault: {
      title: string
      blurb: string
      count: (n: number) => string
      loadFailed: string
      empty: string
      emptyDesc: string
      add: string
      addTitle: string
      addDescription: string
      added: string
      adding: string
      addConfirm: string
      kindField: string
      kinds: Record<'address' | 'login' | 'payment', string>
      labelField: string
      labelPlaceholder: string
      labelRequired: string
      originField: string
      originPlaceholder: string
      originPlaceholderCheckout: string
      originInvalid: string
      identifierTypeField: string
      identifierTypes: Record<'email' | 'phone' | 'username', string>
      identifierField: string
      identifierShown: (identifier: string) => string
      passwordField: string
      loginFieldsRequired: string
      cardNumberField: string
      cardNameField: string
      expMonthField: string
      expYearField: string
      cvcField: string
      postalField: string
      addressLine1Field: string
      addressLine2Field: string
      cityField: string
      stateField: string
      countryField: string
      optional: string
      createdOn: (date: string) => string
      deleteAction: string
      editAction: string
      editTitle: string
      editDescription: string
      editConfirm: string
      saving: string
      updated: string
      keepSecretPlaceholder: string
      editOutdated: string
      editUnsupported: string
      otpField: string
      otpPlaceholder: string
      otpHint: string
      twoFactorBadge: string
      deleteTitle: string
      deleteDescription: (label: string) => string
      deleteConfirm: string
      sources: {
        title: string
        blurb: string
        toggleFailed: string
        notInstalled: (name: string) => string
        disabledDesc: string
        lockedDesc: string
        unlockedDesc: string
        statusLocked: string
        statusNotDetected: string
        statusOff: string
        statusUnlocked: string
        unlock: string
        unlocking: string
        lock: string
        unlocked: (name: string) => string
        unlockTitle: (name: string) => string
        unlockDescription: string
        masterPasswordPlaceholder: string
      }
    }
    notifications: NotificationSettingsTranslations
    sections: Record<string, string>
    searchPlaceholder: Record<'about' | 'config' | 'gateway' | 'keys' | 'mcp' | 'sessions', string>
    modeOptions: Record<'light' | 'dark' | 'system', ModeOptionCopy>
    appearance: {
      redesign: {
        toolViewTitle: string
        toolViewDesc: string
        product: string
        introSplashTitle: string
        embedsTitle: string
      }
      fromVSCodeMarketplace: string
      noThemesMatch: (query: string) => string
      noBackground: string
      scrollBackgroundsLeft: string
      scrollBackgroundsRight: string
      title: string
      intro: string
      colorMode: string
      colorModeDesc: string
      toolViewTitle: string
      toolViewDesc: string
      hideCodeDiffsTitle: string
      hideCodeDiffsDesc: string
      hideThreadTimelineTitle: string
      hideThreadTimelineDesc: string
      reasoningCollapsedTitle: string
      reasoningCollapsedDesc: string
      turnWorkFoldTitle: string
      turnWorkFoldDesc: string
      chatTextScaleTitle: string
      chatTextScaleDesc: string
      uiScaleTitle: string
      uiScaleDesc: (percent: number) => string
      sessionDensityTitle: string
      sessionDensityDesc: string
      sessionDensityCompact: string
      sessionDensityComfortable: string
      sessionDensityDetailed: string
      tabStripTitle: string
      tabStripDesc: string
      tabStripAuto: string
      tabStripAlways: string
      tabStripNever: string
      appActionsTitle: string
      appActionsDesc: string
      appActionsLeft: string
      appActionsRight: string
      terminalFontTitle: string
      terminalFontDesc: string
      terminalFontPlaceholder: string
      terminalFontPreview: string
      terminalFontReset: string
      chatFontTitle: string
      chatFontDesc: string
      chatFontPlaceholder: string
      chatFontPreview: string
      chatFontSample: string
      chatFontReset: string
      translucencyTitle: string
      translucencyDesc: string
      translucencyGlassDesc: string
      translucencyModeClear: string
      translucencyModeGlass: string
      translucencyTintTitle: string
      translucencyFadeTitle: string
      translucencyFrostTitle: string
      translucencyFrost: {
        'under-window': string
        popover: string
        titlebar: string
        header: string
      }
      translucencyScopeTitle: string
      translucencyScope: {
        window: string
        sidebar: string
      }
      backdropTitle: string
      backdropDesc: string
      edgeHoverRevealTitle: string
      edgeHoverRevealDesc: string
      composerAutopredictTitle: string
      composerAutopredictDesc: string
      userBubbleTitle: string
      userBubbleDesc: string
      textDirectionTitle: string
      textDirectionDesc: string
      textDirection: { auto: string; rtl: string; ltr: string }
      introSplashTitle: string
      introSplashDesc: string
      modelPricingTitle: string
      modelPricingDesc: string
      reactionsTitle: string
      reactionsDesc: string
      tipsTitle: string
      tipsDesc: string
      tipsReset: (count: number) => string
      toursTitle: string
      toursDesc: string
      composerPopoutTitle: string
      composerPopoutDesc: string
      fileBrowserTitle: string
      fileBrowserDesc: string
      vibeHeartsTitle: string
      vibeHeartsDesc: string
      embedsTitle: string
      embedsDesc: string
      embedsAsk: string
      embedsAlways: string
      embedsOff: string
      embedsReset: (count: number) => string
      resumeLastSessionTitle: string
      resumeLastSessionDesc: string
      product: string
      productDesc: string
      technical: string
      technicalDesc: string
      themeTitle: string
      themeDesc: string
      themeSearchPlaceholder: string
      themeProfileNote: (profile: string) => string
      installTitle: string
      installDesc: string
      installPlaceholder: string
      installButton: string
      installing: string
      installError: string
      installed: (name: string) => string
      removeTheme: string
      importedBadge: string
      pet: {
        title: string
        intro: string
        restartHint: string
        scaleTitle: string
        scaleDesc: string
        roamTitle: string
        roamDesc: string
        chooseTitle: string
        chooseDesc: string
        searchPlaceholder: string
        unreachable: string
        noMatch: (query: string) => string
        installedTag: string
        generatedTag: string
        countCapped: (cap: number, total: number) => string
        count: (n: number) => string
        uninstall: (name: string) => string
        delete: (name: string) => string
        deleteTitle: (name: string) => string
        deleteBody: string
        deleteConfirm: string
        rename: (name: string) => string
        renameTitle: string
        renamePlaceholder: string
        renameSave: string
        exportPet: (name: string) => string
        adoptFailed: (slug: string) => string
        uninstallFailed: (slug: string) => string
        renameFailed: (slug: string) => string
        exportFailed: (slug: string) => string
        noneAvailable: string
        turnOnFailed: string
        turnOffFailed: string
      }
    }
    fieldLabels: Record<string, string>
    fieldDescriptions: Record<string, string>
    uninstallSection: UninstallSectionTranslations
    backup: BackupTransferTranslations
    memoryLayers: MemoryLayersTranslations
    memoryProvider: {
      waitingForConsent: string
      leaveBlank: string
      set: string
      loadFailed: (error: string) => string
      loadingSettings: string
      settingsFor: (label: string) => string
      fullConfig: string
      savedTitle: (label: string) => string
      savedMessage: string
      saveFailed: (label: string) => string
      configTitle: (label: string) => string
      configDesc: (label: string, profile: string) => string
      configReference: (label: string) => string
      saveChanges: string
    }
    personalities: PersonalitiesTranslations
    customEndpoints: {
      active: string
      apiKeySet: string
      use: string
      editTitle: string
      addTitle: string
      fields: {
        name: string
        providerId: string
        endpointUrl: string
        defaultModel: string
        context: string
        apiKey: string
        apiKeyNewPlaceholder: string
        apiKeyPlaceholder: string
        useNewChats: string
        discoverModels: string
      }
      test: string
      save: string
      newEndpoint: string
      apiMode: string
      autoDetect: string
      couldNotLoad: string
      endpointSaved: string
      saveFailed: string
      endpointReachable: string
      endpointReachableTransport: (transport: string) => string
      endpointReachableModels: (reachable: string, count: number) => string
      endpointValidationFailed: string
      validationFailed: string
      activationFailed: string
      deleteConfirm: (name: string) => string
      deleteFailed: string
      title: string
      deleteEndpoint: string
      emptyDescription: string
      emptyTitle: string
      namePlaceholder: string
      contextPlaceholder: string
    }
    computerUse: {
      accessibility: string
      screenRecording: string
      driverHealth: string
      checkingStatus: string
      unsupportedOnPlatform: (platform: string) => string
      installBackend: string
      grantsNote: string
      recheck: string
      readyNote: string
    }
    about: {
      updates: string
      channel: UpdateChannelCopy
      prestageTitle: string
      prestageDesc: string
      prestageFailed: string
    }
    config: {
      minimizeToTrayTitle: string
      minimizeToTrayDesc: string
      minimizeToTrayUnavailable: string
      none: string
      noneParen: string
      builtinEngine: string
      builtinOnly: string
      notSet: string
      commaSeparated: string
      searchPlaceholder: string
      noResults: string
      systemDefault: string
      loading: string
      emptyTitle: string
      emptyDesc: string
      failedLoad: string
      autosaveFailed: string
      imported: string
      invalidJson: string
      toolsetsWipeConfirm: string
      keepAwakeTitle: string
      keepAwakeDesc: string
      keepAwakeOff: string
      keepAwakeWhileWorking: string
      keepAwakeAlways: string
      disableF12Title: string
      disableF12Desc: string
      alwaysExternalLinksTitle: string
      alwaysExternalLinksDesc: string
      attachmentSizeTitle: string
      attachmentSizeDesc: string
      attachmentSizeUnit: string
      attachmentSizeLabel: string
      voiceShortcutHintTitle: string
      voiceShortcutHintDesc: string
      desktopReadAloudTitle: string
      desktopReadAloudDesc: string
      showOptions: string
    }
    hudModifier: {
      title: string
      description: string
      permission: string
      unavailable: string
      missingHelper: string
      unsupportedSession: string
    }
    screenshot: {
      enabledTitle: string
      enabledDesc: string
      statusTitle: string
      checking: string
      disabled: string
      starting: string
      ready: string
      inputPermission: string
      screenPermission: string
      openSettings: string
      retry: string
      unavailable: string
      errorTitle: string
      loadFailed: string
      saveFailed: string
      permissionFailed: string
      captureFailed: string
      contextChanged: string
    }
    quickEntry: {
      enabledTitle: string
      enabledDesc: string
      shortcutTitle: string
      shortcutDesc: string
      active: string
      takenBy: string
      invalidShortcut: string
      ask: string
      disconnected: string
      sendTo: string
      targetSession: string
      currentChat: string
      newSession: string
      captureExpired: string
      unconfirmed: string
      sendFailed: string
      wrongChat: string
      attachWindow: string
      windowSearch: string
      windowNone: string
      windowRemove: string
      windowCaptureFailed: string
      windowExpired: string
      windowPermission: string
      windowOwnerUnavailable: string
      windowX11FrameUnavailable: string
      windowX11Unavailable: string
      windowListFailed: string
      windowReattach: string
    }
    credentials: {
      pasteKey: string
      pasteLabelKey: (label: string) => string
      optional: string
      enterValueFirst: string
      couldNotSave: string
      remove: string
      getKey: string
      saving: string
    }
    envActions: {
      actions: string
      manageInKeys: string
      docs: string
      hideValue: string
      revealValue: string
      replace: string
      set: string
      clear: string
    }
    // v2 multi-connection registry: Settings → Connections.
    connections: {
      title: string
      intro: string
      stagedNote: string
      launchModeTitle: string
      launchModeDesc: string
      searchPlaceholder: string
      noSearchResults: string
      loadFailed: string
      currentPill: string
      primaryPill: string
      managedPill: string
      addConnection: string
      editConnection: string
      removeConnection: string
      removeConfirmTitle: string
      removeConfirmDesc: (label: string) => string
      makePrimary: string
      testConnection: string
      testOk: string
      testFailed: string
      saveFailed: string
      removeFailed: string
      updateAll: string
      updateAllRunning: string
      updateAllDone: string
      updateAllFailed: string
      updateAllConfirmTitle: string
      updateAllConfirmDesc: string
      updateSkippedCloud: string
      updateSkippedRunningWork: string
      updateSkippedTargetChanged: string
      updateUpToDate: string
      updateAvailableShort: string
      updateAllNothing: string
      /** Update all lists an instance it could not check, and leaves it alone. */
      updateAllUnknown: string
      kindLocal: string
      kindRemote: string
      kindCloud: string
      kindSsh: string
      kindLocalDesc: string
      kindRemoteDesc: string
      kindCloudDesc: string
      kindSshDesc: string
      labelTitle: string
      labelDesc: string
      labelPlaceholder: string
      urlTitle: string
      sshHostTitle: string
      headersTitle: string
      headersDesc: string
      headerValuePlaceholder: string
      headerValueSaved: string
      headerAdd: string
      headerRemove: string
      duplicateLocal: string
      duplicateUrl: (label: string) => string
      duplicateSsh: (label: string) => string
      sameBackendHint: (label: string) => string
      localAddHint: string
      cloudAddHint: string
      save: string
      saving: string
      cancel: string
      empty: string
    }
    managedUpdates: {
      title: string
      intro: string
      sshConnection: string
      update: string
      updating: string
      progress: string
      updated: string
      partial: string
      refused: string
      failed: string
      alreadyRunning: string
      receipt: (id: string, outcome: string) => string
      receiptVersions: (pre: string, post: string) => string
      scopesRestored: (profiles: string) => string
      scopeNotRestored: (profile: string, error: string) => string
    }
    gateway: CloudBrowserSignInCopy & GatewayHostTranslations & {
      loading: string
      title: string
      envOverride: string
      intro: string
      envOverrideTitle: string
      envOverrideDesc: string
      modeTitle: string
      localTitle: string
      localDesc: string
      remoteTitle: string
      remoteDesc: string
      remoteAuthHint: string
      cloudTitle: string
      cloudDesc: string
      cloudConnectFailed: string
      cloudSignInFailed: string
      remoteUrlTitle: string
      remoteUrlDesc: string
      probing: string
      probeError: string
      signedIn: string
      signIn: string
      signOut: string
      signInWith: (provider: string) => string
      authTitle: string
      authSignedInPassword: string
      authSignedInOauth: string
      authNeedsPassword: string
      authNeedsOauth: (provider: string) => string
      tokenTitle: string
      tokenDesc: string
      existingToken: (value: string) => string
      savedToken: string
      pasteSessionToken: string
      plainTextConfirmTitle: string
      plainTextConfirmDesc: string
      plainTextConfirmAction: string
      plainTextStoredTitle: string
      plainTextStoredDesc: string
      keychainEncryptionTitle: string
      keychainEncryptionDesc: string
      keychainEncryptionFailed: string
      testRemote: string
      saveForRestart: string
      saveAndReconnect: string
      diagnostics: string
      diagnosticsDesc: string
      openLogs: string
      incompleteTitle: string
      incompleteSignIn: string
      incompleteToken: string
      incompleteSignInTest: string
      incompleteTokenTest: string
      enterUrlFirst: string
      restartingTitle: string
      savedTitle: string
      restartingMessage: string
      savedMessage: string
      connectedTo: (baseUrl: string, version?: string) => string
      reachableTitle: string
      signedOutTitle: string
      signOutUnconfirmed: string
      signedOutMessage: string
      failedLoad: string
      signInFailed: string
      signOutFailed: string
      testFailed: string
      applyFailed: string
      saveFailed: string
      sshTitle: string
      sshDesc: string
      sshTrustHint: string
      sshHostTitle: string
      sshHostDesc: string
      sshHostPick: string
      sshHostPickTitle: string
      sshHostPickDesc: string
      sshHostCustom: string
      sshUserTitle: string
      sshUserDesc: string
      sshUserPlaceholder: string
      sshPortTitle: string
      sshPortDesc: string
      sshKeyTitle: string
      sshKeyDesc: string
      sshHermesPathTitle: string
      sshHermesPathDesc: string
      sshHermesPathPlaceholder: string
      sshTestConnection: string
      sshConnect: string
      sshButtonsHint: string
      sshReachable: (host: string, platform: string) => string
      sshIncompleteHost: string
      sshErrUnreachable: string
      sshErrAuth: string
      sshErrHostKey: string
      sshErrNotInstalled: string
      sshErrPlatform: string
      sshRetryPaused: (seconds: number) => string
      sshErrTimeout: string
      sshErrUpdateRequired: string
      sshErrInteractiveAuth: string
      sshErrUnknown: string
    }
    keys: {
      loading: string
      failedLoad: string
      empty: string
      customTitle: string
      customHint: string
      addCustomKey: string
      customKeyName: string
      customKeyNamePlaceholder: string
      customKeyExists: string
      invalidKeyName: string
      add: string
    }
    search: {
      placeholder: string
      pill: string
      menuPlaceholder: string
      menuLabel: string
      appearancePlaceholder: string
      advancedPlaceholder: string
      noResults: (query: string) => string
      searchAll: string
      agentPrefix: string
    }
    profileScope: {
      appliesTo: string
      editsProfile: (profile: string) => string
    }
    mcp: {
      loading: string
      invalidJson: string
      saveFailed: string
      removeFailed: string
      reloadFailed: string
      savedTitle: string
      savedMessage: (name: string) => string
      disabled: string
      name: string
      serverJson: string
      remove: string
      test: string
      capabilitySummary: (tools: number, prompts: number, resources: number) => string
      costTokens: (tokens: string) => string
      usage30d: (uses: string) => string
      statusConnecting: string
      statusNeedsAuth: string
      statusError: string
      statusOff: string
      allServers: string
      authenticatedTitle: string
      authenticatedMessage: (server: string, count: number) => string
      authenticate: string
      signInKept: (server: string) => string
      keepSignIn: string
      signedOut: (server: string) => string
      noOutput: string
      deepLinkTitle: string
      deepLinkDescription: string
      deepLinkStdioWarning: string
      deepLinkConfirm: string
      deepLinkNameInvalid: string
      deepLinkNameConflict: (name: string) => string
      deepLinkErrorTitle: string
      deepLinkErrorName: string
      deepLinkErrorConfig: string
      deepLinkErrorShape: string
      deepLinkErrorUrl: string
      deepLinkErrorTooLarge: string
    }
    model: ModelSettingsTranslations
    localModels: {
      connectionChanged: string
      title: string
      runtimeTitle: string
      runtimeReady: (backend: string) => string
      serverRunning: string
      runtimeInstalled: string
      runtimeInstalledDetail: (tag: string, backend: string) => string
      installTitle: string
      installDetail: string
      installAction: string
      installing: string
      installFailed: string
      hardwareTitle: string
      hardwareTitleOn: (machine: string) => string
      installDetailOn: (machine: string) => string
      quickstartDetailOn: (model: string, size: string, machine: string) => string
      quickstartDetailReadyOn: (model: string, machine: string) => string
      hardwareLoading: string
      vram: (label: string) => string
      ram: (label: string) => string
      unifiedMemory: string
      modelsTitle: string
      recommended: string
      /** Recommended-badge tooltip by resolver branch; unknown keys (newer
       *  backend) simply show no tooltip. */
      recommendedReason: Record<string, string>
      noRecommendationTitle: string
      noRecommendationDetail: string
      noRecommendationAction: string
      downloaded: string
      downloadAction: (size: string) => string
      downloadProgress: (done: string, total: string) => string
      downloadStatusRunning: string
      downloadSpeed: (rate: string) => string
      downloadEta: (time: string) => string
      /** Duration units the ETA is composed from; hours carries its
       *  remainder so a locale orders the two parts itself. */
      downloadEtaSeconds: (count: number) => string
      downloadEtaMinutes: (count: number) => string
      downloadEtaHours: (hours: number, minutes: number) => string
      downloadPausedLabel: string
      downloadPauseAction: string
      downloadResumeAction: string
      downloadDoneToast: (model: string) => string
      installDoneToast: string
      quickstartTitle: string
      quickstartDetail: (model: string, size: string) => string
      quickstartDetailReady: (model: string) => string
      quickstartAction: string
      quickstartConfigure: string
      quickstartDoneToast: (model: string) => string
      quickstartFailed: string
      quickstartStageEngine: string
      quickstartStageModel: string
      quickstartStageFinish: string
      useAction: string
      activePill: string
      updateTitle: string
      updateDetail: (next: string, current: string) => string
      updateSameBuildDetail: (tag: string) => string
      updateAction: string
      updating: string
      upToDateTitle: string
      upToDateDetail: (tag: string, backend: string) => string
      activeDetail: string
      activeNotLoaded: string
      loadedPill: string
      placementResident: string
      placementSpilled: string
      placementResidentTip: string
      placementSpilledTip: string
      loadingPill: string
      ejectTip: string
      ejected: string
      ejectFailed: string
      stopServer: string
      startServer: string
      runtimeRunningDetail: string
      serverStopped: string
      serverStarted: string
      serverStopFailed: string
      serverStartFailed: string
      activating: string
      activateFailed: (model: string) => string
      activateDoneToast: (model: string) => string
      downloadFailed: (model: string) => string
      downloadPauseFailed: (model: string) => string
      downloadResumeFailed: (model: string) => string
      pillFitsGpu: string
      pillUsesRam: string
      pillTooBig: string
      browseTitle: string
      browseHint: string
      browsePlaceholder: string
      browseSearching: string
      browseListing: string
      browseShowFiles: string
      browseRefresh: string
      browseDownloads: string
      browseLikes: string
      browseGated: string
      browseNoGguf: string
      browseFitUnknown: string
      browseAlreadyDownloaded: string
      addedByYou: string
      browseDownloadStarted: string
      browseDownloadAria: string
      sideloadButton: string
      sideloadTitle: string
      sideloadDone: string
      sideloadAlreadyPresent: string
      pillFullContext: (max: string) => string
      pillFullContextTip: string
      pillUpTo: (max: string) => string
      pillGrowsTip: string
      pillVision: string
      deleteAction: string
      deleteConfirm: (model: string) => string
      deleted: (model: string) => string
      deleteFailed: string
    }
    billing: {
      perMonth: (amount: string) => string
      creditsPerMonth: (amount: string) => string
      usageLabel: (label: string) => string
      freeTier: {
        signIn: string
        title: string
        message: string
        caption: string
        name: string
        footnote: string
        plan: string
        model: string
        connectors: string
        included: string
      }
      amountValidation: {
        reloadTo: string
        greaterThanThreshold: string
        decimal: (label: string) => string
        positive: (label: string) => string
        minimum: (label: string, amount: string) => string
        maximum: (label: string, amount: string) => string
      }
      stepUp: {
        openVerification: string
        dismiss: string
        waiting: string
        verify: string
        deniedTitle: string
        deniedBody: string
        successTitle: string
        successBody: string
      }
      charge: {
        added: (amount: string) => string
        failedTitle: string
        unconfirmedTitle: string
        unconfirmedBody: (message: string) => string
        checkTitle: string
        checkBody: string
        untrackedTitle: string
        untrackedBody: string
        timeoutTitle: string
        timeoutBody: string
        authenticationRequired: string
        expired: string
        declined: string
        failedBody: (reason: string) => string
      }
      title: string
      preview: string
      summary: {
        balance: string
        plan: string
        autoRefill: string
      }
      sections: {
        invoices: string

        plan: string
        paymentAndCredits: string
        usage: string
      }
      usage: {
        title: string
      }
      buyCredits: {
        customAmount: string
        title: string
        buyButton: string
        portalAction: string
        processing: string
        added: (amount: string) => string
        retry: string
        openPortal: string
      }
      plan: {
        title: string
        changePlan: string
        viewPlans: string
        backAria: string
        current: string
        scheduled: string
        empty: string
        undo: string
        undoing: string
        downgrade: string
        confirmDowngrade: string
        tryAgain: string
        checkingChange: string
        cannotChange: string
        alreadyOn: (name: string) => string
        notScheduleable: string
        scheduling: string
        cancel: string
        effectScheduled: (targetName: string, effectiveAt: string, creditsDelta: string) => string
      }
      keepGoingOnCredits: {
        title: string
        description: string
        /** Shown under the switch while the Remote Spending approval is open in the browser. */
        approveInBrowser: string
        openAgain: string
        cancel: string
        /** Approved, but the change was still refused: shown with a Try again button. */
        approvedRetry: string
        tryAgain: string
      }
      autoReload: {
        threshold: string
        thresholdAria: string
        reloadTo: string
        reloadToAria: string
        turnOffConfirm: string
        turnOff: string
        disable: string
        updated: string
        turnedOff: string
        manage: string
        save: string
        saving: string
        cancel: string
      }
      state: {
        notice: {
          loggedOut: { title: string; message: string; action: string }
          openPortal: string
          noCard: { title: string; message: string; action: string }
        }
        paymentMethod: {
          title: string
          description: string
          addAction: string
          updateAction: string
          manageAction: string
          managePaymentMethodAction: string
          provenance: {
            autoRefill: string
            customerDefault: string
            subPin: string
            suffix: (label: string) => string
          }
        }
        buyCredits: {
          description: string
        }
        autoRefill: {
          title: string
          genericDescription: string
          offPill: string
          enabledPill: string
          notAvailablePill: string
          manageCaption: string
          turnOnCaption: string
          chargesDescription: (reloadTo: string, threshold: string) => string
          distinctCardCaption: (cardLabel: string) => string
          distinctCardFallback: string
          reconcileAction: string
        }
        usage: {
          subscriptionCredits: {
            title: string
            barLabel: string
            captionResets: (date: string) => string
            valueOf: (remaining: string, monthly: string) => string
            valueOver: (remaining: string, monthly: string, over: string) => string
          }
          topupCredits: {
            title: string
            caption: string
          }
          monthlyCap: {
            title: string
            barLabel: string
            captionDefault: string
            captionSpending: string
            valueUsed: (spent: string, limit: string) => string
          }
          window: {
            today: string
            week: string
            month: string
            topTier: string
            barLabel: (title: string) => string
            captionPaused: string
            captionPausedOther: string
            captionTopTierUsedUp: string
            captionTopTierUsedUpKeepGoingOff: string
            captionResetsIn: (duration: string) => string
            captionIncluded: string
            valueUsed: (percent: string) => string
          }
        }
        planCard: {
          freeTier: string
          chooseAction: string
          adjustPlanAction: string
          unavailableCaption: string
          downgradeCaption: (tierName: string, when: string) => string
          cancellationCaption: (when: string) => string
          renewsCaption: (date: string) => string
          noSubscriptionCaption: string
        }
      }
      errors: {
        consentRequired: { title: string; message: string }
        insufficientScope: { title: string; message: string }
        remoteSpendingRevoked: {
          title: string
          messageByAdmin: string
          messageBySelf: string
        }
        remoteSpendingReconnect: (who: string) => string
        sessionRevoked: { title: string; message: string }
        cliBillingDisabled: { title: string; message: string }
        roleRequired: { title: string; message: string }
        idempotencyConflict: { title: string; message: string }
        noPaymentMethod: { title: string; message: string }
        orgAccessDenied: { title: string; message: string }
        monthlyCapExceeded: {
          title: string
          messageReached: string
          messageHeadroom: (remaining: string) => string
        }
        rateLimited: {
          title: string
          message: (mins: number) => string
        }
        stripeUnavailable: {
          title: string
          message: (mins: number) => string
        }
        upgradeCapExceeded: { title: string; message: string }
        endpointUnavailable: { title: string; message: string }
        timeout: { title: string; message: string }
        transport: { title: string; message: string }
        default: { title: string; message: string }
      }
    }
    providers: {
      connectAccount: string
      signInCheckFailed: string
      haveApiKey: string
      intro: string
      connected: string
      collapse: string
      connectAnother: string
      otherProviders: string
      disconnect: string
      disconnectInTerminal: string
      removeConfirm: (provider: string) => string
      removeExternalGeneric: (provider: string) => string
      openDefaultProfile: string
      removeInherited: (provider: string, command: string) => string
      removeKeyManaged: (provider: string) => string
      removeTerminalConfirm: (provider: string, command: string) => string
      removeTerminalRunning: (provider: string) => string
      removedTitle: string
      removedMessage: (provider: string) => string
      revokeFailedTitle: string
      revokeFailedMessage: (provider: string) => string
      revokeFailedMessageWithUrl: (provider: string, url: string) => string
      manageConnections: string
      signOutLocal: string
      disconnectAccount: string
      signOutConfirm: string
      disconnectConfirm: string
      failedRemove: (provider: string) => string
      noProviderKeys: string
      searchKeys: string
      noKeysMatch: string
      localEndpoint: {
        title: string
        description: string
      }
      loading: string
    }
    sessions: {
      loading: string
      archivedTitle: string
      archivedIntro: string
      emptyArchivedTitle: string
      emptyArchivedDesc: string
      unarchive: string
      deletePermanently: string
      messages: (count: number) => string
      restored: string
      deleteConfirm: (title: string) => string
      autoArchiveTitle: string
      autoArchiveDesc: string
      autoArchiveDaysLabel: string
      autoArchiveDaysUnit: string
      autoArchiveFailed: string
      defaultDirTitle: string
      defaultDirDesc: string
      defaultDirUpdated: (shortcut: null | string) => string
      defaultsTo: (label: string) => string
      change: string
      choose: string
      clear: string
      notSet: string
      failedLoad: string
      unarchiveFailed: string
      deleteFailed: string
      updateDirFailed: string
      clearDirFailed: string
    }
    toolsets: {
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
  }

  skillDeepLink: SkillDeepLinkCopy
  skills: {
    inventoryScopeHint: string
    agentScopeHint: string
    toolSecretsHint: string
    openAgentSettings: string
    openToolLibrary: string
    remotePluginHint: string
    showAllToolsets: (count: number) => string
    tabSkills: string
    tabToolsets: string
    configuringProfile: string
    all: string
    searchSkills: string
    searchToolsets: string
    refresh: string
    refreshing: string
    loading: string
    noSkillsTitle: string
    noSkillsDesc: string
    noToolsetsTitle: string
    noToolsetsDesc: string
    noDescription: string
    configured: string
    needsKeys: string
    visionModelHint: string
    visionModelLink: string
    toolsetsEnabled: (enabled: number, total: number) => string
    configureToolset: (label: string) => string
    toggleToolset: (label: string, enabled: boolean) => string
    skillsLoadFailed: string
    toolsetsRefreshFailed: string
    skillEnabled: string
    skillDisabled: string
    toolsetEnabled: string
    toolsetDisabled: string
    appliesToNewSessions: (name: string) => string
    failedToUpdate: (name: string) => string
    sortMostUsed: string
    sortAlpha: string
    sortMostUsedDesc: string
    sortLeastUsedAsc: string
    enableAll: string
    disableAll: string
    disableUnused: string
    bulkUpdated: (count: number) => string
    bulkNoChange: string
    usageCount: (count: number | string) => string
    provenance: Record<'agent' | 'bundled' | 'hub', string>
    emptyNoneFound: (noun: string) => string
    emptyNothingMatches: (query: string) => string
    emptyNoneAvailable: (noun: string) => string
    changesApplyNewSessions: string
    skillUpdated: string
    edit: string
    archive: string
    skillArchivedTitle: string
    lock: string
    locked: string
    lockHint: string
    unlockedHint: string
    skillArchivedMessage: string
    tabPlugins: string
    plugins: PluginUpdateTranslations &
      PluginUpdateAllTranslations &
      DesktopHalfMismatchTranslations &
      PluginPreviewAccessTranslations & {
        agentTitle: string
        agentBlurb: string
        pageBlurb: string
        halfDesktop: string
        halfDesktopHint: string
        halfAgent: string
        halfAgentIn: (profile: string) => string
        defaultProfile: string
        pluginOptions: string
        updatesSection: string
        autoUpdateHint: string
        localFilesSection: string
        reloadLocalPlugins: string
        reloadLocalPluginsHint: string
        kindAgent: string
        kindDesktop: string
        kindBoth: string
        installAgentHere: string
        installAgentHereTip: (profile: string) => string
        installAgentHereNoOrigin: string
        desktopHalfPending: string
        desktopHalfPendingTip: string
        desktopHalfRemote: string
        desktopHalfRemoteTip: string
        emptyAll: string
        empty: string
        emptyHint: string
        loadFailed: string
        toggleFailed: (name: string) => string
        restartRequired: string
        restartRequiredTip: string
        restartRequiredToast: (name: string) => string
        restartRequiredBanner: (count: number, names: string) => string
        toolsetOn: (name: string, profile: string) => string
        toolsetOff: (name: string, profile: string) => string
        toolsetToggleFailed: (name: string) => string
        legacyBackend: string
        portableBadge: string
        serverStates: {
          connected: string
          app_not_running: string
          hermes_not_connected: string
          endpoint_unavailable: string
          no_interactive_session: string
          version_too_old: string
          missing_app: string
          unsupported_gpu: string
          unknown: string
        }
        alreadyInstalled: (name: string) => string
        catalogProvenance: (sha: string) => string
        pinnedProvenance: (sha: string) => string
        pinnedBadge: (sha: string) => string
        uninstall: string
        uninstallTip: (name: string, profile: string) => string
        uninstallConfirmTitle: (name: string) => string
        uninstallConfirmBody: (name: string, profile: string) => string
        uninstallFailed: (name: string) => string
        uninstalled: (name: string) => string
        uninstallDesktopTip: (name: string) => string
        uninstallDesktopConfirmBody: (name: string) => string
        uninstalledDesktop: (name: string) => string
        deepLinkErrorTitle: string
        deepLinkCatalogInvalidName: string
        deepLinkCatalogUnknown: (name: string) => string
        deepLinkCatalogUnavailable: string
        settingsToggle: (name: string) => string
        settingsForm: {
          save: string
          saved: (name: string) => string
          saveFailed: (name: string) => string
          required: string
          optional: string
          secretSet: string
          secretStoredAs: (env: string) => string
        }
      }
    officialCatalog: string
    officialPill: string
    hub: {
      searchPlaceholder: string
      search: string
      searching: string
      connectingHubs: string
      connectedHubs: string
      featured: string
      landingHint: string
      noResults: string
      resultCount: (count: number, ms: number | null) => string
      timedOut: (sources: string) => string
      installed: string
      install: string
      installing: string
      uninstall: string
      uninstalling: string
      updateAll: string
      updating: string
      preview: string
      scan: string
      scanning: string
      close: string
      files: string
      noReadme: string
      trust: Record<string, string>
      verdictSafe: string
      verdictCaution: string
      verdictDangerous: string
      policyAllow: string
      policyAsk: string
      policyBlock: string
      findings: (count: number) => string
      noFindings: string
      installStarted: (name: string) => string
      uninstallStarted: (name: string) => string
      uninstallConfirmTitle: (name: string) => string
      uninstallConfirmBody: (name: string) => string
      updateOneUnsupported: string
      updateSkillStarted: (name: string) => string
      updateStarted: string
      actionFailed: string
      installBlockedTitle: (name: string) => string
      installBlockedMessage: (findings: number, unverified: boolean) => string
      viewScan: string
      openLog: string
      actionLog: string
      alreadyInstalled: (name: string) => string
      loadFailed: string
      previewFailed: string
      scanFailed: string
      searchFailed: string
    }
  }

  starmap: {
    title: string
    playTimeline: string
    timelineScrubber: string
    subtitle: (nodes: number, clusters: number) => string
    close: string
    refresh: string
    memory: string
    skill: string
    legendHint: string
    editMemory: string
    editSkill: string
    editNode: (label: string) => string
    deleteMemoryDesc: string
    filterAll: string
    filterUsed: string
    filterLearned: string
    viewGraph: string
    loadFailed: string
    loading: string
    emptyTitle: string
    emptyDesc: string
    share: string
    shareHint: string
    shareTitle: string
    sharePlaceholder: string
    copy: string
    copied: string
    importMap: string
    importBtn: string
    importEmpty: string
    importSuccess: (nodes: number) => string
    importedBadge: string
    resetToMine: string
  }
  gatewayGroupOpen: GatewayGroupOpenCopy
  agents: {
    extendedTranscript: string
    transcriptTruncated: string
    transcriptUnavailable: string
    close: string
    title: string
    subtitle: string
    emptyTitle: string
    emptyDesc: string
    running: string
    failed: string
    done: string
    streaming: string
    files: string
    moreFiles: (count: number) => string
    moreAgents: (count: number) => string
    queued: string
    waitingActivity: string
    steer: string
    steerPlaceholder: string
    steerQueued: string
    stopRequested: string
    requestRejected: string
    requestUnconfirmed: string
    steerUnavailable: string
    stopUnavailable: string
    delegation: (index: number) => string
    workers: (count: number) => string
    workersActive: (count: number) => string
    agentsCount: (count: number) => string
    activeCount: (count: number) => string
    failedCount: (count: number) => string
    toolsCount: (count: number) => string
    filesCount: (count: number) => string
    updatedAgo: (age: string) => string
    ageNow: string
    ageSeconds: (seconds: number) => string
    ageMinutes: (minutes: number) => string
    ageHours: (hours: number) => string
    ageDays: (days: number) => string
    durationSeconds: (seconds: string) => string
    durationMinutes: (minutes: number, seconds: number) => string
    tokens: (value: number | string) => string
  }

  commandCenter: {
    close: string
    paletteTitle: string
    noPageAt: (path: string) => string
    back: string
    searchPlaceholder: string
    goTo: string
    goToSession: string
    branches: string
    projects: string
    openFolder: string
    openFolderAt: (path: string) => string
    newSessionInProject: (project: string) => string
    commands: string
    startInBranch: (branch: string) => string
    commandCenter: string
    appearance: string
    settings: string
    allAgents: string
    agentLabel: string
    portalBilling: string
    status: string
    troubleshooting: string
    logs: string
    thisDevice: string
    activeChats: string
    versionLabel: string
    changeTheme: string
    changeColorMode: string
    pets: {
      title: string
      placeholder: string
      loading: string
      error: string
      staleBackend: string
      empty: string
      turnOff: string
      turnOn: string
      installed: string
      generatedTag: string
      adoptFailed: string
      toggleFailed: (enabled: boolean) => string
      noneAvailable: string
      otherConnection: (machine: string) => string
      unclearConnection: string
      madeElsewhere: (machine: string) => string
    }
    generatePet: {
      title: string
      placeholder: string
      promptHint: string
      readyHint: string
      generate: string
      generating: string
      retry: string
      hatch: string
      spawning: string
      hatching: string
      hatchingSub: string
      hatched: string
      hatchRow: (state: string, done: number, total: number) => string
      hatchComposing: string
      hatchSaving: string
      namePlaceholder: string
      staleBackend: string
      backgroundHint: string
      slowProviderHint: string
      remix: string
      remixConfirmTitle: string
      remixConfirmBody: string
      genericError: string
      referenceImageTooLarge: string
      referenceImageInvalid: string
      adopt: string
      startOver: string
      addImageBackend: string
      hatchingNeedsProvider: string
      setUpImageGeneration: string
      grabKeyFrom: string
      addReference: string
      hatchingProgress: string
    }
    installTheme: {
      title: string
      pageTitle: string
      placeholder: string
      loading: string
      error: string
      empty: string
      install: string
      installing: string
      installed: string
      installs: (count: string) => string
    }
    settingsFields: string
    mcpServers: string
    archivedChats: string
    sections: Record<'maintenance' | 'sessions' | 'system' | 'usage', string>
    nav: Record<'newChat' | 'settings' | 'capabilities' | 'messaging' | 'artifacts', { title: string; detail: string }>
    sectionEntries: Record<'sessions' | 'system' | 'usage', { title: string; detail: string }>
    providerNavigate: string
    providerSessions: string
    refresh: string
    refreshing: string
    noResults: string
    pinSession: string
    unpinSession: string
    exportSession: string
    deleteSession: string
    noSessions: string
    gatewayRunning: string
    gatewayStopped: string
    hermesActiveSessions: (version: string, count: number) => string
    restartGateway: string
    openBrowser: string
    toggleBrowser: string
    gatewayRestartFailed: string
    sharedGatewayRestartTitle: string
    sharedGatewayRestartDescription: (bots: string) => string
    sharedGatewayRestartConfirm: string
    sharedGatewayRestarted: (count: number) => string
    updateHermes: string
    reloadWindow: string
    actionRunning: string
    actionDone: string
    actionFailed: string
    actionStartedWaiting: string
    loadingStatus: string
    recentLogs: string
    noLogs: string
    days: (count: number) => string
    statSessions: string
    statApiCalls: string
    statTokens: string
    loadingUsage: string
    noUsage: (period: number) => string
    retry: string
    dailyTokens: string
    input: string
    output: string
    noDailyActivity: string
    topModels: string
    noModelUsage: string
    topSkills: string
    noSkillActivity: string
    actions: (count: string) => string
    logFile: string
    logLevel: string
    logSearchPlaceholder: string
    maintenance: {
      runOps: string
      doctor: string
      doctorDesc: string
      securityAudit: string
      securityAuditDesc: string
      backup: string
      backupDesc: string
      debugShare: string
      debugShareDesc: string
      debugShareConfirm: string
      debugShareConfirmDesc: string
      debugShareSend: string
      debugShareRunning: string
      debugShareSent: string
      debugShareSentDesc: string
      debugShareViewLink: string
      debugShareReference: string
      debugShareFailed: string
      debugShareBackendTooOld: string
      copyLink: string
      linkCopied: string
      copyId: string
      idCopied: string
      curator: string
      curatorDesc: string
      curatorPaused: string
      curatorActive: string
      curatorDisabled: string
      curatorLastRun: (when: string) => string
      curatorNeverRan: string
      pause: string
      resume: string
      runNow: string
      memoryData: string
      memoryFile: string
      userFile: string
      bytes: (size: string) => string
      empty: string
      resetMemory: string
      resetUser: string
      resetAll: string
      resetConfirm: (target: string) => string
      resetDone: (files: string) => string
      resetFailed: string
      actionStarted: (name: string) => string
      actionFailed: (name: string) => string
      running: string
      viewLog: string
    }
  }

  petOverlay: {
    openInHermes: string
  }

  messaging: {
    sections: { setUp: string; notSetUp: string }
    manage: string
    setUp: string
    filter: string
    filterShow: string
    clearSearch: string
    waitingChip: (count: number) => string
    turnOn: (name: string) => string
    noChanges: string
    emptyTitle: string
    emptyQuery: (query: string) => string
    emptyBody: string
    catalog: {
      sectionTitle: string
      badges: { official: string; verified: string }
      notInstalled: string
      intro: (name: string) => string
      disclosure: string
      install: string
      installing: string
      installed: (name: string) => string
      installedDetail: string
      installFailed: (name: string) => string
      lazyOff: string
      pluginNeedsPackage: (module: string) => string
      pluginNotLoaded: string
      runCommand: string
    }
    search: string
    statusFilter: Record<'all' | 'bad' | 'good' | 'muted' | 'warn', string>
    loading: string
    loadFailed: string
    states: Record<string, string>
    unknown: string
    hintPendingRestart: string
    sharedListenerUrl: string
    hintGatewayStopped: string
    credentialsSet: string
    needsSetup: string
    gatewayStopped: string
    getCredentials: string
    openSetupGuide: string
    required: string
    recommended: string
    advanced: (count: number) => string
    noTokenNeeded: string
    enabled: string
    disabled: string
    unsavedChanges: string
    saving: string
    saveChanges: string
    saved: string
    replaceValue: string
    openDocs: string
    clearField: (key: string) => string
    clearConfirmTitle: (key: string) => string
    clearConfirmDesc: (platform: string) => string
    addListEntry: string
    removeListEntry: string
    listEntryPlaceholder: string
    enableAria: (name: string) => string
    disableAria: (name: string) => string
    platformEnabled: (name: string) => string
    platformDisabled: (name: string) => string
    restartToApply: string
    setupSaved: (name: string) => string
    restartToReconnect: string
    appliedLive: string
    connectingLive: string
    keyCleared: (key: string) => string
    setupUpdated: (name: string) => string
    failedUpdate: (name: string) => string
    failedSave: (name: string) => string
    failedClear: (key: string) => string
    pendingRequests: (count: number) => string
    pendingAria: (count: number) => string
    approvedUsers: (count: number) => string
    approve: string
    approving: string
    revoke: string
    revoking: string
    revokeAria: (name: string) => string
    revokeTitle: string
    revokeDesc: (name: string) => string
    approvedUser: (name: string) => string
    approvedHint: string
    revokedUser: (name: string) => string
    failedApprove: (name: string) => string
    failedRevoke: (name: string) => string
    pairingLockedOut: string
    waitingSince: (minutes: number) => string
    restartNeeded: string
    restartNow: string
    restarting: string
    restartFailedManual: string
    restartFailedManualDetail: string
    restartAgain: string
    openLogs: string
    relayLink: {
      title: string
      badge: string
      intro: (platform: string) => string
      link: (platform: string) => string
      linkAnother: (platform: string) => string
      linkedAccounts: string
      unlink: string
      unlinkFailed: string
      unlinkConfirmTitle: string
      unlinkConfirmDesc: (account: string, platform: string) => string
      stepOpen: (platform: string) => string
      stepSend: string
      open: (platform: string) => string
      copy: string
      copied: string
      copyFailed: (command: string) => string
      waiting: string
      linked: (platform: string) => string
      expired: string
      refused: (platform: string) => string
      qrAlt: (platform: string) => string
      managed: string
      managedNote: (platform: string) => string
      managedIntro: string
      openPortal: string
      noNewAccount: (platform: string) => string
    }
    telegramQr: {
      title: string
      qrAlt: string
      subtitle: string
      quickSetup: string
      recommended: string
      quickHelp: string
      createWithQr: string
      starting: string
      replaceWarning: string
      scanHint: string
      waiting: string
      expiresIn: (remaining: string) => string
      expired: string
      openTelegram: string
      ready: string
      allowedUsers: string
      ownerDetected: string
      addAtLeastOne: string
      userIdPlaceholder: string
      add: string
      numericOnly: string
      saveAndRestart: string
      applying: string
      pairingExpired: string
      stillWaiting: (detail: string) => string
      savedRestarting: string
      savedRestartFailed: (detail: string) => string
    }
    fieldCopy: Record<string, { label?: string; help?: string; placeholder?: string }>
    platformIntro: Record<string, string>
  }

  webhooks: {
    search: string
    loading: string
    loadFailed: string
    subscriptions: (count: number) => string
    hint: string
    empty: string
    disabledTitle: string
    disabledBody: string
    enable: string
    enabling: string
    enabled: (name: string) => string
    disabled: (name: string) => string
    enableRow: string
    disableRow: string
    delete: string
    deleting: string
    deleted: string
    deleteTitle: string
    deleteDescPrefix: string
    deleteDescSuffix: string
    deleteFailed: (name: string) => string
    toggleFailed: (name: string, enabled: boolean) => string
    newSubscription: string
    restarting: string
    restartNeeded: string
    restartGateway: string
    restartingGateway: string
    restartFailed: (detail: string) => string
    enabledRestarting: string
    all: string
    deliverOnly: string
    createdTitle: string
    createdSecretHint: string
    webhookUrl: string
    secretOnce: string
    done: string
    fieldName: string
    fieldNamePlaceholder: string
    fieldDescription: string
    fieldDescriptionPlaceholder: string
    fieldEvents: string
    fieldEventsPlaceholder: string
    fieldSkills: string
    fieldSkillsPlaceholder: string
    fieldDeliver: string
    fieldDeliverOnly: string
    fieldSignature: string
    fieldSignatureHint: string
    signatureOptions: Record<string, string>
    fieldPrompt: string
    fieldPromptPlaceholder: string
    nameRequired: string
    create: string
    creating: string
    created: string
    createFailed: (detail: string) => string
    copy: string
    deliverOptions: Record<string, string>
  }

  profiles: {
    close: string
    removePhoto: string
    artworkDescription: string
    artwork: string
    nameHint: string
    title: string
    count: (count: number) => string
    search: string
    loading: string
    newProfile: string
    /** Verb + noun: the profiles-list button and the native file-dialog titles,
     *  which stand alone. Per-profile menus use the bare `exportMenu`. */
    importProfile: string
    exportProfile: string
    exportMenu: string
    imported: string
    /** Title over the config.yaml settings an import did not keep. */
    importLeftOut: string
    exported: string
    failedImport: string
    failedExport: string
    exportNeedsHost: (name: string) => string
    allProfiles: string
    showAllProfiles: string
    yourAgents: string
    aiAccountsKeys: string
    sharedAccountsDesc: string
    openInSettings: string
    notServedHere: string
    switchToProfile: (name: string) => string
    switchToConnection: (name: string) => string
    switchConnectionFailed: (name: string) => string
    manageProfiles: string
    connectGateway: string
    fleet: {
      allOnGateway: string
      gateway: (gateway: string) => string
      gatewayUnreachable: (gateway: string) => string
      onGateway: (name: string, gateway: string) => string
      switchTo: (name: string, gateway: string) => string
      deleteOn: (gateway: string) => string
      /** At-rest local default pill: device, not Home, and the click's consequence. */
      localDevice: string
      installDeviceTitle: string
      installDeviceDesc: string
      installDeviceConfirm: string
      connectExistingInstead: string
    }
    status: {
      unread: (count: number) => string
      needsInput: (count: number) => string
      working: (count: number) => string
    }
    remoteOverride: {
      menuItem: string
      badge: (host: string) => string
      runHere: string
      sandboxed: string
      title: (profile: string) => string
      description: string
      urlLabel: string
      urlPlaceholder: string
      urlInvalid: string
      tokenLabel: string
      tokenPlaceholder: string
      tokenSavedHint: string
      plainTextOptIn: string
      collisionWarning: (label: string) => string
      confirmTitle: string
      confirmNote: (profile: string, host: string) => string
      confirmBack: string
      connect: string
      connecting: string
      disconnect: string
      savedTitle: string
      savedMessage: (profile: string, host: string) => string
      removedTitle: string
      removedMessage: (profile: string) => string
      removeFailed: string
      authFailedTitle: string
      authFailedMessage: (profile: string, host: string) => string
      updateToken: string
    }
    actions: string
    color: string
    colorFor: string
    openInNewWindow: string
    setAsDefault: string
    defaultProfile: string
    defaultSet: (name: string) => string
    defaultDescription: string
    failedSetDefault: string
    setColor: (color: string) => string
    autoColor: string
    noProfiles: string
    selectPrompt: string
    refresh: string
    refreshing: string
    default: string
    skills: (count: number) => string
    env: string
    defaultBadge: string
    rename: string
    renameMenu: string
    editSoul: string
    copySetup: string
    copying: string
    modelLabel: string
    skillsLabel: string
    notSet: string
    soulDesc: string
    soulMissing: string
    soulOptional: string
    soulPlaceholder: (mode: string) => string
    soulPlaceholderCloned: string
    soulPlaceholderEmpty: string
    unsavedChanges: string
    loadingSoul: string
    emptySoul: string
    saving: string
    saveSoul: string
    deleteTitle: string
    deleteDescPrefix: string
    deleteDescMid: string
    deleteDescSuffix: string
    deleting: string
    createDesc: string
    nameLabel: string
    cloneFrom: string
    cloneFromNone: string
    cloneFromDesc: string
    cloneFromDefault: string
    cloneFromDefaultDesc: string
    invalidName: (hint: string) => string
    nameRequired: string
    creating: string
    createAction: string
    renameTitle: string
    displayNameTitle: string
    displayNameDesc: string
    displayNameLabel: string
    renameDescPrefix: string
    renameDescSuffix: string
    newNameLabel: string
    renaming: string
    created: string
    renamed: string
    deleted: string
    setupCopied: string
    soulSaved: string
    failedLoad: string
    failedDelete: string
    failedCopy: string
    failedLoadSoul: string
    unfinishedDelete: string
    failedSaveSoul: string
    failedCreate: string
    failedRename: string
  }

  modelAssignment: {
    saveFailed: string
    confirmTitle: string
    confirmDetail: string
    confirmAction: string
    declined: string
  }

  cron: {
    close: string
    control: CronControlCopy
    needsYou: string
    review: string
    filesFromChat: string
    title: string
    count: (count: number) => string
    search: string
    loading: string
    states: Record<string, string>
    lastRunFailed: string
    editJob: string
    runAgain: string
    deliveryLabels: Record<string, string>
    scheduleLabels: Record<string, string>
    scheduleHints: Record<string, string>
    days: Record<string, string>
    dayFallback: (value: string) => string
    everyDayAt: (time: string) => string
    weekdaysAt: (time: string) => string
    everyDayOfWeekAt: (day: string, time: string) => string
    monthlyOnDayAt: (dayOfMonth: string, time: string) => string
    topOfHour: string
    everyHourAt: (minute: string) => string
    newCron: string
    emptyDescNew: string
    emptyDescSearch: string
    emptyTitleNew: string
    emptyTitleSearch: string
    last: string
    next: string
    overdueSince: string
    noRuns: string
    queuedRun: string
    manage: string
    showRuns: string
    hideRuns: string
    runHistory: string
    actionsTitle: string
    resume: string
    pause: string
    resumeTitle: string
    pauseTitle: string
    triggerNow: string
    edit: string
    deleteTitle: string
    deleteDescPrefix: string
    deleteDescSuffix: string
    deleting: string
    resumed: string
    paused: string
    triggered: string
    deleted: string
    created: string
    updated: string
    failedLoad: string
    failedUpdate: string
    failedTrigger: string
    failedDelete: string
    failedSave: string
    editTitle: string
    createTitle: string
    editDesc: string
    createDesc: string
    nameLabel: string
    namePlaceholder: string
    promptLabel: string
    scriptLabel: string
    scriptBadge: string
    promptPlaceholder: string
    frequencyLabel: string
    deliverLabel: string
    deliverNeedsHomeChannel: string
    modelLabel: string
    modelDefault: string
    customScheduleLabel: string
    customPlaceholder: string
    customHint: string
    optional: string
    promptRequired: string
    promptScheduleRequired: string
    scheduleRequired: string
    scriptOnlyEditHint: string
    saveChanges: string
    createAction: string
    tabs: {
      jobs: string
      blueprints: string
    }
    blueprints: {
      tab: string
      startFrom: string
      custom: string
      subtitle: string
      dialogDesc: string
      scheduleIt: string
      scheduling: string
      scheduled: string
      loading: string
      failedLoad: string
      emptyTitle: string
      emptyDesc: string
    }
  }

  artifacts: {
    search: string
    refresh: string
    refreshing: string
    indexing: string
    tabAll: string
    tabImages: string
    tabFiles: string
    tabLinks: string
    noArtifactsTitle: string
    noArtifactsDesc: string
    failedLoad: string
    openFailed: string
    itemsImage: string
    itemsLink: string
    itemsFile: string
    itemsGeneric: string
    zero: string
    rangeOf: (start: number, end: number, total: number) => string
    goToPage: (itemLabel: string, page: number) => string
    colTitleLink: string
    colTitleFile: string
    colTitleDefault: string
    colLocationLink: string
    colLocationFile: string
    colLocationDefault: string
    colSession: string
    kindImage: string
    kindFile: string
    kindLink: string
    chat: string
    copyUrl: string
    copyPath: string
  }

  artifactCard: {
    kind: Record<'code' | 'html' | 'svg', string>
    generating: (lines: number) => string
    versionBadge: (count: number) => string
    open: string
  }

  artifactPreview: {
    versionOf: (current: number, total: number) => string
    olderVersion: string
    newerVersion: string
    latest: string
    copyContent: string
    download: string
    openInBrowser: string
    openInBrowserFailed: string
    missingTitle: string
    missingBody: string
  }

  sidebar: {
    expandSidebar: string
    collapseSidebar: string
    releaseToCollapse: string
    resizeOrCollapseSidebar: string
    removeFromProject: string
    agentProjects: (name: string) => string
    filter: {
      grouping: string
      ordering: string
      show: string
      filters: string
      status: string
      pullRequest: string
      profile: string
      project: string
      archived: string
      source: string
      hideMessagingChats: string
      messagingChatsHidden: string
      resetToDefaults: string
      expandAll: string
      collapseAll: string
      inboxStyle: string
      updated: string
      created: string
      tokens: string
      manual: string
      preview: string
      pr: string
      needsInput: string
      working: string
      unread: string
      draft: string
      idle: string
      open: string
      merged: string
      closed: string
      noPR: string
    }
    gatewayGroups: {
      grouping: string
      rename: string
      aliasLabel: string
      aliasHint: string
      resetName: string
      moveUp: string
      moveDown: string
      reorder: string
      actions: string
    }
    profileRail: string
    nav: Record<string, string>
    searchAria: string
    searchPlaceholder: string
    clearSearch: string
    noMatch: (query: string) => string
    results: string
    pinned: string
    resizePinned: string
    resizeGroupChats: string
    hidePinnedDetails: string
    showPinnedDetails: string
    sessions: string
    terminal: string
    files: string
    review: string
    logs: string
    cronJobs: string
    groupAriaGrouped: string
    groupAriaUngrouped: string
    showProjects: string
    showSessions: string
    groupTitleGrouped: string
    groupTitleUngrouped: string
    allPinned: string
    shiftClickHint: string
    noWorkspace: string
    projectEmpty: string
    projectLoadFailed: string
    noSessions: string
    storageCorrupt: {
      title: string
      body: (profiles: string) => string
      action: string
      guide: string
    }
    noFilterMatches: string
    projects: SidebarProjectsTranslations
    newSessionIn: (label: string) => string
    showMoreIn: (count: number, label: string) => string
    loading: string
    loadMore: string
    loadOlder: string
    loadCount: (step: number) => string
    messageCount: (count: number) => string
    toolCallCount: (count: number) => string
    row: {
      pin: string
      unpin: string
      /** Toast title when a pin the user made never reached the gateway. Classic says "session";
       *  the redesign overlay replaces it with "chat". */
      pinFailed: string
      unpinFailed: string
      markUnread: string
      markRead: string
      unreadFailed: string
      copyId: string
      export: string
      branchFrom: string
      branchTag: (branch: string) => string
      rename: string
      archive: string
      unarchive: string
      newWindow: string
      openInTerminal: string
      hideTabBar: string
      openInNewTab: string
      openInSplit: string
      alreadyOpen: string
      openInNewTabAlreadyOpen: string
      copyIdFailed: string
      sessionActions: string
      sessionRunning: string
      needsInput: string
      waitingForAnswer: string
      finishedUnread: string
      backgroundRunning: string
      draftSession: string
      statusWorking: string
      statusNeedsYou: string
      statusNeedsInput: string
      statusDelegatingSimple: (count: number) => string
      statusDelegatingAdvanced: (count: number) => string
      popoverWorkingSimple: (count: number) => string
      popoverWorkingAdvanced: (count: number) => string
      popoverDelegatingSimple: (count: number) => string
      popoverDelegatingAdvanced: (count: number) => string
      taskStatusRunning: string
      taskStatusDone: string
      srDelegatingSimple: (count: number) => string
      srDelegatingAdvanced: (count: number) => string
      srAllTasksDoneSimple: string
      srAllTasksDoneAdvanced: string
      rollupNeedsYou: (count: number) => string
      rollupWorking: (count: number) => string
      rollupRunning: (count: number) => string
      handoffOrigin: (platform: string) => string
      ownedByProfile: (profile: string) => string
      renamed: string
      renameFailed: string
      renameTitle: string
      renameDesc: string
      untitledPlaceholder: string
      deleteTitle: string
      deleteDesc: (title: string) => string
      deleting: string
      deleted: string
      untitledChat: (id: string) => string
      messageCount: (count: number) => string
      todoProgress: string
      ageNow: string
      ageDay: string
      ageHour: string
      ageMin: string
    }
    dateDivider: {
      today: string
      yesterday: string
      thisWeek: string
      lastWeek: string
      thisMonth: string
    }
    statusDivider: {
      working: string
      done: string
    }
    markAllRead: string
  }

  composer: {
    message: string
    switchingProfile: (profile: string) => string
    switchingProfileSlow: string
    switchProfileFailed: (profile: string) => string
    willSendTo: (profile: string) => string
    placeholderStarting: string
    placeholderPreparingPlugins: string
    placeholderReconnecting: string
    placeholderFollowUp: string
    /** The key hint after a next-prompt suggestion: accepting fills the draft, never sends. */
    useSuggestion: string
    browseAllSessions: string
    newSessionPlaceholders: readonly string[]
    followUpPlaceholders: readonly string[]
    startVoice: string
    openDirective: string
    queueMessage: string
    steer: string
    redirect: string
    stop: string
    send: string
    speaking: string
    transcribing: string
    thinking: string
    muted: string
    listening: string
    muteMic: string
    unmuteMic: string
    stopListening: string
    stopShort: string
    endConversation: string
    endShort: string
    stopDictation: string
    transcribingDictation: string
    voiceControls: string
    sessionControls: string
    voiceEngine: string
    voiceEngineChained: string
    voiceEngineLive: string
    voiceEngineLiveNeedsKey: string
    voiceEngineGeminiLive: string
    voiceEngineGeminiLiveNeedsKey: string
    /** Under the missing-key rows: live engines are the vendor's, not a Nous subscription's. */
    voiceEngineNotInNous: string
    /** Live voice accounts panel (Settings → Voice): subscription sign-in vs API key per engine. */
    voiceAccessDescription: string
    voiceAccessUse: (engine: string) => string
    voiceAccessAuto: string
    /** Auto on an engine with a Nous route: the plan first, then the key, then the Nous account. */
    voiceAccessAutoNous: string
    voiceAccessSubscriptionOnly: string
    voiceAccessApiKeyOnly: (vendor: string) => string
    /** GPT-Live on the user's paid Nous credits (the Nous tool gateway). */
    voiceAccessNousOnly: string
    voiceAccessSignedIn: (account: string) => string
    voiceAccessNotSignedIn: (account: string) => string
    voiceAccessNoSubscription: (engine: string, vendor: string) => string
    voiceAccessKeyAdded: (vendor: string) => string
    voiceAccessKeyMissing: (vendor: string) => string
    /** `held`: a paid Nous account can run this engine on its credits. */
    voiceAccessNous: (held: boolean) => string
    /** An expired Nous login the next call refreshes. */
    voiceAccessNousRefresh: string
    voiceAccessAddKey: string
    /** `fallsBack`: an API key will take over when the plan refuses or runs out. */
    voiceAccessNextSubscription: (account: string) => string
    /** Auto with more than one credential held: `steps` (joined by `voiceAccessThen`) in order, each used when the one before can't take the call. */
    voiceAccessNextChain: (steps: string) => string
    voiceAccessThen: (before: string, after: string) => string
    voiceAccessStepPlan: (account: string) => string
    voiceAccessStepApiKey: (vendor: string) => string
    voiceAccessStepNous: string
    voiceAccessNextApiKey: (vendor: string) => string
    voiceAccessNextNous: string
    voiceAccessNextNone: string
    /** The profile holds the other credential, but the choice excludes it. */
    voiceAccessNextPinned: string
    voiceAccessVoiceChatGptOnly: string
    voiceAccessVoiceIgnored: string
    voiceEngineChangeFailed: string
    voiceEngineChainedShort: string
    voiceEngineLiveShort: string
    voiceEngineGeminiLiveShort: string
    voiceEngineAuto: string
    voiceEngineAutoPicked: (engine: string) => string
    voiceEngineGrokLive: string
    voiceEngineGrokLiveNeedsKey: string
    voiceEngineElevenLabsLive: string
    voiceEngineElevenLabsLiveNeedsKey: string
    voiceEngineElevenLabsLiveShort: string
    voiceEngineGrokLiveShort: string
    voiceEngineSignIn: (account: string) => string
    voiceDictation: string
    speakReplies: string
    stopSpeakingReplies: string
    wakeWord: (phrase: string) => string
    wakeWordListening: (phrase: string) => string
    wakeWordOff: (phrase: string) => string
    wakeWordPausedVoice: (phrase: string) => string
    lookupLoading: string
    lookupNoMatches: string
    lookupTry: string
    lookupOr: string
    commonCommands: string
    hotkeys: string
    helpFooter: string
    commandDescs: Record<string, string>
    hotkeyDescs: Record<string, string>
    attachUrlTitle: string
    attachUrlDesc: string
    urlPlaceholder: string
    urlHintPre: string
    attach: string
    queued: (count: number) => string
    queuedPaused: (count: number) => string
    queuedOffline: (count: number) => string
    queueUnconfirmedNote: string
    queueNotSentNote: string
    queuedAutomatic: (count: number) => string
    queueAutomaticNote: string
    attachmentOnly: string
    emptyTurn: string
    hiddenQueued: string
    attachments: (count: number) => string
    editingInComposer: string
    editingQueuedInComposer: string
    restoredDraftNotice: string
    restoredDraftUndo: string
    /** The local-setup offer above the input after the first finished task. */
    queueEdit: string
    queueExpand: string
    queueCollapse: string
    queueSendNext: string
    queueSend: string
    queueSteer: string
    queueDelete: string
    queueLostNote: string
    workerChecking: string
    workerPaused: string
    workerStillPaused: string
    workerCheckAgain: string
    workerInspect: string
    workerLeavePaused: string
    workerCheckFailed: string
    workerNoProgress: string
    workerReadFailed: string
    restoreImageDraft: string
    queueCancelFailed: string
    steerAnsweredTitle: string
    steerAnsweredBody: string
    steerUnansweredTitle: string
    steerUnansweredBody: string
    steerUnknownTitle: string
    steerUnknownBody: string
    steerRanSeparatelyTitle: string
    steerRanSeparatelyBody: string
    steerRanSeparatelyFailedTitle: string
    steerRanSeparatelyFailedBody: string
    queueLostDiscard: string
    queueLostDiscardTip: string
    queueResume: string
    queueResumeTip: string
    queueStuckTitle: string
    queueStuckBody: string
    queueUnsavedTitle: string
    queueUnsavedBody: string
    queueDroppedTitle: string
    queueDroppedBody: string
    imageAttachmentLimit: (limit: number) => string
    terminalSelectionMissingTitle: string
    terminalSelectionMissingBody: string
    queuedTerminalSelectionExpiredBody: string
    previewUnavailable: string
    previewLabel: (label: string) => string
    couldNotPreview: (label: string) => string
    removeAttachment: (label: string) => string
    dictating: string
    preparingAudio: string
    tapToHearReply: string
    speakingResponse: string
    readingAloud: string
    themeSuggestions: string
    noMatchingThemes: string
    themeTryPre: string
    themeTryPost: string
    attachLabel: string
    files: string
    folder: string
    images: string
    pasteImage: string
    url: string
    promptSnippets: string
    tipPre: string
    tipPost: string
    snippetsTitle: string
    snippetsDesc: string
    snippets: Record<string, { label: string; description: string; text: string }>
    dropFiles: string
    dropSession: string
  } & PortalComposerCopy

  statusStack: {
    rosterDelayed: (seconds: number) => string
    hideStack: string
    showStack: string
    agents: string
    background: (count: number) => string
    backgroundTask: string
    subagent: string
    goalActive: string
    goalBlocked: string
    goalNeedsYou: string
    goalDone: string
    goalPaused: string
    goalWaiting: string
    subagents: (count: number) => string
    todos: (done: number, total: number) => string
    previousTodos: (done: number, total: number) => string
    running: string
    /** Simple layout: the one-line count of hidden background work (processes + subagents). */
    tasksRunning: (count: number) => string
    stop: string
    dismiss: string
    exit: (code: number) => string
    control: {
      goalActiveTurns: (turn: number, maxTurns: number) => string
      goalDoneTurns: (turns: number) => string
      goalTurn: (turn: number) => string
      goalActions: string
      copyGoal: string
      editGoal: string
      stopGoal: string
      viewDetails: string
      addCriterion: string
      addCriterionDialogTitle: string
      addCriterionPlaceholder: string
      criterionLabel: string
      pauseGoal: string
      resumeGoal: string
      continueGoal: (turns: number) => string
      resumeNow: string
      clearGoal: string
      clearGoalConfirmTitle: string
      clearGoalConfirmBody: string
      copyCriterion: (index: number) => string
      removeCriterion: (index: number) => string
      removeCriterionConfirmTitle: (index: number) => string
      removeCriterionConfirmBody: (index: number) => string
      clearCriteria: string
      clearCriteriaConfirmTitle: string
      clearCriteriaConfirmBody: string
      criteriaHeader: (count: number) => string
      noCriteria: string
      goalDetailsTitle: string
      objectiveLabel: string
      goalChangedReopen: string
      contractOutcome: string
      contractVerification: string
      contractConstraints: string
      contractBoundaries: string
      contractStopWhen: string
      waitBarrierTitle: string
      waitUntil: (target: string) => string
      waitSession: (target: string) => string
      waitPid: (pid: number) => string
      qualityGatesTitle: string
      gateCommand: string
      gateAttempts: (attempts: number, max: number) => string
      gateTimeout: (seconds: number) => string
      gateLastExit: (code: number | null) => string
      loopActive: string
      loopPaused: string
      loopDeferred: string
      loopFinished: string
      loopRuns: (runs: number) => string
      loopRunCount: (current: number, total: number) => string
      loopNext: (time: string) => string
      loopEverySeconds: (seconds: number) => string
      loopEveryMinutes: (minutes: number) => string
      loopEveryHours: (hours: number) => string
      loopSelfPaced: string
      loopActions: string
      pauseLoop: string
      resumeLoop: string
      stopLoop: string
      stopLoopConfirmTitle: string
      stopLoopConfirmBody: string
      dismissLoop: string
      dismissGoal: string
      goalIdleHours: (hours: number) => string
      goalIdleDays: (days: number) => string
      loopPromptLabel: string
      loopCadenceLabel: string
      loopUntilLabel: string
      loopDeferredNotice: string
      loopAwaitingResponse: string
      heartbeatActive: string
      heartbeatPaused: string
      heartbeatEveryMinutes: (minutes: number) => string
      heartbeatEveryHours: (hours: number) => string
      heartbeatEverySeconds: (seconds: number) => string
      heartbeatNext: (time: string) => string
      dueWaitingForIdle: string
      heartbeatActions: string
      pauseHeartbeat: string
      resumeHeartbeat: string
      clearHeartbeat: string
      clearHeartbeatConfirmTitle: string
      clearHeartbeatConfirmBody: string
      heartbeatFiredCount: (count: number) => string
      actionFailed: (msg: string) => string
      actionSucceeded: string
      copySuccess: string
      copyFailure: string
      continuationFailed: string
      continuationQueued: string
      continuationBusy: string
      controlUnavailable: (msg: string) => string
      mustUsePlatform: (platform: string) => string
      cannotControl: string
      dismissError: string
      add: string
    }
    coding: {
      title: string
      noBranch: string
      detached: string
      clean: string
      changed: (count: number) => string
      ahead: (count: number) => string
      behind: (count: number) => string
      review: string
      close: string
      openChanges: string
      openFile: string
      stage: string
      unstage: string
      stageAll: string
      viewAsTree: string
      viewAsList: string
      revert: string
      revertAll: string
      revertConfirm: string
      revertFolderConfirm: string
      revertAllConfirm: string
      revertAllCount: (count: number, newFolders: number) => string
      listTruncated: (shown: number, total: number) => string
      staged: string
      noChanges: string
      notRepo: string
      noDiff: string
      noDiffBecause: Record<'failed' | 'outside' | 'refused', string>
      scopeUncommitted: string
      scopeBranch: string
      scopeLastTurn: string
      /** Review header line while the pane belongs to a chat other than the focused one. */
      pinnedTo: (title: string) => string
      pinnedToOtherChat: string
      readOnlyScope: string
      commit: string
      commitAndPush: string
      commitPlaceholder: (shortcut: string) => string
      generateCommitMessage: string
      stopGenerating: string
      createPr: string
      openPr: string
      ghMissing: string
      agentShip: string
      agentShipUnavailable: string
      agentShipPrompt: string
      newBranch: string
      branchOffFrom: (base: string) => string
      switchTo: (branch: string) => string
      switchFailed: (branch: string) => string
      branchInFolder: (branch: string, folder: string) => string
      sessionBranches: (count: number) => string
      sessionBranchesTitle: string
      mainLane: string
      worktrees: string
    } & ReviewContextCopy
  }

  updates: {
    discontinuedTitle: string
    discontinuedBody: string
    channels: { stable: string; canary: string }
    bundleSwapPending: string
    bundleSwapPendingDesc: string
    bundleSwapPendingAction: string
    stages: Record<string, string>
    checking: string
    checkFailedTitle: string
    tryAgain: string
    notAvailableTitle: string
    unsupportedMessage: string
    connectionRetry: string
    gitUnusable: string
    connectionSettings: string
    openDownloadPage: string
    latestBody: string
    latestBodyBackend: string
    latestBodyBackendTrack: (track: string) => string
    latestBodyBackendAhead: (track: string) => string
    allSetTitle: string
    availableTitle: string
    availableBody: string
    availableTitleBackend: string
    availableBodyBackend: string
    availableBodyNoChangelog: string
    availableBodyAppInstaller: string
    updateNow: string
    restartToUpdate: string
    updateStagedReady: string
    updatePreparingBackground: string
    maybeLater: string
    moreChanges: (count: number) => string
    copyFullLog: string
    manualTitle: string
    manualUnavailableTitle: string
    manualBody: string
    manualBodyBackend: string
    manualPickedUp: string
    manualPickedUpBackend: string
    /** GUI/backend skew (#45205): backend updated but the running desktop app
     *  package (AppImage/.deb/.rpm) was not changed and must be reinstalled. */
    guiSkewTitle: string
    guiSkewBody: string
    copy: string
    copied: string
    done: string
    applyingBody: string
    applyingBodyBackend: string
    applyingClose: string
    applyingBodyAppInstaller: string
    applyingCloseAppInstaller: string
    checkUnknownTitleAppInstaller: string
    checkUnknownBodyAppInstaller: string
    errorTitle: string
    errorBody: string
    blockerTitle: string
    blockerBody: string
    foreignBlockerTitle: string
    foreignBlockerBody: string
    mixedBlockerBody: string
    closePreviewsAndUpdate: string
    closePreviewsAndCheckAgain: string
    localPreview: string
    portLabel: (port: number) => string
    pidLabel: (pid: number) => string
    technicalDetails: string
    notNow: string
    /** Multi-target update flow: client nudge after a backend update, and
     *  per-row fan-out outcomes when updating every registered instance. */
    clientAlsoBehindTitle: string
    clientAlsoBehindMessage: string
    clientAlsoBehindAction: string
    everythingDispatched: string
    everythingSkipped: string
    everythingRowFailed: string
    everythingFanoutFailedTitle: string
    changeLogNew: string
    changeLogFixed: string
    changeLogFaster: string
    changeLogImproved: string
    changeLogOther: string
    changeLogFallbackLabel: string
    changeLogFallbackItem: string
    wait: UpdateWaitCopy
    applyStatus: {
      preparing: string
      pulling: string
      restarting: string
      notAvailable: string
      failed: string
      noReturn: string
      owed: (steps: string) => string
    }
    /** Update-status overlay + version-details (mechanism-aware update UI), read off t.updates directly. */
    appName: string
    version: (value: string) => string
    versionUnavailable: string
    checkNow: string
    seeWhatsNew: string
    releaseNotes: string
    onLatest: string
    installing: string
    cantReach: string
    tapCheck: string
    updateReady: (count: number) => string
    updateReadyUnknown: string
    availableBodyRelease: (tag: string) => string
    lastChecked: (age: string) => string
    never: string
    justNow: string
    minAgo: (count: number) => string
    hoursAgo: (count: number) => string
    daysAgo: (count: number) => string
    justNowSuffix: string
    bundleOutOfSync: string
    bundleOutOfSyncDesc: string
    bundleOutOfSyncAction: string
    checkingShort: string
    releaseAvailable: (tag: string) => string
    versionDetailsTitle: string
    versionDetailsBody: string
    versionDetailsVersion: string
    versionDetailsClient: string
    versionDetailsBackend: string
    versionDetailsCommit: string
    versionDetailsBuildOrigin: string
    versionDetailsDistribution: string
    versionDetailsDistributionDesktop: string
    versionDetailsDistributionDesktopMsix: string
    versionDetailsDistributionDesktopInstaller: string
    versionDetailsDistributionSourceInstaller: string
    versionDetailsDistributionSourceInstallerDesktop: string
    versionDetailsDistributionSource: string
    versionDetailsDistributionSourceDesktop: string
    versionDetailsDistributionStore: string
    versionDetailsRuntime: string
    versionDetailsRuntimeEmbedded: string
    versionDetailsRuntimeExternal: string
    versionDetailsInstallId: string
    versionDetailsUncommittedChanges: string
  }

  install: {
    stageStates: Record<string, string>
    oneTimeTitle: string
    unsupportedDesc: (platform: string) => string
    installCommand: string
    copyCommand: string
    viewDocs: string
    installTo: string
    retryAfterRun: string
    chooseCloudAgents: string
    runLocally: string
    fullDesktopDownload: string
    remoteAccessOff: string
    changeCloudAccount: string
    setupChoiceTitle: string
    setupChoiceDesc: string
    setupChoiceDescLocal: string
    connectExistingTitle: string
    connectExistingShort: string
    connectExistingDesc: string
    installLocalTitle: string
    installLocalDesc: string
    useLocalTitle: string
    useLocalDesc: string
    bundledLocalDesc: string
    localStartUnavailable: string
    remoteSetupTitle: string
    remoteSetupDesc: string
    remoteUrlTitle: string
    remoteUrlDesc: string
    remoteUrlPlaceholder: string
    probing: string
    probeError: string
    probeErrorDetails: string
    identityProvider: string
    authTitle: string
    authNeedsOauth: (provider: string) => string
    authSignedIn: string
    connected: string
    signIn: string
    signInWith: (provider: string) => string
    enterUrlFirst: string
    signInIncomplete: string
    tokenTitle: string
    tokenDesc: string
    pasteSessionToken: string
    incompleteSignInTest: string
    incompleteTokenTest: string
    testConnection: string
    testSucceeded: (baseUrl: string, version?: string) => string
    applyRemote: string
    backToSetup: string
    failedTitle: string
    settingUpTitle: string
    finishingTitle: string
    failedDesc: string
    activeDesc: string
    progress: (completed: number, total: number) => string
    currentStage: (stage: string) => string
    fetchingManifest: string
    error: string
    hideOutput: string
    showOutput: string
    lines: (count: number) => string
    noOutput: string
    cancelling: string
    cancelInstall: string
    transcriptSaved: string
    copiedOutput: string
    copyOutput: string
    reloadRetry: string
    openLogs: string
  }

  onboarding: OnboardingTranslations

  freeTier: {
    /** Settings › Providers row title while the Nous identity is the free tier. */
    providerRowTitle: string
    /** The featured row's pitch while the identity is the free tier: what signing in adds. */
    providerRowPitch: string
    // First-launch introduction (ready screen + composer strip).
    readyTitle: string
    readyCaption: string
    begin: string
    signInInstead: string
    otherProviders: string
    stripTitle: string
    stripBody: string
    openModelPicker: string
    dismiss: string
    // Statusbar chip.
    /** The status-bar chip's label: the provider name alone; the model id and the sign-in follow it. */
    providerName: string
    statusLabel: (model: string) => string
    // Sign-in dialog.
    signIn: string
    signInHeading: string
    settingUp: string
    finishInBrowser: string
    doNotShare: string
    openPageAgain: string
    waiting: string
    finishingHeading: string
    finishingBody: string
    /** Over the account email on the completed screen. */
    signedInAsLabel: string
    signedIn: string
    completedBody: string
    /** The free tier's apps: reconnect the ones that did not move; open Connectors to check. */
    reconnect: string
    openConnectors: string
    defaultModel: string
    change: string
    done: string
    notNow: string
    tryAgain: string
    didNotComplete: string
    timedOutHeading: string
    timedOutBody: string
    errorBody: string
    /** The account service asked for a short wait mid sign-in (a busy account, a rate limit, the ops pause). */
    busyHeading: string
    busyBody: (wait: string) => string
    /** The account service could not be reached or errored mid sign-in. */
    unreachableBody: string
    alreadySignedInHeading: string
    alreadySignedInBody: string
    /** The "keep going" offer the backend times after a finished task (repeats, backing off). */
    offer: {
      heading: string
      body: string
      signIn: string
      notNow: string
    }
    // First-launch set-up failure notice: the free tier could not be created at boot.
    // One sentence per backend code (`hermes_cli/anon_auth.py::ANON_*`); the copy never says
    // the free MODEL is off — what is unavailable is using Hermes without signing in.
    setupFailed: {
      gateClosed: string
      paused: string
      rateLimited: (wait: string) => string
      unreachable: string
      serverError: string
      powRequired: string
      locked: string
      generic: string
      /** The sign-in door, when the account service is reachable: the Nous row sits right below. */
      signInBelow: string
      tryAgain: string
      retrying: string
    }
  }

  modelPicker: {
    title: string
    current: string
    unknown: string
    search: string
    noModels: string
    addProvider: string
    loadFailed: string
    loadingIntoMemory: string
    downloading: string
    localDownloadsHeading: string
    noAuthenticatedProviders: string
    pro: string
    proNeedsSubscription: string
    free: string
    freeTier: string
    priceTitle: string
    wasPrice: string
    customModel: string
    addCustomModelAction: string
    customModelPlaceholder: string
    /** A search with no match offered as a custom model id on one provider. */
    customModelUse: (model: string, provider: string) => string
    today: string
    week: string
    month: string
    topTier: string
    included: string
    pausedRenewal: string
    pausedOther: string
    includedUsedUp: string
    /** Row note: past its included usage, this model bills top-up credits (pay as you go). */
    /** "Weekly limit reached" from a limit name ("weekly"). */
    limitReached: (name: string) => string
    limitNames: { day: string; month: string; top_tier: string; week: string }
    limitThenCredits: string
    limitThenCreditsLarge: string
    limitThenWait: string
    limitThenWaitLarge: string
    percentUsed: (percent: string) => string
    resetsIn: (duration: string) => string
    /** Window plans: the chip on a $0 row (every other row shows the gateway's multiplier, e.g. `3×`). */
    usageFree: string
    /** Window plans: the muted line naming the base model every multiplier is against. */
    usageBasis: (model: string) => string
    /** Chip tooltip, multiplier 1 or more (`multiplier` is the number without the sign). */
    usageMultiplierTip: (multiplier: string, model: string) => string
    /** Chip tooltip, multiplier under 1. */
    usageLessTip: (model: string) => string
    sectionRecommended: string
    sectionOther: string
  }

  modelVisibility: {
    title: string
    search: string
    noAuthenticatedProviders: string
    addProvider: string
    addCustomModel: string
    removeCustomModel: string
    resetToDefaults: string
    resetConfirm: string
    resetDescription: string
    resetAction: string
  }

  shell: {
    windowControls: string
    minimizeWindow: string
    restoreWindow: string
    maximizeWindow: string
    closeWindow: string
    paneControls: string
    appControls: string
    modelMenu: ModelMenuTranslations
    modelOptions: {
      noOptions: string
      options: string
      thinking: string
      fast: string
      ultrafast: string
      useStandardSpeed: string
      effort: string
      minimal: string
      low: string
      medium: string
      high: string
      xhigh: string
      max: string
      ultra: string
      persistent: string
      /** The CLI's `/reasoning` clamp note, e.g. "sends Max on this route". */
      sendsOnRoute: (level: string) => string
      updateFailed: string
      fastFailed: string
      daybreak: string
      daybreakFailed: string
      /** The large-context toggle; `size` is this account's budget for it, e.g. "872K". */
      extendedContext: (size: string) => string
    }
    gatewayMenu: {
      connectionLabel: string
      inferenceLabel: string
      gateway: string
      connected: string
      connecting: string
      offline: string
      inferenceReady: string
      inferenceNotReady: string
      checkingInference: string
      disconnected: string
      reconnectGateway: string
      openSystem: string
      connection: (label: string) => string
      recentActivity: string
      viewAllLogs: string
      messagingPlatforms: string
      machineStatus: (machine: string, status: string) => string
      address: string
      /** The machine name's tooltip on a Hermes Cloud machine. */
      cloudMachine: string
      deviceActions: (device: string) => string
      expandAgentsFor: (device: string) => string
      collapseAgentsFor: (device: string) => string
      openInSettings: string
      ordering: string
      troubleshootConnection: string
      viewActivity: string
      reconnectDevice: string
      checkAgain: string
      switchToMachine: string
      machineSettings: string
      restartTitle: string
      restartBody: string
    }
    approvalMode: {
      perProfile: string
      perProfileDescription: string
      title: string
      ariaLabel: (mode: string) => string
      manual: string
      manualDescription: string
      smart: string
      smartDescription: string
      off: string
      offDescription: string
      unread: string
      unreadDescription: string
      managedDescription: string
      notSaved: string
      yoloDescription: string
      unchangedTitle: string
      unchangedMessage: (mode: string) => string
      updateFailed: (mode: string) => string
    }
    statusbar: {
      unknown: string
      restart: string
      update: string
      updateInProgress: string
      commitsBehind: (count: number, branch: string) => string
      releaseAvailable: (tag: string) => string
      desktopVersion: (version: string) => string
      backendVersion: (version: string) => string
      clientLabel: (version: string) => string
      connectionSsh: (host: string) => string
      connectionRemote: (host: string) => string
      connectionCloud: (host: string) => string
      connectionCloudTooltip: (host: string) => string
      connectionSshTooltip: (host: string) => string
      connectionRemoteTooltip: (host: string) => string
      backendLabel: (version: string) => string
      commit: (sha: string) => string
      branch: (branch: string) => string
      closeCommandCenter: string
      openCommandCenter: string
      showTerminal: string
      hideTerminal: string
      gateway: string
      backend: string
      messagingStopped: string
      messagingDegraded: (name: string) => string
      gatewayReady: string
      gatewayNeedsSetup: string
      gatewayUnavailable: string
      gatewayChecking: string
      gatewayConnecting: string
      gatewayOffline: string
      gatewayRestarting: string
      gatewayTitle: string
      customizeTitle: string
      hideStatusbar: string
      resetStatusbar: string
      toggleApprovalMode: string
      toggleBackendVersion: string
      toggleCacheHitRate: string
      promptCache: PromptCacheCopy
      toggleCommandCenter: string
      toggleContextUsage: string
      toggleRunningTimer: string
      toggleSessionTimer: string
      toggleTerminal: string
      toggleTokensPerSecond: string
      toggleVersion: string
      toggleFreeTier: string
      toggleWorkspace: string
      moreProjects: string
      cacheHitRateTitle: string
      tokensPerSecondTitle: string
      togglePlanUsage: string
      planUsageTitle: (used: string, resetsIn: string) => string
      agents: string
      closeAgents: string
      openAgents: string
      subagents: (count: number) => string
      failed: (count: number) => string
      running: (count: number) => string
      cron: string
      openCron: string
      webhooks: string
      openWebhooks: string
      starmap: string
      openStarmap: string
      turnRunning: string
      contextUsage: string
      compressions: (count: number) => string
      systemResources: {
        title: string
        loading: string
        gpuUtilization: string
        gpuMemory: string
        ram: string
        unifiedNote: string
        toggle: string
      }
      contextUsagePanel: {
        allowance: {
          failed: (when: string) => string
          freshChat: string
          lastRead: (ago: string) => string
          resetsIn: (when: string) => string
          throttled: (when: string) => string
          title: string
          unavailable: string
          used: (percent: string) => string
        }
        categories: {
          conversation: string
          mcp: string
          memory: string
          rules: string
          skills: string
          subagent_definitions: string
          system_prompt: string
          tool_definitions: string
        }
        compact: {
          action: string
          busyHint: string
          confirm: string
          hint: string
          question: string
          questionNamed: (title: string) => string
          working: string
        }
        empty: string
        loading: string
        percentFull: (percent: number) => string
        title: string
        tokenSummary: (used: string, max: string) => string
      }
      focusedSince: string
      focusedSinceTitle: string
      yoloOn: string
      yoloOff: string
      modelNone: string
      noModel: string
      switchModel: string
      openModelPicker: string
      modelPinned: string
      modelTitle: (provider: string, model: string) => string
      providerModelTitle: (provider: string, model: string) => string
    }
  }

  rightSidebar: RightSidebarTranslations

  preview: {
    tab: string
    pin: string
    unpin: string
    closePane: string
    loading: string
    unavailable: string
    missingTarget: string
    missingTitle: string
    missingBody: (label: string) => string
    opening: string
    hide: string
    openPreview: string
    openInBrowser: string
    openInExternal: string
    popIn: string
    popOut: string
    linkHint: string
    sourceLineTitle: string
    source: string
    renderedPreview: string
    diff: string
    unknownSize: string
    binaryTitle: string
    binaryBody: (label: string) => string
    largeTitle: string
    largeBody: (label: string, size: string) => string
    previewAnyway: string
    truncated: string
    notUtf8: string
    noInlineTitle: string
    noInlineBody: (mimeType: string) => string
    edit: string
    editing: string
    unsavedChanges: string
    saveFailed: (message: string) => string
    saveScopeChanged: string
    diskChangedTitle: string
    diskChangedBody: string
    diskChangedKeepBoth: string
    keepBoth: string
    overwrite: string
    discardReload: string
    console: {
      deselect: string
      select: string
      copyFailed: string
      copyEntry: string
      sendEntry: string
      messages: (count: number) => string
      resize: string
      title: string
      selected: (count: number) => string
      sendToChat: string
      copySelected: string
      copyAll: string
      copy: string
      clear: string
      empty: string
      promptHeader: string
      sentTitle: string
      sentMessage: (count: number) => string
    }
    web: {
      embeddedPreviewHint: string
      appFailedToBoot: string
      serverNotFound: string
      siteSignInTitle: string
      siteSignInBody: string
      siteSignInUser: string
      siteSignInPassword: string
      siteSignInRetry: string
      siteSignInSubmit: string
      siteSignInPopup: string
      leaveTitle: string
      commentsAdded: (count: number, chat: string) => string
      leaveAsk: {
        back: string
        chat: string
        close: string
        forward: string
        move: string
        open: (address: string) => string
        reload: string
      }
      leaveConfirm: string
      leaveGone: string
      printPart: string
      printFailed: string
      leaveStay: string
      permissionAsk: Record<'both' | 'camera' | 'microphone', string>
      permissionAllow: string
      permissionBlock: string
      permissionLasts: string
      permissionSystemRefused: string
      captureAway: Record<'both' | 'camera' | 'microphone', (site: string) => string>
      captureShow: string
      captureEnd: string
      captureStop: Record<'both' | 'camera' | 'microphone', string>
      certificateTitle: string
      certificateBody: string
      certificateLocalBody: string
      certificateOpenAnyway: string
      remoteLoopback: string
      failedToLoad: string
      tryAgain: string
      restarting: string
      askRestart: string
      lookingRestart: (taskId: string) => string
      restartingTitle: string
      restartingMessage: string
      startRestartFailed: (message: string) => string
      restartFailed: string
      hideConsole: string
      showConsole: string
      hideDevTools: string
      openDevTools: string
      zoom: string
      zoomIn: string
      zoomOut: string
      resetZoom: (percent: number) => string
      goBack: string
      goForward: string
      expand: string
      restoreSize: string
      reload: string
      address: string
      addressPlaceholder: string
      stopLoading: string
      searchWeb: (text: string) => string
      recentPages: string
      clearRecentPages: string
      removeRecentPage: (page: string) => string
      blankPageBody: string
      finishedRestarting: (message?: string) => string
      failedRestarting: (message: string) => string
      unknownError: string
      restartedTitle: string
      reloadingNow: string
      restartFailedTitle: string
      restartFailedMessage: string
      stillWorking: string
      workspaceReloading: string
      fileChanged: (url: string) => string
      filesChanged: (count: number, url: string) => string
      watchFailed: (message: string) => string
      moduleMimeDescription: string
      loadFailedConsole: (code: number | undefined, message: string) => string
      unreachableDescription: string
      openTarget: (url: string) => string
      fallbackTitle: string
      annotate: string
      annotateOn: string
      annotateNeedPage: string
      annotateFailed: string
      annotateLost: string
      commenting: string
      addComments: (count: number) => string
      commentPlaceholder: string
      commentTitle: (n: number) => string
      saveComment: string
      cancelComment: string
      vaultFill: string
      vaultTitle: (site: string) => string
      vaultLoading: string
      vaultEmpty: string
      vaultUnlock: (name: string) => string
      vaultOpenSettings: string
      vaultFilled: (label: string) => string
      vaultFillFailed: string
      vaultLoadFailed: string
      vaultPageNotReady: string
    }
    /** The Markdown preview's Export menu (one approved snapshot to Markdown, Word and PDF). */
    reportExport: {
      button: string
      tip: string
      title: string
      snapshotNote: string
      checking: string
      formats: { md: string; docx: string; pdf: string }
      reasons: {
        documents_env_missing: string
        python_docx_missing: string
        needs_word: string
        libreoffice_missing: string
        remote_workspace: string
        not_written: string
      }
      unsupported: string
      preflightFailed: string
      exportAction: (count: number) => string
      exporting: string
      doneTitle: string
      doneMessage: (files: string, folder: string) => string
      skipped: (items: string) => string
      unverified: (formats: string) => string
      openPdf: string
      openCopy: string
      showInFolder: string
      failedTitle: string
    }
    versionHistory: VersionHistoryTranslations
  }

  interfaceMode: {
    title: string
    hint: string
    sessionNote: string
    simple: { label: string; description: string }
    advanced: { label: string; description: string }
    actions: {
      switchToAdvanced: string
      switchToSimple: string
      currentlySimple: string
      currentlyAdvanced: string
    }
  }

  zones: {
    showTabStrip: string
    openInThisPanel: string
    morePanelActions: string
    hideTabStrip: string
    showStripTab: (title: string) => string
    hideStripTab: (title: string) => string
    zoneMenuLabel: (title: string) => string
    lastTabKeptTitle: string
    resizePanes: string
    closePane: string
    lastTabKeptBody: string
    toggleStripTab: (title: string) => string
    minimize: string
    restore: string
    closeRunningTitle: string
    closeRunningBody: string
    closeRunningConfirm: string
    reload: string
    closeOthers: string
    closeToRight: string
    closeAll: string
    newSessionTab: string
    newTab: string
    pluginDisabled: (pluginId: string) => string
    pluginDisabledBody: string
    missingPane: (paneId: string) => string
    editTitle: string
    editHint: string
    reset: string
    templates: string
    custom: string
    newGridLayout: string
    saveCurrentAs: string
    nameLayoutPlaceholder: string
    deletePreset: (name: string) => string
    zoneEditorTitle: string
    editorHintPre: string
    editorHintPost: string
    templateColumns: string
    templateRows: string
    templateGrid: string
    templatePriority: string
    zoneTag: (index: number) => string
    mergeZones: (count: number) => string
    customZoneName: (count: number) => string
    layoutNamePlaceholder: (fallback: string) => string
    saveApply: string
    notExpressible: string
    zoneCount: (count: number) => string
    tabCount: (count: number) => string
    /** A phone tab picker row's actions button (names the tab). */
    tabActions: (title: string) => string
  }

  contextMenu: {
    link: {
      openInApp: string
      openExternal: string
      copyUrl: string
      copyResolvedUrl: string
    }
    image: {
      copyImage: string
      copyImageAddress: string
      saveImageAs: string
    }
    edit: {
      cut: string
      paste: string
      selectAll: string
      addToDictionary: string
    }
    page: {
      copyPageUrl: string
      print: string
      saveAs: string
      inspectElement: string
    }
  }

  assistant: {
    thread: DataPolicyErrorCopy & {
      loadingSession: string
      showEarlier: string
      conversationTimeline: string
      showNewer: string
      loadingResponse: string
      loadingLocalModel: (model: string) => string
      processingPrompt: string
      waitingForModel: (model: string) => string
      waitingForResponse: string
      waitingForNetwork: (host: string) => string
      waitingSlowModel: (model: string) => string
      waitingSlowResponse: string
      stillThinking: string
      reviewingToolOutput: string
      continuingWithModel: (model: string) => string
      finishingUp: string
      resumeWhenBackgroundDone: (count: number) => string
      thinking: string
      thought: string
      thoughtBriefly: string
      thoughtFor: (duration: string) => string
      worked: string
      workedFor: (duration: string) => string
      work: {
        authorized: (name: string) => string
        checkedConnections: string
        checking: string
        complete: string
        connected: (name: string) => string
        couldNotConnect: (name: string) => string
        disabled: (name: string) => string
        dispatched: string
        enabled: (name: string) => string
        failed: string
        installed: (name: string) => string
        openTask: (goal: string) => string
        reconnected: (name: string) => string
        removed: (name: string) => string
        renamed: (name: string) => string
        skipped: (name: string) => string
        tasksComplete: (count: number) => string
        tasksFinished: (done: number, total: number) => string
      }
      turnDuration: (duration: string) => string
      reviewGroup: (count: number) => string
      today: (time: string) => string
      yesterday: (time: string) => string
      copy: string
      refresh: string
      moreActions: string
      branchNewChat: string
      react: string
      /** Reply / quote-reply to an earlier message (HADESK-838). */
      reply: string
      replyingTo: (author: string) => string
      replyTargetUser: string
      replyTargetAgent: string
      cancelReply: string
      dismissError: string
      /** A reply paused for an automatic continuation (store/paused-replies.ts). */
      responseContinuing: string
      responseStopped: string
      /** Greyed notice on a safety-refused turn kept for display, used when the
       *  backend sent none in display_metadata.content_refused.notice. */
      contentRefusedNotice: string
      /** The failed-turn notice, split so the locale's retry phrase can render
       *  as an inline button without changing the sentence around it. */
      failedTurnRetry: {
        before: string
        action: string
        after: string
      }
      /** Layer titles for the structured error card (agent/error_surface.py).
       *  `generic` is the fallback when the backend sent no descriptor. */
      errorLayers: {
        auth: string
        billing: string
        disk: string
        endpoint: string
        gateway: string
        generic: string
        provider: string
        runtime: string
        streaming: string
      }
      /** One plain sentence per layer — what happened and what to do — shown
       *  when the failure code has no dedicated entry in `errorCodes`. */
      errorLayerBodies: {
        auth: string
        billing: string
        disk: string
        endpoint: string
        gateway: string
        generic: string
        provider: string
        runtime: string
        streaming: string
      }
      /** Per failure code (agent/error_classifier.py FailoverReason values plus
       *  the gateway's site codes): a title and one plain sentence saying what
       *  happened and what to do. Function entries take the provider label. */
      errorCodes: Record<ErrorCodeKey, ErrorCardCopy>
      /** Auth layer, keyed on how the provider is credentialed. The OAuth
       *  body is `errorOauthExpired` (already translated per locale). */
      errorAuthKinds: { api_key: ErrorCardCopy; oauth: Pick<ErrorCardCopy, 'title'> }
      /** Collapsed "Details" line holding the raw provider/gateway text. */
      errorDetails: string
      errorHideDetails: string
      errorDetailsCopy: string
      errorCopyRaw: string
      errorContinue: string
      errorOpenProviderSettings: (provider: string) => string
      errorOpenSetupGuide: string
      errorSetupGuideLink: string
      errorOpenModelSettings: string
      errorStartNewChatLink: string
      errorChooseModelLink: string
      errorRetryAtResetShort: (time: string) => string
      errorRateLimitResetBody: (provider: string, time: string) => string
      /** A rate limit that names its reset (Retry-After / resets_at) is a usage quota, not a busy moment. */
      errorRateLimitQuotaTitle: (provider: string) => string
      /** Quota card once its named reset has already passed: Retry works now. */
      errorRateLimitQuotaResetBody: (provider: string) => string
      /** One muted line for an error a later reply in the same chat already got past (history, not a live card). */
      errorResolvedNote: (title: string) => string
      /** Stands in for the provider name when the descriptor carries none. */
      errorGenericProvider: string
      /** Global toast title for a mid-turn gateway `error` event. */
      errorToastTitle: string
      errorRetry: string
      /** Countdown shown while that retry is armed; `wait` is "12m 03s". */
      errorRetryScheduled: (time: string, wait: string) => string
      errorRetryScheduledCancel: string
      /** Escape hatch when Retry would only reproduce SESSION_NOT_OWNED (#106217). */
      errorStartNewSession: string
      errorSwitchProvider: string
      errorChooseModel: string
      /** usage_window: one click to the plan's recommended model; `note` is "free" / "included". */
      errorSwitchToModel: (model: string, note: string) => string
      errorSwitchModelFailed: string
      /** usage_window: turn on Keep going on credits, then re-run the turn. */
      errorUseCredits: string
      errorUseCreditsFailed: string
      /** usage_window with no balance: opens Settings → Billing to add credits. */
      errorAddCredits: string
      /** Error card button: opens Settings → Billing in-app (Keep going, buy credits). */
      errorOpenBillingSettings: string
      /** Error card body when a Nous account is out of credits (its button opens Settings → Billing). */
      errorCompressConversation: string
      errorCompressFailed: string
      errorOpenHermesFolder: string
      errorOpenHermesFolderFailed: string
      errorUpdateApiKey: string
      /** One-click recovery for an expired/revoked OAuth grant: re-runs that
       *  provider's sign-in flow (auth layer, authKind 'oauth'). */
      errorSignInAgain: (provider: string) => string
      /** Free-tier refusals: opens the free sign-in dialog (signing in is free and lifts the refusal). */
      errorSignInFreeTier: string
      /** A message sent before any provider was set up; `action` opens provider setup. */
      errorProviderMissing: { action: string; body: string; title: string }
      errorConnectProvider: string
      /** Explains WHY the turn failed for an OAuth 401 — the raw body
       *  ("HTTP 401: User not found.") doesn't say "sign in again". */
      errorOauthExpired: (provider: string) => string
      errorOpenLogs: string
      errorOpenLogsFailed: string
      errorOpenDesktopLogs: string
      errorSendDiagnostics: string
      filesChanged: (count: number) => string
      reviewChanges: string
      readAloudFailed: string
      /** Caption group of lines Voice Chat said that are not the answer. */
      saidAloud: string
      /** Lead of a caption row with words the user said to a live voice that answered them itself. */
      youSaid: string
      preparingAudio: string
      stopReading: string
      readAloud: string
      copyFullResponse: string
      readAloudFullResponseHint: string
      editMessage: string
      expandMessage: string
      pinPrompts: string
      unpinPrompts: string
      scrollToBottom: string
      stop: string
      restorePrevious: string
      restoreCheckpoint: string
      restoreFromHere: string
      restoreTitle: string
      restoreBody: string
      restoreConfirm: string
      restoreNext: string
      goForward: string
      sendEdited: string
      attachingFile: string
    }
    approval: ApprovalCopy
    clarify: ClarifyCopy
    themePicker: ThemePickerCopy
    catalogInstall: CatalogInstallTranslations
    mcpSetup: {
      signInGatewayOld: string
      signInNoAddress: string
      signInDeclined: string
      signInTimedOut: string
      installTitle: string
      updateTitle: string
      enableTitle: string
      disableTitle: string
      removeTitle: string
      authorizeTitle: string
      installAction: string
      updateAction: string
      enableAction: string
      disableAction: string
      removeAction: string
      authorizeAction: string
      installed: (server: string) => string
      updated: (server: string) => string
      enabled: (server: string) => string
      disabled: (server: string) => string
      removed: (server: string) => string
      authorized: (server: string) => string
      failed: (server: string) => string
      toolCount: (count: number) => string
      launchCommand: (target: string) => string
      launchRemote: (target: string) => string
      launchPrevious: (target: string) => string
      /** The env var names a stdio server adds (comma-joined); values never reach the card. */
      launchEnv: (keys: string) => string
      launchCwd: (dir: string) => string
      envRequired: string
      sendFailed: string
      reloadFailed: string
      gatewayDisconnected: string
    }
    reactions: {
      loading: string
      empty: string
      more: string
      reactedByHermes: string
    }
    embeds: {
      spotify: string
      youtube: string
      openDiagram: string
      holdToZoom: string
      failedToLoad: (label: string) => string
    }
    interAgent: {
      messageFrom: (name: string) => string
      repliedTo: (name: string) => string
      showMessage: string
      showReply: string
    }
    tool: {
      copyCode: string
      renderingImage: string
      copyOutput: string
      copyCommand: string
      copyContent: string
      copyUrl: string
      copyResults: string
      copyQuery: string
      copyFile: string
      copyPath: string
      payload: string
      steps: (count: number) => string
      failedCalls: (count: number) => string
      notRecordedCalls: (count: number) => string
      drafting: {
        browser: string
        command: string
        delegate: string
        edit: string
        lookup: string
        other: string
        page: string
        search: string
      }
      skillActivity: {
        loading: string
        loaded: string
        loadFailed: string
        readingResource: string
        readResource: string
        resourceFailed: string
        listing: string
        listed: string
        listFailed: string
        unavailable: string
      }
      outputAlt: string
      rawResponse: string
      copyActivity: string
      recoveredOne: string
      recoveredMany: (count: number) => string
      failedOne: string
      failedMany: (count: number) => string
      statusRunning: string
      /** Delegate card summary: settled children of the call, out of all of them. */
      delegateDone: (done: number, total: number) => string
      delegateRunning: (count: number) => string
      /** Children not started yet or not being watched. */
      delegateWaiting: (count: number) => string
      delegateCancelled: (count: number) => string
      statusError: string
      statusRecovered: string
      statusDone: string
      /** Over-budget / rejected memory write title — not "Saved to memory". */
      resultUnavailable: string
      resultInterrupted: string
      /** A failed app (connector) call that was sent with no answer showing how it ended (`OUTCOME_UNKNOWN`). */
      connectorOutcome: {
        unknown: string
        /** One sentence in the expanded row: what the outcome means for the app. */
        unknownDetail: string
      }
      memoryWriteNoted: string
      previewSummary: (size: string) => string
      previewSummaryUnknown: string
      showAllOutput: string
      loadingFullOutput: string
      loadFullOutputFailed: string
      retryLoadFullOutput: string
      inputLabel: string
      outputLabel: string
      noOutput: string
      copyInput: string
      inputTruncated: (shown: number, total: number) => string
      usingIntegration: (service: string) => string
      usedIntegration: (service: string) => string
      usedIntegrationsTwo: (first: string, second: string) => string
      usedIntegrationsMore: (first: string, second: string, extra: number) => string
      nativeTitles: Record<
        | 'delegate_task'
        | 'desktop_project'
        | 'kanban_attach'
        | 'kanban_attach_url'
        | 'kanban_attachments'
        | 'kanban_block'
        | 'kanban_comment'
        | 'kanban_complete'
        | 'kanban_create'
        | 'kanban_heartbeat'
        | 'kanban_link'
        | 'kanban_list'
        | 'kanban_request_changes'
        | 'kanban_request_review'
        | 'kanban_schedule'
        | 'kanban_show'
        | 'kanban_unblock'
        | 'manage_connections'
        | 'session_search'
        | 'skill_manage'
        | 'skill_view'
        | 'skills_list'
        | 'text_to_speech',
        { done: string; pending: string }
      >
      actions: {
        read: string
        reading: string
        opened: string
        opening: string
        failedToOpen: string
        searched: string
        searching: string
        ran: string
        running: string
        ranCode: string
        runningCode: string
        blocked: string
      }
      prefixes: {
        browser: string
        web: string
      }
      titleTemplates: {
        actionCommand: (action: string, command: string) => string
        actionQuoted: (action: string, value: string) => string
        actionTarget: (action: string, target: string) => string
        prefixedDone: (prefix: string, action: string) => string
        runningPrefixedTool: (prefix: string, action: string) => string
        runningTool: (action: string) => string
      }
      /** The cron tool's row, direct or through the tool_call bridge: one label for both. */
      cronRow: {
        savedNotScheduled: string
        running: string
        /** A job the user unticked on a batched schedule card: neutral, never a failure. */
        leftOut: (name: string) => string
        leftOutUnnamed: string
        proposed: (name: string) => string
        proposedUnnamed: string
        done: Record<CronRowAction, (name: string) => string>
        /** The same, when the result names no job. */
        unnamed: Record<CronRowAction, string>
      }
      titles: Record<ToolTitleKey, ToolTitleCopy>
    }
  }

  prompts: {
    gatewayDisconnected: string
    reconnect: string
    sudoSendFailed: string
    sudoRequestClosed: string
    secretSendFailed: string
    sudoTitle: string
    sudoDesc: string
    sudoCommandUnavailable: string
    sudoInstallDesc: string
    sudoPlaceholder: string
    secretTitle: string
    secretDesc: string
    secretPlaceholder: string
    vaultUnlockSendFailed: string
    vaultUnlockTitle: (name: string) => string
    vaultUnlockDesc: (name: string) => string
    vaultSaveSendFailed: string
    vaultSaveTitle: (site: string) => string
    vaultSaveDesc: (origin: string) => string
    vaultSaveIdentifierLabel: string
    vaultSaveIdentifierPlaceholder: string
    vaultSavePasswordPlaceholder: string
    vaultSaveFootnote: string
    vaultSaveDecline: string
    vaultSaveConfirm: string
    vaultCodeSendFailed: string
    vaultCodeTitle: (site: string) => string
    vaultCodeDesc: (site: string) => string
    vaultCodeLabel: string
    vaultCodeFootnote: string
    vaultCodeSkip: string
    vaultCodeConfirm: string
    vaultUnlockPlaceholder: string
    vaultUnlockKeepLocked: string
    vaultUnlockConfirm: string
  }

  desktop: {
    audioReadFailed: string
    sessionUnavailable: string
    sessionOwnerConflictTitle: string
    sessionOwnerConflictBody: string
    sessionOpenFailed: string
    createSessionFailed: string
    promptFailed: string
    providerCredentialRequired: string
    emptySlashCommand: string
    slashCommandIgnoredTitle: string
    slashCommandIgnoredBody: string
    desktopCommands: string
    skillCommandsAvailable: (count: number) => string
    warningLine: (message: string) => string
    yoloArmed: string
    yoloOff: string
    yoloSystem: (active: boolean) => string
    yoloTitle: string
    yoloToggleFailed: string
    profileStatus: (current: string) => string
    unknownProfile: string
    noProfileNamed: (target: string, available: string) => string
    newChatsProfile: (name: string) => string
    setProfileFailed: string
    sttDisabled: string
    sttCheckFailed: string
    stopFailed: string
    stopRetry: string
    stopHoldNotStored: string
    regenerateFailed: string
    editFailed: string
    editTurnUnavailable: string
    rewindTargetUnknown: string
    resumeFailed: string
    readOnlyTranscriptTitle: string
    readOnlyTranscriptBody: string
    readOnlyTranscriptSendBlocked: string
    machineUnreachable: (machine: string) => string
    chatUpdatesPaused: string
    chatReconnecting: string
    sessionReconnectFailed: string
    resumeStrandedTitle: string
    resumeStrandedBody: string
    poolSlotTimeoutBody: string
    poolSlotTimeoutOpenSettings: string
    resumeRetry: string
    nothingToBranch: string
    branchNeedsChat: string
    sessionBusy: string
    branchStopCurrent: string
    branchNoText: string
    branchHistoryMissing: string
    branchHistoryTooLarge: string
    branchHistoryUnreadable: string
    branchTitle: (n: number) => string
    branchFailed: string
    deleteFailed: string
    archived: string
    archiveFailed: string
    restored: string
    unarchiveFailed: string
    cwdChangeFailed: string
    cwdStagedTitle: string
    cwdStagedMessage: string
    modelSwitchConfirmBody: string
    modelSwitchConfirmLabel: string
    modelSwitchConfirmTitle: (model: string) => string
    modelSwitchConfirmTitleFallback: string
    modelSwitchFailed: string
    modelSwitchKeepLabel: string
    modelSwitchStaleNotice: string
    hydrationSyncing: (profile: string) => string
    sessionExported: string
    sessionExportFailed: string
    imageSaved: string
    generatedImage: string
    downloadStarted: string
    restartToUseSaveImage: string
    restartToSaveImages: string
    imageDownloadFailed: string
    openImage: string
    removeReference: string
    downloadImage: string
    savingImage: string
    previousImage: string
    nextImage: string
    zoomIn: string
    zoomOut: string
    resetZoom: string
    imagePreviewFailed: string
    couldnLoadImage: (name: string) => string
    loadingImage: (name: string) => string
    imageAttach: string
    imageWriteFailed: string
    imageAttachFailed: string
    attachFailed: string
    pastedContent: string
    pasteAttachFailed: string
    attachImages: string
    clipboard: string
    noClipboardImage: string
    clipboardFileElsewhere: string
    clipboardPasteFailed: string
    dropFiles: string
    dropFilesMore: (count: number) => string
    handoff: {
      pickPlatform: string
      success: (platform: string) => string
      systemNote: (platform: string) => string
      failed: (error: string) => string
      timedOut: string
      waitingForLogin: (platform: string) => string
      startMessaging: string
    }
  }

  tips: {
    close: string
    /** Keyed by `TipId`, so a new tip without copy is a type error. Plus the
     *  campaign tips, which live outside the rotation's catalog: they carry
     *  a button, and `action` is its label. */
    items: Record<TipId, { title: string; text: string }> & {
      'local-runtime-update': { title: string; text: string; action: string }
    }
  }

  /** The one-line description under each page's H1 (HADESK-387). */
  pageDescriptions: {
    inbox: string
    library: string
    agent: string
    providers: string
    toolsKeys: string
    mainModel: string
    behavior: string
    projectsDiscovery: string
  }

  errors: {
    genericFailure: string
    boundaryTitle: string
    boundaryDesc: string
    boundaryDetails: string
    sendDiagnostics: string
    reloadWindow: string
    openLogs: string
  }

  ui: {
    search: {
      clear: string
    }
    logs: {
      bottom: string
      search: string
      top: string
    }
    pagination: {
      label: string
      previous: string
      previousAria: string
      next: string
      nextAria: string
    }
    sidebar: {
      title: string
      description: string
      toggle: (open: boolean) => string
    }
  }
}
