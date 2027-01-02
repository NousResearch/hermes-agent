// The boot screen's string surface (including the update-hold screen); `Translations.boot`.
export interface BootTranslations {
  ready: string
  /** The one line the loading screen leads with while the app boots (native Desktop). */
  loadingDesktopHeadline: string
  /** The quiet line under the loading screen's headline, native Desktop and Webapp alike. */
  loadingSubtitle: string
  desktopBootFailedWithMessage: (message: string) => string
  steps: {
    connectingGateway: string
    loadingSettings: string
    loadingSessions: string
    retryingRemoteBackend: string
    startingDesktopConnection: string
    startingHermesDesktop: string
  }
  /**
   * Boot/loading copy for the browser-hosted renderer (the Webapp): a browser tab runs the same
   * cold-boot flow but is not the Desktop app, so its steps and ready message never name one.
   * `lib/boot-copy` selects these under `hostHas('webappCopy')`; native Desktop keeps the
   * `steps`/`ready` copy above.
   */
  webapp: {
    ready: string
    /** The loading screen's headline in a browser tab: never names the Desktop app. */
    loadingHeadline: string
    steps: {
      startingConnection: string
      startingHermes: string
    }
  }
  errors: {
    backgroundExited: string
    backgroundExitedDuringStartup: string
    backendStopped: string
    restartHermes: string
    openLogs: string
    desktopBootFailed: string
    gatewayConnectionLost: string
    gatewayConnectionLostDetail: string
    machineUpdating: (machine: string) => string
    machineUpdatingDetail: string
    /** The machine's gateway was stopped there on purpose; the machine is empty when it has no name. */
    gatewayStopped: (machine: string) => string
    gatewayStoppedDetail: string
    startStoppedGateway: string
    reconnectNow: string
    connectionSettings: string
    gatewaySignInRequired: string
    gatewaySignInRequiredDetail: string
    signInAgain: string
    machineSignedOut: (machine: string) => string
    ipcBridgeUnavailable: string
  }
  causes: {
    exitedEarly: string
    timedOut: string
    permission: string
    diskFull: string
    portInUse: string
    installMissing: string
    savedState: string
    storageCorrupt: string
  }
  failure: {
    title: string
    description: string
    details: string
    remoteTitle: string
    remoteDescription: string
    webappTitle: string
    webappDescription: string
    retry: string
    repairInstall: string
    useLocalGateway: string
    gatewaySettings: string
    back: string
    openLogs: string
    repairHint: string
    bundledReinstallHint: string
    reinstallApp: string
    savedStateGuide: string
    savedStateHint: string
    remoteSignInHint: (signInLabel: string) => string
    signOutAndSignIn: string
    remoteFailureHint: string
    cloudDownTitle: string
    cloudDownDescription: string
    cloudDownHint: string
    cloudDownCheckPortal: string
    cloudDownDiscord: string
    hideRecentLogs: string
    showRecentLogs: string
    signedInTitle: string
    signedInMessage: string
    signInIncompleteTitle: string
    signInIncompleteMessage: string
    browserSignInIncompleteMessage: string
    signInFailed: string
    signInToRemoteGateway: string
    signInWithProvider: (provider: string) => string
    identityProvider: string
  }
  // The blocked boot screen while an earlier update still holds the install (R8 D3).
  updateHold: {
    title: string
    titleUnverified: string
    description: string
    heldByProcess: (pid: number) => string
    heldUnknown: string
    unverified: string
    since: (time: string) => string
    lastChecked: (time: string) => string
    recoveryHint: string
    checkAgain: string
    quit: string
    openLogs: string
    startAnyway: string
    confirmTitle: string
    confirmBody: string
    confirmKeepWaiting: string
    confirmStart: string
    startAnywayRefused: string
  }
  /** One-time notice after Hermes recovered from a renderer death or an abnormal last exit. */
  crashNotice: {
    rendererTitle: string
    rendererMessage: (reason: string) => string
    killedHint: string
    uncleanTitle: string
    uncleanMessage: string
    nextSteps: string
    openLogs: string
    getHelp: string
  }
}
