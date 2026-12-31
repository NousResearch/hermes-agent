import type { Translations } from './types'

// The boot screen's copy (including the update-hold screen), composed by en.ts.
export const enBoot = {
  boot: {
    ready: 'Hermes Desktop is ready',
    loadingDesktopHeadline: 'Loading the desktop app...',
    loadingSubtitle: 'It opens here as soon as your agent is ready. This can take a moment.',
    desktopBootFailedWithMessage: message => `Desktop boot failed: ${message}`,
    steps: {
      connectingGateway: 'Connecting live desktop gateway',
      loadingSettings: 'Loading Hermes settings',
      loadingSessions: 'Loading recent sessions',
      retryingRemoteBackend: 'Reconnecting to the remote Hermes backend…',
      startingDesktopConnection: 'Starting desktop connection',
      startingHermesDesktop: 'Starting Hermes Desktop…'
    },
    // The Webapp's boot copy: a browser tab does not name the Desktop app (lib/boot-copy).
    webapp: {
      ready: 'Hermes is ready',
      loadingHeadline: 'Loading the web app...',
      steps: {
        startingConnection: 'Starting connection',
        startingHermes: 'Starting Hermes…'
      }
    },
    errors: {
      backgroundExited:
        'The service that runs your chats closed unexpectedly. Restart it to keep going — your chats and settings are safe.',
      backgroundExitedDuringStartup: 'Hermes stopped right after it started.',
      backendStopped: 'Hermes stopped working in the background',
      restartHermes: 'Restart Hermes',
      openLogs: 'Open logs',
      desktopBootFailed: "Hermes couldn't start",
      gatewayConnectionLost: 'Hermes lost its connection',
      gatewayConnectionLostDetail:
        'Still trying to reconnect. You can keep reading and drafting. If this keeps up, reconnect now or check your connection settings.',
      reconnectNow: 'Reconnect now',
      connectionSettings: 'Connection settings',
      machineUpdating: machine => `Hermes on ${machine} is being updated`,
      machineUpdatingDetail: 'Its chats open again when the update finishes. Hermes reconnects by itself.',
      gatewayStopped: machine => (machine ? `Hermes is stopped on ${machine}` : 'Hermes is stopped on that machine'),
      gatewayStoppedDetail: 'Someone stopped it there, so Hermes did not start it again by itself. Start it when you need its chats.',
      startStoppedGateway: 'Start Hermes',
      gatewaySignInRequired: 'Your remote Hermes signed you out',
      gatewaySignInRequiredDetail: 'Sign in again to reconnect. Your chats and settings are safe.',
      signInAgain: 'Sign in again',
      machineSignedOut: machine => `Signed out of ${machine}`,
      ipcBridgeUnavailable: "Hermes Desktop couldn't talk to its own background layer. Restart the app."
    },
    // Plain causes for a local backend boot failure (`classifyBootFailure`);
    // the raw output stays behind "Show recent logs".
    causes: {
      exitedEarly: "Hermes' background service stopped right after starting.",
      timedOut: "Hermes' background service didn't answer in time.",
      permission: "Hermes couldn't write to its data folder (permission problem).",
      diskFull: 'The disk is full, so Hermes could not start.',
      portInUse: 'Another program is using the network port Hermes needs.',
      installMissing: "Part of Hermes' installation is missing. Choose Repair install to put it back.",
      savedState: "This version of Hermes can't read some of your saved work, so it didn't start.",
      storageCorrupt:
        "A file that stores your chats is damaged, so Hermes can't open it. Follow the recovery guide to get back the chats still in that file, then try again."
    },
    failure: {
      title: "Hermes couldn't start",
      description:
        "Hermes' background service didn't come up. Try one of the recovery steps below. Nothing here deletes your chats or settings.",
      details: 'Details',
      remoteTitle: 'Remote gateway sign-in required',
      remoteDescription:
        'Your remote gateway session has expired. Sign in again to reconnect. Nothing here deletes your chats or settings.',
      webappTitle: 'Sign in to Hermes',
      webappDescription: 'Run hermes webapp on this computer to sign this browser in.',
      retry: 'Retry',
      repairInstall: 'Repair install',
      useLocalGateway: 'Use local gateway',
      gatewaySettings: 'Gateway settings',
      back: 'Back',
      openLogs: 'Open logs',
      repairHint: 'Repair re-runs the installer and can take a few minutes on a fresh machine.',
      bundledReinstallHint:
        'This bundled install can’t repair itself from inside the app — reinstall the app to restore its backend.',
      reinstallApp: 'Reinstall the app',
      savedStateGuide: 'Open recovery guide',
      savedStateHint:
        'If you recently moved to an older version of Hermes, install the newer one again. Otherwise, use the guide to restore your chats from before the update.',
      remoteSignInHint: signInLabel =>
        `Signs out of the saved remote browser session, then opens ${signInLabel}. Use local gateway to switch to the bundled backend instead.`,
      signOutAndSignIn: 'Sign out & sign in',
      remoteFailureHint: 'Check the gateway URL and sign-in under Gateway settings, or switch to the local gateway.',
      cloudDownTitle: 'Nous Cloud agent is down',
      cloudDownDescription:
        'The Nous-managed cloud agent this gateway connects to is returning a server error. It cannot be restarted from here — check its status, switch to the local gateway, or get support.',
      cloudDownHint:
        'The buttons below open the Nous Portal (instance status and controls) and our Discord for support.',
      cloudDownCheckPortal: 'Check Portal status',
      cloudDownDiscord: 'Get help on Discord',
      hideRecentLogs: 'Hide recent logs',
      showRecentLogs: 'Show recent logs',
      signedInTitle: 'Signed in',
      signedInMessage: 'Reconnecting to the remote gateway…',
      signInIncompleteTitle: 'Sign-in incomplete',
      signInIncompleteMessage: 'The login window closed before authentication finished.',
      browserSignInIncompleteMessage: 'Sign-in was not completed in the browser.',
      signInFailed: 'Sign-in failed',
      signInToRemoteGateway: 'Sign in to remote gateway',
      signInWithProvider: provider => `Sign in with ${provider}`,
      identityProvider: 'your identity provider'
    },
    updateHold: {
      title: 'An earlier update still holds Hermes',
      titleUnverified: "Hermes can't confirm the last update finished",
      description:
        "Hermes is holding off on starting so it can't load files an update may still be changing. It starts by itself as soon as the hold ends.",
      heldByProcess: pid =>
        `The update (process ${pid}) exited, but a process it started still holds the Hermes install.`,
      heldUnknown: 'An update exited, but a process it started still holds the Hermes install.',
      unverified: "The update helper couldn't check who owns the Hermes install right now. Hermes keeps checking.",
      since: time => `Waiting since ${time}`,
      lastChecked: time => `Last checked ${time}`,
      recoveryHint:
        'This usually clears in a few minutes. If it does not: quit Hermes, end leftover git or hermes processes (or restart the computer), then open Hermes again.',
      checkAgain: 'Check again',
      quit: 'Quit Hermes',
      openLogs: 'Open logs',
      startAnyway: 'Start anyway…',
      confirmTitle: 'Start Hermes while the update still holds it?',
      confirmBody:
        "The leftover update process may still be changing Hermes' files. Starting now can load a half-updated install, which may not work until you run the update again. Hermes records this choice in its log and leaves the update marker in place.",
      confirmKeepWaiting: 'Keep waiting',
      confirmStart: 'Start anyway',
      startAnywayRefused: 'What holds the install changed before Hermes could start. Review it and try again.'
    },
    crashNotice: {
      rendererTitle: 'Hermes reloaded its window',
      rendererMessage: reason =>
        `The window stopped unexpectedly (Chromium reported: ${reason}) and Hermes reloaded it. Chats saved before then are kept.`,
      killedHint:
        '“killed” means something outside the window ended it — often the system reclaiming memory, but it can be another program too.',
      uncleanTitle: "Hermes didn't close normally last time",
      uncleanMessage:
        'Hermes last stopped without a normal quit — for example a crash, a force-quit, the system ending it when memory ran low, or the computer shutting down. Chats saved before then are kept; a reply that was still in progress may be incomplete.',
      nextSteps:
        'If this happens again, open the logs or run hermes debug share --local in a terminal. Review the report and remove private details before sharing it with support. This notice sends nothing.',
      openLogs: 'Open logs',
      getHelp: 'Get help'
    }
  }
} satisfies Pick<Translations, 'boot'>
