import type { GatewayAutostartCopy } from './types_gateway_autostart'

export const enGatewayAutostart: GatewayAutostartCopy = {
  sectionTitle: 'Startup',
  title: 'Run Hermes in the background at login',
  tooltip:
    'Routines and phone connections work without opening the app. If this is off, open Hermes after you log in to use them.',
  changeLater: {
    portal: 'You can change this anytime in Settings → System → Startup.',
    classic: 'You can change this anytime in Settings → Gateway.'
  },
  infoLabel: 'About running Hermes in the background',
  status: {
    updating: 'Updating…',
    activeLaunchd: 'Active · macOS LaunchAgent',
    activeSystemd: 'Active · systemd user service',
    activeWindows: 'Active · Windows login startup',
    activeGeneric: 'Active · login service installed'
  },
  applyFailed: "Couldn't turn on running in the background. You can change this later in Settings.",
  loadFailed: "Couldn't read the background setting",
  saveFailed: "Couldn't change the background setting",
  unavailable: {
    managed: 'Your system configuration manages this, so Hermes cannot change it here.',
    aliasUnavailable:
      'Turn on the Hermes app execution alias in Windows Settings > Apps > Advanced app settings > App execution aliases, then try again.',
    container: 'Not available when Hermes runs in a container.',
    unsupported: "This computer can't run Hermes in the background at login."
  }
}
