import type { GatewayAutostartCopy } from './types_gateway_autostart'

export const enGatewayAutostart: GatewayAutostartCopy = {
  sectionTitle: 'Startup',
  title: 'Start Hermes at login',
  description: 'Keeps mobile, messaging, and routines connected.',
  descriptionOff: 'Only stays connected while Hermes is open.',
  status: {
    updating: 'Updating login service…',
    off: 'Off · stops when you log out',
    activeLaunchd: 'Active · macOS LaunchAgent',
    activeSystemd: 'Active · systemd user service',
    activeWindows: 'Active · Windows login startup',
    activeGeneric: 'Active · login service installed'
  },
  applyFailed: "Couldn't set Hermes to start at login. You can turn it on later in Settings.",
  loadFailed: "Couldn't read the background setting",
  saveFailed: "Couldn't change the background setting",
  unavailable: {
    managed: 'Your system configuration manages this, so Hermes cannot change it here.',
    aliasUnavailable:
      'Turn on the Hermes app execution alias in Windows Settings > Apps > Advanced app settings > App execution aliases, then try again.',
    container: 'Not available when Hermes runs in a container.',
    unsupported: 'This computer cannot start Hermes at login.'
  }
}
