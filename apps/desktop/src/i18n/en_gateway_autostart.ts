import type { GatewayAutostartCopy } from './types_gateway_autostart'

export const enGatewayAutostart: GatewayAutostartCopy = {
  title: 'Keep Hermes running in the background',
  description: 'Start at login so mobile, messaging, and routines stay connected.',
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
