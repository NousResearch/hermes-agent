import { translateNow } from '@/i18n'
import { DEFAULT_AGENT_NAME } from '@/lib/machine-label'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'

const savedRow = (connectionId: null | string | undefined) =>
  $connectionsRegistry.get()?.connections.find(row => row.id === connectionId)

/** The saved name of another machine; null for this computer or an unsaved gateway. */
export function otherMachineName(connectionId: null | string | undefined): null | string {
  const row = savedRow(connectionId)

  return row && row.kind !== 'local' ? row.label.trim() || null : null
}

/** "Signed out of Studio box"; the generic line for a gateway with no saved name. */
export function signedOutTitle(connectionId: null | string | undefined): string {
  const machine = savedRow(connectionId)?.label.trim()

  return machine
    ? translateNow('boot.errors.machineSignedOut', machine)
    : translateNow('boot.errors.gatewaySignInRequired')
}

/** The agent and machine a provider login belongs to ("Research (Studio box)"). Null when there is only
 *  one it could be: the default agent on the only machine. */
export function loginOwnerName(connectionId: null | string, profile: null | string | undefined): null | string {
  const agent = profile?.trim() || 'default'
  const severalMachines = ($connectionsRegistry.get()?.connections.length ?? 0) > 1

  if (agent === 'default' && !severalMachines) {
    return null
  }

  const listed = $fleetRoster.get()?.agents.find(row => row.connectionId === connectionId && row.profile === agent)
  const titled = listed?.profileMetadata?.title?.trim() || listed?.profileMetadata?.display_name?.trim()
  const name = titled || (agent === 'default' ? DEFAULT_AGENT_NAME : agent)
  // The saved label as it is, an address too: it is what tells two machines apart here.
  const machine = severalMachines ? savedRow(connectionId)?.label.trim() : ''

  return machine && machine !== name ? `${name} (${machine})` : name
}

/** `loginOwnerName`, live. */
export function useLoginOwnerName(
  connectionId: null | string | undefined,
  profile: null | string | undefined
): null | string {
  return useStoresSelector([$connectionsRegistry, $fleetRoster], () => loginOwnerName(connectionId ?? null, profile))
}

/** Who a setup sheet saves to. A blank profile is the agent that backend was started for, whose name the app does
 *  not know: only the machine is named. */
export function setupTargetName(connectionId: null | string | undefined, profile: null | string | undefined) {
  return profile?.trim() ? loginOwnerName(connectionId ?? null, profile) : savedRow(connectionId)?.label.trim() || null
}

/** `setupTargetName`, live. */
export function useSetupTargetName(connectionId: null | string | undefined, profile: null | string | undefined) {
  return useStoresSelector([$connectionsRegistry, $fleetRoster], () => setupTargetName(connectionId, profile))
}
