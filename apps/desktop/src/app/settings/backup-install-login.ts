import type { DesktopCloudAgent } from '@/global'
import { NO_GATEWAY_CODE } from '@/lib/cloud-gateway-route'

import type { CloudMachinesBridge, CloudMachinesSnapshot } from '../../../electron/cloud-machines-types'

/** The install account's listing error for a Nous sign-in that predates the Hermes Cloud scope. */
export const CLOUD_SCOPE_REQUIRED = 'cloud_scope_required'

export type InstallLogin =
  /** This Hermes is signed in to Nous Portal (Settings ▸ Providers) and may list its cloud machines. */
  | { agents: DesktopCloudAgent[]; kind: 'machines' }
  /** Signed in, but without the Hermes Cloud scope: one re-consent, not a sign-in. */
  | { kind: 'consent' }
  /** No install login (or a gateway too old to say): the transfer falls back to its own sign-in. */
  | { kind: 'none' }
  /** No listing has succeeded (failed, still loading, or unreadable): not an empty account; offer
   *  Retry. *message* is the listing's own error, '' when it gave none. */
  | { kind: 'error'; message: string }

const errorText = (error: unknown) => (error instanceof Error ? error.message : String(error))
/** No install login to use: a gateway too old to list machines (404), or none answering here at
 *  all (`no_gateway`: a remote-only Desktop, whose local gateway is asked passively and never
 *  started). Either way the transfer uses Desktop's own Portal sign-in instead. */
const noInstallLogin = (error: unknown) =>
  /^404\b/.test(errorText(error)) || (error as { code?: unknown } | null)?.code === NO_GATEWAY_CODE

const listable = (snapshot: CloudMachinesSnapshot) => snapshot.accounts.filter(entry => entry.account)
const listed = (entry: CloudMachinesSnapshot['accounts'][number]) => entry.listedAt !== null && entry.errorCode === null

/**
 * The cloud machines this Hermes's own Nous Portal login (the one Settings ▸ Providers uses) can
 * reach, read from the attached gateway (`/api/cloud/machines`). The gateway mints each machine's
 * pass itself, so connecting to one needs no further sign-in. With no good listing yet (never run, or
 * failed) it is run here, so Retry lists again; one refused for the missing Cloud scope asks for
 * consent only, and one that still fails is an error, never an empty account.
 */
export async function installLogin(bridge: CloudMachinesBridge | undefined): Promise<InstallLogin> {
  let snapshot: CloudMachinesSnapshot
  try {
    snapshot = bridge ? await bridge.snapshot() : { accounts: [], portalBaseUrl: '', self: { machineId: null } }
  } catch (error) {
    // No gateway to ask, or one too old to list machines: Desktop's own Portal sign-in instead. Any
    // other failure to read it (a 502 while the gateway restarts) is an error to retry.
    return noInstallLogin(error) ? { kind: 'none' } : { kind: 'error', message: errorText(error) }
  }
  let accounts = listable(snapshot)
  if (!bridge || !accounts.length) {
    return { kind: 'none' }
  }
  if (!accounts.some(listed)) {
    try {
      accounts = listable(await bridge.refresh(accounts[0].account.id))
    } catch (error) {
      // The refresh records its refusal on the account; read it below.
      try {
        accounts = listable(await bridge.snapshot())
      } catch {
        return { kind: 'error', message: errorText(error) }
      }
    }
  }
  if (!accounts.some(listed)) {
    if (accounts.some(entry => entry.errorCode === CLOUD_SCOPE_REQUIRED)) {
      return { kind: 'consent' }
    }
    // Failed, or still loading / never run after the refresh: unresolved is not an empty account.
    const failed = accounts.find(entry => entry.errorCode !== null || entry.error !== null)
    return { kind: 'error', message: failed?.error ?? failed?.errorCode ?? '' }
  }
  const agents = accounts
    .flatMap(entry => entry.machines)
    .filter(machine => !machine.self && !machine.missing)
    .map(machine => ({
      dashboardGatewayState: machine.dashboardGatewayState,
      dashboardUrl: machine.dashboardUrl,
      id: machine.id,
      name: machine.name,
      status: machine.status
    }))
  return { agents, kind: 'machines' }
}
