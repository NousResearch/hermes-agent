import type { DesktopCloudAgent } from '@/global'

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
  /** The listing failed and none has succeeded yet: not an empty account; offer Retry. */
  | { kind: 'error'; message: string }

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
  } catch {
    return { kind: 'none' }
  }
  let accounts = listable(snapshot)
  if (!bridge || !accounts.length) {
    return { kind: 'none' }
  }
  if (!accounts.some(listed)) {
    try {
      accounts = listable(await bridge.refresh(accounts[0].account.id))
    } catch {
      // The refresh records its refusal on the account; read it below.
      accounts = listable(await bridge.snapshot())
    }
  }
  if (!accounts.some(listed)) {
    if (accounts.some(entry => entry.errorCode === CLOUD_SCOPE_REQUIRED)) {
      return { kind: 'consent' }
    }
    const failed = accounts.find(entry => entry.errorCode !== null || entry.error !== null)
    if (failed) {
      return { kind: 'error', message: failed.error ?? failed.errorCode ?? '' }
    }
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
