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

const listable = (snapshot: CloudMachinesSnapshot) => snapshot.accounts.filter(entry => entry.account)

/**
 * The cloud machines this Hermes's own Nous Portal login (the one Settings ▸ Providers uses) can
 * reach, read from the attached gateway (`/api/cloud/machines`). The gateway mints each machine's
 * pass itself, so connecting to one needs no further sign-in. A listing that has never run is run
 * once here; one refused for the missing Cloud scope asks for consent only.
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
  if (accounts.every(entry => entry.listedAt === null && entry.errorCode === null)) {
    try {
      accounts = listable(await bridge.refresh(accounts[0].account.id))
    } catch {
      // The refresh records its refusal on the account; read it below.
      accounts = listable(await bridge.snapshot())
    }
  }
  if (accounts.some(entry => entry.errorCode === CLOUD_SCOPE_REQUIRED) &&
      !accounts.some(entry => entry.listedAt !== null && entry.errorCode === null)) {
    return { kind: 'consent' }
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
