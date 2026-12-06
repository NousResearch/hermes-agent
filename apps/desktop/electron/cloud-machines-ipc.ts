/**
 * cloud-machines-ipc.ts
 *
 * The `hermes:cloud:machines:*` channels behind `window.hermesDesktop.cloud.machines`.
 * Electron's invoke rejection keeps only an error's message, so every handler answers
 * `{ok: true, value}` or `{ok: false, error: CloudMachineActionError}` and the preload turns
 * the latter back into a rejection carrying `code` (and `minBalanceUsd`).
 *
 * Account and machine ids are handles here, never authority: each verb resolves the account
 * in main, and a machine token's audience still comes only from that account's listing.
 */

import type { DesktopAccounts } from './cloud-accounts'
import { machineActionError } from './cloud-machine-api'
import type { CloudMachines } from './cloud-machines'
import type { CloudCreateMachineInput } from './cloud-machines-types'

export type CloudMachinesIpcResult<T> =
  | { ok: true; value: T }
  | { ok: false; error: ReturnType<typeof machineActionError> }

interface IpcMainLike {
  handle: (channel: string, listener: (event: unknown, ...args: any[]) => unknown) => void
}

const id = (value: unknown) => (typeof value === 'string' ? value : '')

async function settle<T>(work: () => Promise<T>): Promise<CloudMachinesIpcResult<T>> {
  try {
    return { ok: true, value: await work() }
  } catch (error) {
    return { ok: false, error: machineActionError(error) }
  }
}

export interface LegacyCloudIpcDeps {
  accounts: DesktopAccounts
  portalBaseUrl: () => string
  clearLegacyPortalCookies: () => Promise<unknown>
}

/**
 * The single-session `hermes:cloud:*` channels (Settings ▸ Backup & Transfer, the boot
 * overlay), mapped onto ONE desktop account: login adds (or refreshes) an account and makes
 * it the one these channels speak for, logout removes it, discover lists it, agent-sign-in
 * routes by URL.
 */
function registerLegacyCloudIpc(ipc: IpcMainLike, machines: CloudMachines, deps: LegacyCloudIpcDeps): void {
  const signedIn = () => machines.primaryDesktopAccount() !== null

  ipc.handle('hermes:cloud:status', async () => ({ portalBaseUrl: deps.portalBaseUrl(), signedIn: signedIn() }))
  ipc.handle('hermes:cloud:login', async () => {
    // A Deny (or login-cancel) is a clean `{ok: false, cancelled}`; every account stays.
    const result = await machines.addAccount()

    if (result.account) {
      machines.selectLegacyAccount(result.account.id)
    }

    return { ok: Boolean(result.account), signedIn: signedIn(), ...(result.cancelled ? { cancelled: true } : {}) }
  })
  ipc.handle('hermes:cloud:login-cancel', async () => ({ cancelled: deps.accounts.cancelLogin() }))
  // The pending sign-in's authorize URL, for "browser didn't open? copy link".
  ipc.handle('hermes:cloud:login-url', async () => ({ url: deps.accounts.pendingAuthorizeUrl() }))
  ipc.handle('hermes:cloud:logout', async () => {
    const primary = machines.primaryDesktopAccount()

    if (primary) {
      await machines.removeAccount(primary.id)
    }

    await deps.clearLegacyPortalCookies()

    return { ok: true, signedIn: signedIn() }
  })
  ipc.handle('hermes:cloud:discover', async () => machines.discoverPrimary())
  // The agent id hint is honoured only when it matches the serving account's listing.
  ipc.handle('hermes:cloud:agent-sign-in', async (_event, dashboardUrl, agentId) =>
    machines.router.signIn(String(dashboardUrl || ''), typeof agentId === 'string' && agentId ? agentId : null)
  )
}

export function registerCloudMachinesIpc(ipc: IpcMainLike, machines: CloudMachines, legacy: LegacyCloudIpcDeps): void {
  registerLegacyCloudIpc(ipc, machines, legacy)

  const verbs: Record<string, (...args: unknown[]) => Promise<unknown>> = {
    snapshot: async () => machines.snapshot(),
    refresh: async accountId => machines.refresh(id(accountId) || undefined),
    'add-account': async () => machines.addAccount(),
    'remove-account': async accountId => machines.removeAccount(id(accountId)),
    eligibility: async accountId => machines.eligibility(id(accountId)),
    create: async input => {
      const raw = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>

      const clean: CloudCreateMachineInput = {
        accountId: id(raw.accountId),
        name: id(raw.name),
        ...(id(raw.size) ? { size: id(raw.size) } : {}),
        ...(id(raw.model) ? { model: id(raw.model) } : {})
      }

      return machines.createMachine(clean)
    },
    get: async (accountId, machineId) => machines.getMachine(id(accountId), id(machineId)),
    start: async (accountId, machineId) => machines.startMachine(id(accountId), id(machineId))
  }

  for (const [verb, run] of Object.entries(verbs)) {
    ipc.handle(`hermes:cloud:machines:${verb}`, (_event, ...args) => settle(() => run(...args)))
  }
}
