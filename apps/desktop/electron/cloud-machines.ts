/**
 * cloud-machines.ts
 *
 * The main-process authority for Hermes Cloud machines (CloudMachinesBridge in
 * cloud-machines-types.ts). It joins the two account kinds — the `provider` account (this
 * install's Nous login, through the local gateway) and any number of `desktop` accounts
 * (cloud-accounts.ts) — behind one surface:
 *
 *   - listings and snapshots, with `missing` for saved machines a successful listing no
 *     longer names (a failed listing keeps the last good one and changes nothing);
 *   - the auto-sync of connectable machines into the saved-connections registry
 *     (cloud-machines-sync.ts), run at boot, after an account add or a create, on refresh and
 *     on window focus (at most once per FOCUS_SYNC_INTERVAL_MS);
 *   - token routing for the native token coordinator: a cloud URL is served by ONE account
 *     (its row's `cloudAccountId`, else the account whose listing binds it), and that
 *     account mints only from its OWN bindings — a binding never mints for another account;
 *   - the machine verbs (eligibility / create / get / start) on the right account;
 *   - the sleep-aware roster hint: a sleeping or not-running machine is never enumerated.
 */

import type { DesktopAccounts } from './cloud-accounts'
import type { CloudAgentAuth, CloudAgentRegistry } from './cloud-agent-auth'
import { cloudLoginRequiredError } from './cloud-auth-errors'
import {
  type CloudMachineApi,
  type CloudMachineRow,
  createMachineWithRetries,
  trimEligibility,
  trimMachineRow
} from './cloud-machine-api'
import {
  type CloudSyncChange,
  detachAccountConnections,
  missingMachineConnections,
  reconcileCloudMachines
} from './cloud-machines-sync'
import type {
  CloudAccount,
  CloudAccountSnapshot,
  CloudCreateMachineInput,
  CloudMachine,
  CloudMachineEligibility,
  CloudMachinesSnapshot
} from './cloud-machines-types'
import type { ProviderAccount } from './cloud-provider-account'
import type { ConnectionRegistry, RegistryConnection } from './connection-registry'
import { NativeAuthChangedError } from './native-access-token'
import type { NativeTokenSet } from './native-oauth'
import { shellMessages } from './shell-wording'

export const FOCUS_SYNC_INTERVAL_MS = 5 * 60_000

export interface CloudMachinesDeps {
  desktop: DesktopAccounts
  provider: ProviderAccount
  portalBaseUrl: () => string
  normalizeUrl: (url: string) => string
  readRegistry: () => ConnectionRegistry
  writeRegistry: (registry: ConnectionRegistry) => void
  /** One registry change, for Saved connections and the roster. */
  connectionsChanged: (change: CloudSyncChange) => void
  /** Tear an auto-saved row down exactly like a user removal. */
  removeConnection: (connectionId: string) => Promise<void>
  emit: (snapshot: CloudMachinesSnapshot) => void
  randomUUID: () => string
  sleep?: (ms: number) => Promise<void>
  nowMs?: () => number
  log?: (line: string) => void
}

/** One account as the service drives it, whatever its kind. */
interface AccountHandle {
  id: string
  describe: () => CloudAccount | null
  /** null = the account is gone (the provider login signed out). */
  list: () => Promise<CloudMachineRow[] | null>
  auth: CloudAgentAuth
  registry: CloudAgentRegistry
  api: CloudMachineApi
  mint: (agentId: string) => Promise<NativeTokenSet>
  live: () => boolean
}

interface ListingState {
  state: CloudAccountSnapshot['state']
  error: null | string
  failure: unknown
  listedAt: null | number
  machines: CloudMachineRow[]
}

const errorText = (error: unknown) => (error instanceof Error ? error.message : String(error))

export function createCloudMachines(deps: CloudMachinesDeps) {
  const nowMs = deps.nowMs ?? (() => Date.now())
  const log = deps.log ?? (() => undefined)
  const listings = new Map<string, ListingState>()
  const flights = new Map<string, Promise<void>>()
  let lastFocusSyncAt = Number.NEGATIVE_INFINITY

  const keyOf = (url: unknown): null | string => {
    try {
      return url ? deps.normalizeUrl(String(url)) : null
    } catch {
      return null
    }
  }

  function desktopHandles(): AccountHandle[] {
    return deps.desktop.list().map(account => ({
      id: account.id,
      describe: account.describe,
      list: async () => (await account.list()).machines,
      auth: account.auth,
      registry: account.registry,
      api: account.api,
      mint: agentId => account.session.exchangeForAgent(agentId),
      live: () => account.session.hasLivePortalSession()
    }))
  }

  function providerHandle(): AccountHandle | null {
    const account = deps.provider.describe()

    return account
      ? {
          id: account.id,
          describe: deps.provider.describe,
          list: async () => (await deps.provider.list())?.machines ?? null,
          auth: deps.provider.auth,
          registry: deps.provider.registry,
          api: deps.provider.api,
          mint: deps.provider.exchange,
          live: deps.provider.canMint
        }
      : null
  }

  function handles(): AccountHandle[] {
    const provider = providerHandle()

    return provider ? [...desktopHandles(), provider] : desktopHandles()
  }

  function handleFor(accountId: string): AccountHandle {
    const handle = handles().find(h => h.id === accountId)

    if (!handle) {
      throw cloudLoginRequiredError(shellMessages.cloudNotSignedIn())
    }

    return handle
  }

  function connectionFor(accountId: string, machine: CloudMachineRow, registry: ConnectionRegistry) {
    const url = keyOf(machine.dashboardUrl)

    return (
      registry.connections.find(c => c.cloudAccountId === accountId && c.cloudMachineId === machine.id) ??
      (url ? registry.connections.find(c => c.kind === 'cloud' && keyOf(c.url) === url) : undefined) ??
      null
    )
  }

  function toMachine(accountId: string, row: CloudMachineRow, registry = deps.readRegistry()): CloudMachine {
    return { ...row, accountId, connectionId: connectionFor(accountId, row, registry)?.id ?? null, missing: false }
  }

  function missingMachine(accountId: string, connection: RegistryConnection): CloudMachine {
    return {
      id: connection.cloudMachineId!,
      name: connection.name || connection.label,
      status: 'UNKNOWN',
      dashboardUrl: connection.url ?? null,
      dashboardGatewayState: 'unknown',
      accountId,
      isSleeping: null,
      health: 'UNKNOWN',
      connectionId: connection.id,
      missing: true
    }
  }

  function accountSnapshot(account: CloudAccount, registry: ConnectionRegistry): CloudAccountSnapshot {
    const listing = listings.get(account.id)

    if (!listing) {
      return { account, machines: [], state: 'idle', error: null, listedAt: null }
    }

    const machines = listing.machines.map(row => toMachine(account.id, row, registry))

    if (listing.listedAt !== null) {
      const listed = listing.machines.map(row => row.id)

      for (const connection of missingMachineConnections(registry, account.id, listed)) {
        machines.push(missingMachine(account.id, connection))
      }
    }

    return { account, machines, state: listing.state, error: listing.error, listedAt: listing.listedAt }
  }

  function snapshot(): CloudMachinesSnapshot {
    const registry = deps.readRegistry()

    const accounts = handles()
      .map(h => h.describe())
      .filter((account): account is CloudAccount => account !== null)
      // The install's own login first, as the Machines page lists it.
      .sort((a, b) => Number(b.source === 'provider') - Number(a.source === 'provider'))

    return { portalBaseUrl: deps.portalBaseUrl(), accounts: accounts.map(a => accountSnapshot(a, registry)) }
  }

  const emit = () => deps.emit(snapshot())

  function syncRegistry(accountId: string, teamName: string, machines: CloudMachineRow[]): void {
    const { registry, changes } = reconcileCloudMachines(
      deps.readRegistry(),
      { accountId, teamName, machines },
      deps.normalizeUrl
    )

    if (changes.length) {
      deps.writeRegistry(registry)
      changes.forEach(deps.connectionsChanged)
    }
  }

  async function listOnce(handle: AccountHandle): Promise<void> {
    const previous = listings.get(handle.id)

    listings.set(handle.id, {
      ...(previous ?? { error: null, failure: null, listedAt: null, machines: [] }),
      state: 'loading'
    })

    try {
      const ticket = handle.auth.beginDiscovery()
      const machines = await handle.list()

      if (machines === null) {
        listings.delete(handle.id)

        return
      }

      handle.auth.reconcileDiscovered(machines, ticket)
      listings.set(handle.id, { state: 'ready', error: null, failure: null, listedAt: nowMs(), machines })
      syncRegistry(handle.id, handle.describe()?.org.name ?? '', machines)
    } catch (error) {
      log(`[cloud] listing machines failed: ${errorText(error)}`)
      listings.set(handle.id, {
        ...(previous ?? { listedAt: null, machines: [] }),
        state: 'error',
        error: errorText(error),
        failure: error
      })
    }
  }

  function listAccount(handle: AccountHandle): Promise<void> {
    const running = flights.get(handle.id)

    if (running) {
      return running
    }

    const flight = listOnce(handle).finally(() => {
      flights.delete(handle.id)
      emit()
    })

    flights.set(handle.id, flight)

    return flight
  }

  /** The provider account appears only once its login answers, so it is always probed. */
  async function probeProvider(): Promise<void> {
    const known = providerHandle()

    if (known) {
      return listAccount(known)
    }

    const listing = await deps.provider.list().catch(error => {
      log(`[cloud] the Nous login could not list machines: ${errorText(error)}`)

      return null
    })
    const handle = providerHandle()

    if (!listing || !handle) {
      return
    }

    handle.auth.reconcileDiscovered(listing.machines)
    listings.set(handle.id, {
      state: 'ready',
      error: null,
      failure: null,
      listedAt: nowMs(),
      machines: listing.machines
    })
    syncRegistry(handle.id, listing.org?.name ?? '', listing.machines)
    emit()
  }

  async function refresh(accountId?: string): Promise<CloudMachinesSnapshot> {
    const provider = providerHandle()
    const work: Promise<void>[] = []

    if (!accountId || accountId === provider?.id) {
      work.push(probeProvider())
    }

    for (const handle of desktopHandles()) {
      if (!accountId || accountId === handle.id) {
        work.push(listAccount(handle))
      }
    }

    await Promise.all(work)

    return snapshot()
  }

  function onFocus(): void {
    if (nowMs() - lastFocusSyncAt < FOCUS_SYNC_INTERVAL_MS) {
      return
    }

    lastFocusSyncAt = nowMs()
    void refresh()
  }

  async function addAccount(): Promise<{ account: CloudAccount | null; cancelled: boolean }> {
    const { account, cancelled } = await deps.desktop.addAccount()

    if (!account) {
      return { account: null, cancelled }
    }

    void refresh(account.id)

    return { account: account.describe(), cancelled: false }
  }

  async function removeAccount(accountId: string): Promise<CloudMachinesSnapshot> {
    if (providerHandle()?.id === accountId) {
      throw new Error('This is the Nous login of this device; sign it out with `hermes auth logout nous`.')
    }

    await deps.desktop.removeAccount(accountId)
    listings.delete(accountId)
    const { registry, removeIds, changes } = detachAccountConnections(deps.readRegistry(), accountId)

    if (changes.length) {
      deps.writeRegistry(registry)
      changes.forEach(deps.connectionsChanged)
    }

    for (const id of removeIds) {
      await deps.removeConnection(id)
    }

    emit()

    return snapshot()
  }

  async function eligibility(accountId: string): Promise<CloudMachineEligibility> {
    return trimEligibility(await handleFor(accountId).api.eligibility())
  }

  /** Fold a fresh machine row into its account's listing (status, sleep) without a re-list. */
  function remember(accountId: string, row: CloudMachineRow): CloudMachine {
    const listing = listings.get(accountId)

    if (listing) {
      const others = listing.machines.filter(m => m.id !== row.id)
      listings.set(accountId, { ...listing, machines: [...others, row] })
      emit()
    }

    return toMachine(accountId, row)
  }

  async function createMachine(input: CloudCreateMachineInput): Promise<CloudMachine> {
    const handle = handleFor(input.accountId)

    const body = {
      name: String(input.name || '').trim(),
      ...(input.size ? { size: input.size } : {}),
      ...(input.model ? { model: input.model } : {})
    }

    const row = await createMachineWithRetries(handle.api, body, { randomUUID: deps.randomUUID, sleep: deps.sleep })
    const machine = remember(handle.id, row)
    void listAccount(handle)

    return machine
  }

  async function machineVerb(accountId: string, machineId: string, verb: 'get' | 'start'): Promise<CloudMachine> {
    const row = trimMachineRow(await handleFor(accountId).api[verb](machineId))

    if (!row) {
      throw new Error('Hermes Cloud did not return the machine.')
    }

    return remember(accountId, row)
  }

  // ── Token routing (native-token-coordinator-deps) ────────────────────────────

  function ownerFor(url: string): AccountHandle | null {
    const key = keyOf(url)
    const all = handles()

    if (!key) {
      return null
    }

    const row = deps.readRegistry().connections.find(c => c.cloudAccountId && keyOf(c.url) === key)
    const byRow = row ? all.find(h => h.id === row.cloudAccountId) : undefined

    return byRow ?? all.find(h => h.registry.agentIdFor(key) !== null) ?? all[0] ?? null
  }

  async function mintFor(url: string, agentId: string): Promise<NativeTokenSet> {
    const owner = ownerFor(url)

    // The audience must be the one THIS account's listing bound to this URL.
    if (!owner || owner.registry.bindingFor(url)?.agentId !== agentId) {
      throw new NativeAuthChangedError()
    }

    return owner.mint(agentId)
  }

  const router = {
    isCloudAgentUrl: (url: string) => handles().some(h => h.registry.agentIdFor(url) !== null),
    confirmedAgentIdFor: async (url: string) => (await ownerFor(url)?.auth.confirmedAgentIdFor(url)) ?? null,
    isBindingCurrent: (url: string, agentId: string) => Boolean(ownerFor(url)?.auth.isBindingCurrent(url, agentId)),
    mintFor,
    hasLiveSession: (url?: string) => Boolean(url ? ownerFor(url)?.live() : handles().some(h => h.live())),
    signIn: (url: string, agentIdHint?: null | string) => {
      const owner = ownerFor(url)

      if (!owner) {
        throw cloudLoginRequiredError(shellMessages.cloudNotSignedIn())
      }

      return owner.auth.signIn(url, agentIdHint)
    }
  }

  /**
   * Whether the roster must NOT enumerate this cloud row now (listing it would wake a
   * scale-to-zero machine): its machine sleeps or is not running, its account has not
   * listed yet, or the latest listing no longer names it. Unknown sleep on RUNNING enumerates.
   */
  function shouldDeferRoster(connection: Pick<RegistryConnection, 'cloudAccountId' | 'cloudMachineId'>): boolean {
    if (!connection.cloudAccountId || !connection.cloudMachineId) {
      return false
    }

    const listing = listings.get(connection.cloudAccountId)

    if (!listing || listing.listedAt === null) {
      return true
    }

    const machine = listing.machines.find(m => m.id === connection.cloudMachineId)

    return !machine || machine.isSleeping === true || machine.status !== 'RUNNING'
  }

  // The account the single-session channels (Settings ▸ Backup & Transfer, the boot overlay)
  // speak for: the one their last sign-in returned ("Change org" lands there), else the first.
  let legacyAccountId: null | string = null

  function primaryDesktopAccount() {
    const accounts = deps.desktop.list()

    return accounts.find(account => account.id === legacyAccountId) ?? accounts[0] ?? null
  }

  /** The legacy `cloud.discover` (Settings, boot overlay): the account it speaks for. */
  async function discoverPrimary() {
    const primaryId = primaryDesktopAccount()?.id
    const primary = desktopHandles().find(handle => handle.id === primaryId)

    if (!primary) {
      throw cloudLoginRequiredError(shellMessages.cloudNotSignedIn())
    }

    await listAccount(primary)
    const listing = listings.get(primary.id)

    if (listing?.state === 'error') {
      throw listing.failure
    }

    return { agents: listing?.machines ?? [], org: primary.describe()?.org ?? null }
  }

  return {
    snapshot,
    refresh,
    onFocus,
    addAccount,
    removeAccount,
    eligibility,
    createMachine,
    getMachine: (accountId: string, machineId: string) => machineVerb(accountId, machineId, 'get'),
    startMachine: (accountId: string, machineId: string) => machineVerb(accountId, machineId, 'start'),
    shouldDeferRoster,
    discoverPrimary,
    primaryDesktopAccount,
    selectLegacyAccount: (accountId: string) => void (legacyAccountId = accountId),
    router
  }
}

export type CloudMachines = ReturnType<typeof createCloudMachines>
