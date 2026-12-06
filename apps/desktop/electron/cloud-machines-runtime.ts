/**
 * cloud-machines-runtime.ts
 *
 * The one wiring of the Hermes Cloud machines service main.ts uses: the file layout under
 * userData, the per-account token-store keys, the provider account's local-gateway route
 * and the `hermes:cloud:machines:changed` broadcast. Kept out of main.ts (a god file); every
 * main.ts facility arrives as a dependency.
 *
 * Files (userData): `hermes-cloud-accounts.json` (non-secret account facts),
 * `hermes-cloud-accounts/<sha256(account id)[:24]>.agents.json` (each desktop account's
 * portal-confirmed bindings), `hermes-cloud-accounts/provider.agents.json` (the provider
 * account's), and the earlier single-session `hermes-cloud-agents.json`, migrated once.
 */

import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { createDesktopAccounts, type DesktopAccountsDeps } from './cloud-accounts'
import { createCloudAgentRegistry } from './cloud-agent-auth'
import { type CloudMachinesDeps, createCloudMachines } from './cloud-machines'
import type { CloudMachinesSnapshot } from './cloud-machines-types'
import { createProviderAccount, type ProviderAccountDeps } from './cloud-provider-account'
import type { NativeTokenSet } from './native-oauth'

export const CLOUD_MACHINES_CHANGED_CHANNEL = 'hermes:cloud:machines:changed'

export interface CloudMachinesRuntimeDeps {
  userDataDir: () => string
  portalBaseUrl: () => string
  normalizeUrl: (url: string) => string
  /** The native token store (URL-keyed cache) and the coordinator's fenced mutations. */
  nativeTokens: {
    load: (key: string) => NativeTokenSet | null
    store: (key: string, tokens: NativeTokenSet) => void
    clear: (key: string) => void
    keys: () => string[]
    coordinatedStore: (baseUrl: string, tokens: NativeTokenSet) => void
    coordinatedClear: (baseUrl: string) => void
  }
  postJson: DesktopAccountsDeps['postJson']
  fetchJson: DesktopAccountsDeps['fetchJson']
  openExternal: (url: string) => Promise<void>
  localGateway: ProviderAccountDeps['localGateway']
  readRegistry: CloudMachinesDeps['readRegistry']
  writeRegistry: CloudMachinesDeps['writeRegistry']
  connectionsChanged: CloudMachinesDeps['connectionsChanged']
  removeConnection: CloudMachinesDeps['removeConnection']
  /** Every live renderer's webContents. */
  windows: () => Array<{ isDestroyed: () => boolean; send: (channel: string, payload: unknown) => void }>
  log: (line: string) => void
}

// Paths resolve at call time: userData is final only once the app has started.
function jsonFileIo(file: () => string) {
  return {
    readText: () => fs.readFileSync(file(), 'utf8'),
    writeText: (text: string) => {
      fs.mkdirSync(path.dirname(file()), { recursive: true })
      fs.writeFileSync(file(), text, { mode: 0o600 })
    }
  }
}

export function createCloudMachinesRuntime(deps: CloudMachinesRuntimeDeps) {
  const accountsDir = () => path.join(deps.userDataDir(), 'hermes-cloud-accounts')
  const legacyRegistryPath = () => path.join(deps.userDataDir(), 'hermes-cloud-agents.json')
  const accountFile = (accountId: string) => `${crypto.createHash('sha256').update(accountId).digest('hex').slice(0, 24)}.agents.json`

  const agentTokens = {
    store: deps.nativeTokens.coordinatedStore,
    clear: deps.nativeTokens.coordinatedClear,
    load: deps.nativeTokens.load,
    urls: deps.nativeTokens.keys
  }

  const desktop = createDesktopAccounts({
    portalBaseUrl: deps.portalBaseUrl,
    normalizeKey: deps.normalizeUrl,
    tokens: { load: deps.nativeTokens.load, store: deps.nativeTokens.store, clear: deps.nativeTokens.clear, keys: deps.nativeTokens.keys },
    agentTokens,
    meta: jsonFileIo(() => path.join(deps.userDataDir(), 'hermes-cloud-accounts.json')),
    registryIo: accountId => jsonFileIo(() => path.join(accountsDir(), accountFile(accountId))),
    legacyRegistryIo: () => (fs.existsSync(legacyRegistryPath()) ? jsonFileIo(legacyRegistryPath) : null),
    postJson: deps.postJson,
    fetchJson: deps.fetchJson,
    openExternal: deps.openExternal,
    log: deps.log
  })

  const provider = createProviderAccount({
    localGateway: deps.localGateway,
    registry: createCloudAgentRegistry(jsonFileIo(() => path.join(accountsDir(), 'provider.agents.json')), deps.normalizeUrl),
    normalizeBaseUrl: deps.normalizeUrl,
    agentTokens,
    log: deps.log
  })

  const emit = (snapshot: CloudMachinesSnapshot) => {
    for (const contents of deps.windows()) {
      if (!contents.isDestroyed()) {
        contents.send(CLOUD_MACHINES_CHANGED_CHANNEL, snapshot)
      }
    }
  }

  const machines = createCloudMachines({
    desktop,
    provider,
    portalBaseUrl: deps.portalBaseUrl,
    normalizeUrl: deps.normalizeUrl,
    readRegistry: deps.readRegistry,
    writeRegistry: deps.writeRegistry,
    connectionsChanged: deps.connectionsChanged,
    removeConnection: deps.removeConnection,
    emit,
    randomUUID: () => crypto.randomUUID(),
    log: deps.log
  })

  return { desktop, provider, machines }
}
