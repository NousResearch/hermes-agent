import type { IpcMain } from 'electron'

import { PROFILE_ID_ARG_RE } from '../../shared/src/profile-id'

import { type JsonCacheValue, readStatusCode } from './api-transport'
import type {
  PortalAccessAccount,
  PortalAccessAgent,
  PortalAccessApplied,
  PortalAccessProfile,
  PortalAgentAccessBridge
} from './portal-agent-access-types'
import type { PortalGrantsDeps } from './portal-grants'
import type { PortalGrantPermissions } from './portal-grants-types'

export interface PortalAgentAccessDeps extends Pick<PortalGrantsDeps, 'accessToken' | 'portalBaseUrl'> {
  /** The Cloud agent this app's own Portal login found at a gateway address, or null. */
  agentIdFor: (url: string) => null | string
  request: (
    url: string,
    options: {
      bearer: string
      body?: { permissions: PortalGrantPermissions }
      method: 'DELETE' | 'GET' | 'PUT'
    }
  ) => Promise<JsonCacheValue>
}

function invalid(): never {
  throw new Error('Invalid agent access data for Nous Portal.')
}

type Write = { body: { permissions: PortalGrantPermissions }; method: 'PUT' } | { method: 'DELETE' }

/** The transport's own error can quote the answer, which names accounts, so it goes no further. */
function unreadable(): never {
  throw new Error('Nous Portal could not be reached for agent access.')
}

function record(value: JsonCacheValue) {
  return value instanceof Object && !Array.isArray(value) ? value : invalid()
}

function text(value: JsonCacheValue): string {
  return value === String(value) && value.length > 0 ? value : invalid()
}

function flag(value: JsonCacheValue): boolean {
  return value === true || value === false ? value : invalid()
}

function id(value: JsonCacheValue): string {
  const key = text(value)

  return /^[\w-]{1,128}$/.test(key) ? key : invalid()
}

function profileName(value: JsonCacheValue): string {
  const name = text(value)

  return PROFILE_ID_ARG_RE.test(name) ? name : invalid()
}

function permissionsOf(value: JsonCacheValue): PortalGrantPermissions {
  const raw = record(value)
  const read = flag(raw.read)
  const watch = flag(raw.watch)

  if (watch && !read) {
    invalid()
  }

  return { delete: flag(raw.delete), read, watch, write: flag(raw.write) }
}

function profileOf(value: JsonCacheValue): PortalAccessProfile {
  const raw = record(value)
  const accounts = Object.entries(record(raw.accounts)).map(
    ([key, permissions]) => [id(key), permissionsOf(permissions)] as const
  )

  return { accounts: Object.fromEntries(accounts), customized: flag(raw.customized), profile: profileName(raw.profile) }
}

function agentOf(value: JsonCacheValue): PortalAccessAgent {
  const raw = record(value)
  const { kind, profiles } = raw

  if ((kind !== 'install' && kind !== 'hosted') || !Array.isArray(profiles)) {
    invalid()
  }

  return {
    createdAt: text(raw.createdAt),
    id: id(raw.id),
    kind,
    name: text(raw.name),
    // A profile this app could not name in a request is left out; the rest of the agent stays usable.
    profiles: profiles.filter(entry => PROFILE_ID_ARG_RE.test(String(record(entry).profile))).map(profileOf),
    revoked: flag(raw.revoked)
  }
}

function accountOf(value: JsonCacheValue): PortalAccessAccount {
  const raw = record(value)

  return {
    connector: text(raw.connector),
    id: id(raw.id),
    label: text(raw.label),
    mailbox: raw.mailbox === null ? null : text(raw.mailbox),
    named: flag(raw.named),
    usable: flag(raw.usable)
  }
}

export function createPortalAgentAccess(deps: PortalAgentAccessDeps): PortalAgentAccessBridge {
  const base = () => `${deps.portalBaseUrl()}/api/v1/grants`
  const profilePath = (agentId: string, profile: string) => `/agents/${id(agentId)}/profiles/${profileName(profile)}`

  /** One request on the person's login, renewed once if the Portal refuses it. Null: no login is left. */
  async function send(path: string, options: { method: 'GET' } | Write) {
    const bearer = await deps.accessToken()

    if (!bearer) {
      return null
    }

    const attempt = (token: string) => deps.request(base() + path, { ...options, bearer: token })

    try {
      return { answer: await attempt(bearer) }
    } catch (error) {
      if (readStatusCode(error) !== 401) {
        throw error
      }
    }

    const renewed = await deps.accessToken({ forceRefresh: true, rejectedAccessToken: bearer })

    return renewed && renewed !== bearer ? { answer: await attempt(renewed) } : null
  }

  async function write(path: string, options: Write): Promise<PortalAccessApplied> {
    const sent = await send(path, options).catch(unreadable)

    if (!sent) {
      throw new Error('Sign in to Nous Portal to change agent access.')
    }

    const { applied } = record(sent.answer)

    return applied === 'now' || applied === 'applying' ? applied : invalid()
  }

  return {
    async read() {
      try {
        const sent = await send('', { method: 'GET' })

        if (!sent) {
          return { kind: 'signed-out' }
        }

        const { accounts, agents } = record(sent.answer)

        if (!Array.isArray(accounts) || !Array.isArray(agents)) {
          invalid()
        }

        return { accounts: accounts.map(accountOf), agents: agents.map(agentOf), kind: 'access' }
      } catch (error) {
        switch (readStatusCode(error)) {
          case 401:

          // A login from before `grants:approve`.
          case 403:
            return { kind: 'signed-out' }
          case 404:
            return { kind: 'off' }
          default:
            return unreadable()
        }
      }
    },
    async set({ accountId, agentId, permissions, profile }) {
      return write(`${profilePath(agentId, profile)}/accounts/${id(accountId)}`, {
        body: { permissions: permissionsOf(permissions) },
        method: 'PUT'
      })
    },
    async followDefault(agentId, profile) {
      if (profile === 'default') {
        invalid()
      }

      return write(profilePath(agentId, profile), { method: 'DELETE' })
    },
    async agentsAt(urls) {
      return urls.map(url => deps.agentIdFor(String(url)))
    }
  }
}

export function registerPortalAgentAccessIpc(ipcMain: Pick<IpcMain, 'handle'>, access: PortalAgentAccessBridge) {
  ipcMain.handle('hermes:portal-agent-access:read', () => access.read())
  ipcMain.handle('hermes:portal-agent-access:set', (_event, change) => access.set(change))
  ipcMain.handle('hermes:portal-agent-access:follow-default', (_event, agentId, profile) =>
    access.followDefault(agentId, profile)
  )
  ipcMain.handle('hermes:portal-agent-access:agents-at', (_event, urls) => access.agentsAt(urls))
}
