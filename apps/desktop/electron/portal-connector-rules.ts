import type { IpcMain } from 'electron'

import { type JsonCacheValue, readJsonErrorBody, readStatusCode } from './api-transport'
import type { PortalConnectorRulesBridge, PortalRulesSaved } from './portal-connector-rules-types'
import {
  createPersonRequest,
  type PortalPersonDeps,
  type PortalRequestOptions,
  type PortalRulesWrite
} from './portal-person-request'

const POLICY = '/api/v1/connectors/policy'

function invalid(): never {
  throw new Error('Invalid connector rules for Nous Portal.')
}

const record = (value: JsonCacheValue) => (value instanceof Object && !Array.isArray(value) ? value : invalid())

type Answer = ReturnType<typeof record>

const text = (value: JsonCacheValue): string => (value === String(value) && value.length > 0 ? value : invalid())

const texts = (value: JsonCacheValue): string[] => (Array.isArray(value) ? value.map(text) : invalid())

/** The write that leaves one more app on, and every other app as the person's own rules have it. */
function appOn(body: Answer, connector: string) {
  switch (body.mode) {
    case 'allow':
      return { connectors: [...new Set([...texts(body.connectors), connector])] }
    case 'deny':
      return { disabledConnectors: texts(body.disabledConnectors).filter(slug => slug !== connector) }
    case 'deny-all':
      return { connectors: [connector] }
    case 'unrestricted':
      return { disabledConnectors: [] }
    default:
      return invalid()
  }
}

/** The one refusal that means the rules changed. The Portal also answers 409 when no organization is chosen. */
const rulesChanged = (error: Error) =>
  readStatusCode(error) === 409 && readJsonErrorBody(error)?.error === 'policy_changed'

export function createPortalConnectorRules(deps: PortalPersonDeps): PortalConnectorRulesBridge {
  /** Checks the agent and writes on one login, so signing in as someone else meanwhile changes nobody's rules. */
  async function asOwner(
    agentId: string,
    write: (ask: (path: string, options: PortalRequestOptions) => Promise<Answer>) => Promise<Answer>
  ): Promise<PortalRulesSaved> {
    let login: null | string | undefined

    const send = createPersonRequest({
      ...deps,
      accessToken: async options => (login = login && !options?.forceRefresh ? login : await deps.accessToken(options))
    })

    const ask = async (path: string, options: PortalRequestOptions) => {
      const sent = await send(path, options)

      return sent ? record(sent.answer) : invalid()
    }

    try {
      const { agents } = await ask('/api/v1/grants', { method: 'GET' })

      if (!Array.isArray(agents) || !agents.some(agent => record(agent).id === agentId)) {
        return { kind: 'not-yours' }
      }

      return { kind: 'saved', revision: text((await write(ask)).revision) }
    } catch (error) {
      if (error instanceof Error && rulesChanged(error)) {
        return { kind: 'conflict' }
      }

      // The transport's own error can quote the answer, so it goes no further.
      throw new Error('Nous Portal did not save the connector rules.')
    }
  }

  const put = (rules: Omit<PortalRulesWrite, 'scope'>): PortalRequestOptions => ({
    body: { ...rules, scope: 'member' },
    method: 'PUT'
  })

  return {
    saveTools: ({ agentId, connector, disabledTools, expectedRevision }) =>
      // No app list: the Portal keeps the one it has.
      asOwner(agentId, async ask =>
        ask(
          POLICY,
          put({ expectedRevision: text(expectedRevision), tools: { [text(connector)]: texts(disabledTools) } })
        )
      ),
    turnAppOn: ({ agentId, connector }) =>
      asOwner(agentId, async ask => {
        const { layers } = await ask(POLICY, { method: 'GET' })
        const own = Array.isArray(layers) ? layers.map(record).find(({ kind }) => kind === 'member') : undefined

        return own
          ? ask(POLICY, put({ ...appOn(record(own.body), text(connector)), expectedRevision: text(own.revision) }))
          : invalid()
      })
  }
}

export function registerPortalConnectorRulesIpc(ipcMain: Pick<IpcMain, 'handle'>, rules: PortalConnectorRulesBridge) {
  ipcMain.handle('hermes:portal-connector-rules:save-tools', (_event, change) => rules.saveTools(change))
  ipcMain.handle('hermes:portal-connector-rules:turn-app-on', (_event, change) => rules.turnAppOn(change))
}
