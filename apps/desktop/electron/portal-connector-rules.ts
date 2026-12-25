import type { IpcMain } from 'electron'

import { type JsonCacheValue, readStatusCode } from './api-transport'
import type { PortalConnectorRulesBridge, PortalRulesSaved } from './portal-connector-rules-types'
import { createPersonRequest, type PortalPersonDeps, type PortalRulesWrite } from './portal-person-request'

const POLICY = '/api/v1/connectors/policy'

function invalid(): never {
  throw new Error('Invalid connector rules for Nous Portal.')
}

const record = (value: JsonCacheValue) => (value instanceof Object && !Array.isArray(value) ? value : invalid())

const text = (value: JsonCacheValue): string => (value === String(value) && value.length > 0 ? value : invalid())

const texts = (value: JsonCacheValue): string[] => (Array.isArray(value) ? value.map(text) : invalid())

/** The write that leaves one more app on, and every other app as the person's own rules have it. */
function appOn(body: ReturnType<typeof record>, connector: string) {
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

export function createPortalConnectorRules(deps: PortalPersonDeps): PortalConnectorRulesBridge {
  const send = createPersonRequest(deps)

  async function ask(options: Parameters<typeof send>[1]) {
    const sent = await send(POLICY, options)

    return sent ? record(sent.answer) : invalid()
  }

  async function save(run: () => Promise<ReturnType<typeof record>>): Promise<PortalRulesSaved> {
    try {
      return { kind: 'saved', revision: text((await run()).revision) }
    } catch (error) {
      if (readStatusCode(error) === 409) {
        return { kind: 'conflict' }
      }

      // The transport's own error can quote the answer, so it goes no further.
      throw new Error('Nous Portal did not save the connector rules.')
    }
  }

  const put = (rules: Omit<PortalRulesWrite, 'scope'>) => ask({ body: { ...rules, scope: 'member' }, method: 'PUT' })

  return {
    saveTools: ({ connector, disabledTools, expectedRevision }) =>
      // No app list: the Portal keeps the one it has.
      save(async () =>
        put({ expectedRevision: text(expectedRevision), tools: { [text(connector)]: texts(disabledTools) } })
      ),
    turnAppOn: connector =>
      save(async () => {
        const { layers } = await ask({ method: 'GET' })
        const own = Array.isArray(layers) ? layers.map(record).find(({ kind }) => kind === 'member') : undefined

        return own
          ? put({ ...appOn(record(own.body), text(connector)), expectedRevision: text(own.revision) })
          : invalid()
      })
  }
}

export function registerPortalConnectorRulesIpc(ipcMain: Pick<IpcMain, 'handle'>, rules: PortalConnectorRulesBridge) {
  ipcMain.handle('hermes:portal-connector-rules:save-tools', (_event, change) => rules.saveTools(change))
  ipcMain.handle('hermes:portal-connector-rules:turn-app-on', (_event, connector) => rules.turnAppOn(connector))
}
