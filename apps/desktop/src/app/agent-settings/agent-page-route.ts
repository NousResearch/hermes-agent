import { SETTINGS_ROUTE } from '../routes'

import type { AgentRouteOwner } from './data'
import {
  agentSettingsSearch,
  type AgentSettingsSection,
  resolveAgentSettingsSection
} from './settings-routes'

/** The five choices that open the 640px sheet over the Overview (HADESK-380). */
export type AgentChoiceSheet = 'name' | 'style' | 'voice' | 'model' | 'approvals'

/** A collection is its own full page: names and switches, never the old settings list. */
export type AgentCollection = 'skills' | 'actions' | 'addons' | 'memory' | 'browser' | 'apps'

export type AgentPageRoute =
  | { kind: 'overview'; choice: null | AgentChoiceSheet; routineSheet: boolean }
  | { kind: 'chats' }
  | { kind: 'instructions' }
  | { kind: 'collection'; collection: AgentCollection }
  | { kind: 'legacy'; section: AgentSettingsSection }

const CHOICE_SECTIONS: Partial<Record<AgentSettingsSection, AgentChoiceSheet>> = {
  model: 'model',
  chat: 'style',
  voice: 'voice',
  safety: 'approvals'
}

const COLLECTION_SECTIONS: Partial<Record<AgentSettingsSection, AgentCollection>> = {
  memory: 'memory',
  tools: 'actions',
  skills: 'skills',
  plugins: 'addons',
  browser: 'browser'
}

/** The one route table: every URL the agent page accepts, old or new, resolves here. The Overview is
 *  the page; the old `?panel=settings&tab=…` links either open its matching choice sheet, a
 *  collection page, or the same editor page they named before. */
export function agentSettingsPage(params: URLSearchParams): AgentPageRoute {
  const panel = params.get('panel')
  const tab = params.get('tab') ?? ''

  if (panel === 'history') {
    return { kind: 'chats' }
  }

  if (tab === 'agent:apps') {
    return { kind: 'collection', collection: 'apps' }
  }

  // A plugin entry's own settings page, reached from the Plugins page or a catalog card: it names
  // the plugin in `agent`/`plugin`, so it keeps the editor page rather than the Add-ons list.
  if (tab === 'plugins' && (params.get('agent') || params.get('plugin') || params.get('ppage'))) {
    return { kind: 'legacy', section: 'plugins' }
  }

  if (tab === 'agent:name') {
    return { kind: 'overview', choice: 'name', routineSheet: false }
  }

  if (!panel && !tab) {
    return { kind: 'overview', choice: null, routineSheet: false }
  }

  const section = resolveAgentSettingsSection(params)

  if (!section) {
    return { kind: 'overview', choice: null, routineSheet: false }
  }

  if (section === 'instructions') {
    return { kind: 'instructions' }
  }

  if (section === 'schedules') {
    return { kind: 'overview', choice: null, routineSheet: true }
  }

  return sectionRoute(params, section)
}

/** What a resolved section opens: the full editor, its one-row sheet, or its collection page. */
function sectionRoute(params: URLSearchParams, section: AgentSettingsSection): AgentPageRoute {
  const tab = params.get('tab') ?? ''
  const deepLink = ['page', 'field', 'aux'].some(key => params.get(key))
  const legacyAgentTab = tab.startsWith('agent:')
  const choice = CHOICE_SECTIONS[section]

  // The sheets' "More settings" escape hatch: the same section link with `full=1` (or `view=full`)
  // opens the full editor page, breadcrumb and all, instead of intercepting back into the sheet.
  if (params.get('full') === '1' || params.get('view') === 'full') {
    return { kind: 'legacy', section }
  }

  if (choice && !deepLink && !legacyAgentTab) {
    return { kind: 'overview', choice, routineSheet: false }
  }

  const collection = COLLECTION_SECTIONS[section]

  if (collection && !deepLink) {
    return { kind: 'collection', collection }
  }

  return { kind: 'legacy', section }
}

/** Every link the agent page itself writes goes through this table, so a row and its URL cannot drift. */
export function agentPageHref(owner: AgentRouteOwner, route: AgentPageRoute): string {
  const query = new URLSearchParams({ agentProfile: owner.profile })

  if (owner.connectionId) {
    query.set('connection', owner.connectionId)
  }

  const set = (key: string, value: string) => query.set(key, value)

  switch (route.kind) {
    case 'overview':
      if (route.choice) {
        set('panel', 'settings')

        const tab =
          route.choice === 'name'
            ? 'agent:name'
            : route.choice === 'style'
              ? 'config:chat'
              : route.choice === 'voice'
                ? 'config:voice'
                : route.choice === 'model'
                  ? 'config:model'
                  : 'config:safety'

        set('tab', tab)
      } else if (route.routineSheet) {
        set('panel', 'settings')
        set('tab', 'agent:schedules')
      }
      break
    case 'chats':
      set('panel', 'history')
      break
    case 'instructions':
      set('panel', 'settings')
      set('tab', 'agent:instructions')
      break
    case 'collection': {
      const target = {
        actions: ['capabilities', 'toolsets'],
        addons: ['capabilities', 'plugins'],
        apps: ['settings', 'agent:apps'],
        browser: ['settings', 'config:browser'],
        memory: ['settings', 'config:memory'],
        skills: ['capabilities', 'skills']
      }[route.collection] as [string, string]

      set('panel', target[0])
      set('tab', target[1])
      break
    }
    case 'legacy':
      return agentSettingsLegacyHref(owner, route.section)
  }

  return `${SETTINGS_ROUTE}?${query}`
}

function agentSettingsLegacyHref(owner: AgentRouteOwner, section: AgentSettingsSection): string {
  const query = new URLSearchParams(agentSettingsSearch('', section).slice(1))
  query.set('agentProfile', owner.profile)

  if (owner.connectionId) {
    query.set('connection', owner.connectionId)
  }

  return `${SETTINGS_ROUTE}?${query}`
}

/** One installed add-on's own settings page (`?tab=plugins&plugin=<key>`), pinned to this agent. */
export function agentPluginSettingsHref(owner: AgentRouteOwner, plugin: string): string {
  const query = new URLSearchParams({
    agentProfile: owner.profile,
    plugin,
    tab: 'plugins'
  })

  if (owner.connectionId) {
    query.set('connection', owner.connectionId)
  }

  return `${SETTINGS_ROUTE}?${query}`
}
