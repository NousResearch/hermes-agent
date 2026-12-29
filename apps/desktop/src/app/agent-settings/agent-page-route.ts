import { CRON_ROUTE, SETTINGS_ROUTE } from '../routes'

import type { AgentRouteOwner } from './data'
import {
  agentCapabilityHref,
  agentConnectionsHref,
  agentSettingsSearch,
  type AgentSettingsSection,
  resolveAgentSettingsSection
} from './settings-routes'

/** The five choices that open the 640px sheet over the Overview (HADESK-380). */
export type AgentChoiceSheet = 'name' | 'style' | 'model' | 'approvals'

/** A collection is its own full page: names and switches, never the old settings list. */
export type AgentCollection = 'skills' | 'actions' | 'plugins' | 'memory' | 'browser'

export type AgentPageRoute =
  | { kind: 'overview'; choice: null | AgentChoiceSheet }
  /** The agent's routines live on the Routines page; an old section link redirects there. */
  | { kind: 'routines' }
  /** An agent's connected apps live on the Connections page; the old Connected apps link redirects there. */
  | { kind: 'connections' }
  | { kind: 'instructions' }
  | { kind: 'collection'; collection: AgentCollection }
  | { kind: 'legacy'; section: AgentSettingsSection }

const CHOICE_SECTIONS: Partial<Record<AgentSettingsSection, AgentChoiceSheet>> = {
  model: 'model',
  chat: 'style',
  safety: 'approvals'
}

/** The settings link each choice sheet answers to. */
const CHOICE_TABS: Record<AgentChoiceSheet, string> = {
  approvals: 'config:safety',
  model: 'config:model',
  name: 'agent:name',
  style: 'config:chat'
}

const COLLECTION_SECTIONS: Partial<Record<AgentSettingsSection, AgentCollection>> = {
  memory: 'memory',
  tools: 'actions',
  skills: 'skills',
  plugins: 'plugins',
  browser: 'browser'
}

/** The one route table: every URL the agent page accepts, old or new, resolves here. The Overview is
 *  the page; the old `?panel=settings&tab=…` links either open its matching choice sheet, a
 *  collection page, or the same editor page they named before. */
export function agentSettingsPage(params: URLSearchParams): AgentPageRoute {
  const panel = params.get('panel')
  const tab = params.get('tab') ?? ''

  // The per-agent chats page is gone (the sidebar lists an agent's chats): an old link opens the Overview.
  if (panel === 'history') {
    return { kind: 'overview', choice: null }
  }

  // A plugin entry's own settings page, reached from the Plugins page or a catalog card: it names
  // the plugin in `agent`/`plugin`, so it keeps the editor page rather than the Plugins list.
  if (tab === 'plugins' && (params.get('agent') || params.get('plugin') || params.get('ppage'))) {
    return { kind: 'legacy', section: 'plugins' }
  }

  if (tab === 'agent:apps') {
    return { kind: 'connections' }
  }

  if (tab === 'agent:name') {
    return { kind: 'overview', choice: 'name' }
  }

  if (!panel && !tab) {
    return { kind: 'overview', choice: null }
  }

  const section = resolveAgentSettingsSection(params)

  if (!section) {
    return { kind: 'overview', choice: null }
  }

  if (section === 'instructions') {
    return { kind: 'instructions' }
  }

  if (section === 'schedules') {
    return { kind: 'routines' }
  }

  return sectionRoute(params, section)
}

/** What a resolved section opens: the full editor, its one-row sheet, or its collection page. */
function sectionRoute(params: URLSearchParams, section: AgentSettingsSection): AgentPageRoute {
  const tab = params.get('tab') ?? ''
  const deepLink = ['page', 'field', 'aux'].some(key => params.get(key))
  // `tab=keys` is the full Tools editor's legacy link, never the Tools collection sheet.
  const legacyAgentTab = tab.startsWith('agent:') || tab === 'keys'
  const choice = CHOICE_SECTIONS[section]

  // The sheets' "More settings" escape hatch: the same section link with `full=1` (or `view=full`)
  // opens the full editor page, breadcrumb and all, instead of intercepting back into the sheet.
  if (params.get('full') === '1' || params.get('view') === 'full') {
    return { kind: 'legacy', section }
  }

  if (choice && !deepLink && !legacyAgentTab) {
    return { kind: 'overview', choice }
  }

  const collection = COLLECTION_SECTIONS[section]

  if (collection && !deepLink && !legacyAgentTab) {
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

        set('tab', CHOICE_TABS[route.choice])
      }
      break
    case 'routines':
      return CRON_ROUTE
    case 'connections':
      return agentConnectionsHref(owner)
    case 'instructions':
      set('panel', 'settings')
      set('tab', 'agent:instructions')
      break
    case 'collection': {
      const target = {
        actions: ['capabilities', 'toolsets'],
        plugins: ['capabilities', 'plugins'],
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

/** Where this agent's plugins are updated. Classic has no agent page: its Settings link would open the plugins'
 *  own settings, so it goes to Capabilities, scoped to the agent. */
export function agentPluginUpdatesHref(owner: AgentRouteOwner, portal: boolean): string {
  return portal
    ? agentPageHref(owner, { collection: 'plugins', kind: 'collection' })
    : agentCapabilityHref('plugins', owner)
}

function agentSettingsLegacyHref(owner: AgentRouteOwner, section: AgentSettingsSection): string {
  const query = new URLSearchParams(agentSettingsSearch('', section).slice(1))
  query.set('agentProfile', owner.profile)

  if (owner.connectionId) {
    query.set('connection', owner.connectionId)
  }

  return `${SETTINGS_ROUTE}?${query}`
}

/** One installed add-on's own settings page (`?tab=plugins&agent=<key>`), pinned to this agent. */
export function agentPluginSettingsHref(owner: AgentRouteOwner, plugin: string): string {
  const query = new URLSearchParams({
    agent: plugin,
    agentProfile: owner.profile,
    tab: 'plugins'
  })
  if (owner.connectionId) {
    query.set('connection', owner.connectionId)
  }

  return `${SETTINGS_ROUTE}?${query}`
}
