import { CAPABILITIES_ROUTE, CONNECTIONS_ROUTE, SETTINGS_ROUTE } from '../routes'
import { CONFIG_SUBPAGES } from '../settings/config-subpages'

export const AGENT_SETTINGS_GROUPS = [
  ['agent', ['general', 'instructions']],
  ['behavior', ['model', 'chat', 'memory', 'voice']],
  ['capabilities', ['tools', 'skills', 'plugins', 'messaging', 'schedules']],
  ['access', ['safety', 'browser', 'providers']],
  ['runtime', ['workspace', 'limits']]
] as const

export type AgentSettingsSection = (typeof AGENT_SETTINGS_GROUPS)[number][1][number] | 'tools-advanced'

export interface AgentSettingsPage {
  /** Links address it as `tab=config:<section>`, the config page it shares with app Settings. */
  configLink?: true
  /** The ConfigSettings section its page renders. */
  config?: string
  /** The Capabilities tab its page pins. */
  capability?: 'plugins' | 'skills' | 'toolsets'
}

/** What each section's page is: every route, link and editor branch below reads this one table. */
export const AGENT_SETTINGS_PAGES: Record<AgentSettingsSection, AgentSettingsPage> = {
  general: {},
  instructions: {},
  model: { configLink: true, config: 'model' },
  chat: { configLink: true, config: 'chat' },
  memory: { configLink: true, config: 'memory' },
  voice: { configLink: true, config: 'voice' },
  tools: { capability: 'toolsets' },
  skills: { capability: 'skills' },
  plugins: { capability: 'plugins' },
  messaging: {},
  schedules: {},
  safety: { configLink: true, config: 'safety' },
  // Browser shares config:browser's links but draws its own page (the vault, then the config).
  browser: { configLink: true },
  providers: {},
  workspace: { configLink: true, config: 'workspace' },
  limits: { config: 'advanced' },
  'tools-advanced': { capability: 'toolsets' }
}

const SECTIONS = Object.keys(AGENT_SETTINGS_PAGES) as AgentSettingsSection[]

const isSection = (id: string): id is AgentSettingsSection => Object.hasOwn(AGENT_SETTINGS_PAGES, id)

/** Legacy config links retain their target, rather than coercing unrelated/global pages to Model. */
export function resolveAgentSettingsSection(params: URLSearchParams): AgentSettingsSection | null {
  const tab = params.get('tab')
  const page = params.get('page')

  if (params.get('panel') === 'messaging') {
    return 'messaging'
  }

  if (!tab) {
    // The Overview's Capabilities heading opens the capabilities group, whose first page is Tools.
    return params.get('panel') === 'capabilities' ? 'tools' : 'general'
  }

  if (tab.startsWith('agent:')) {
    const section = tab.slice(6)

    if (section === 'limits' && page && !['runtime', 'terminal', 'output'].includes(page)) {
      return null
    }

    return isSection(section) ? section : null
  }

  if (tab.startsWith('config:')) {
    return resolveConfigSettingsSection(tab.slice(7), page)
  }

  if (tab === 'vault') {
    return ['credentials', 'sources'].includes(page ?? 'credentials') ? 'browser' : null
  }

  if (tab === 'keys') {
    // Only the tool keys live on an agent's Tools page; the Settings and Custom sub-views are the
    // global Tools & Keys page's (its "Applies to" picks the agent).
    const kview = params.get('kview')

    return kview && kview !== 'tools' ? null : 'tools-advanced'
  }

  if (tab === 'providers') {
    return 'providers'
  }

  return SECTIONS.find(section => AGENT_SETTINGS_PAGES[section].capability === tab) ?? null
}

/** Connectors are not one of an agent's settings pages: they are set up on Capabilities, for the
 *  agent chosen there. A link to the page they had here (`tab=connectors`, its older `tab=mcp`, or
 *  the `tab=agent:connectors` the settings menu wrote, which a restored window may still hold) is a
 *  link to that. */
export function isAgentConnectorsLink(params: URLSearchParams): boolean {
  return ['connectors', 'mcp', 'agent:connectors'].includes(params.get('tab') ?? '')
}

/** Capabilities > Connectors, opened on one agent. */
export const agentConnectorsHref = (agent: AgentLinkOwner): string => agentCapabilityHref('connectors', agent)

interface AgentLinkOwner {
  connectionId?: null | string
  profile: string
}

/** A Capabilities tab, opened on one agent. */
export function agentCapabilityHref(tab: string, agent: AgentLinkOwner): string {
  const query = new URLSearchParams({ tab, agentProfile: agent.profile })

  if (agent.connectionId) {
    query.set('connection', agent.connectionId)
  }

  return `${CAPABILITIES_ROUTE}?${query}`
}

/** The Connectors page (the sidebar's Connections), opened on one agent. */
export function agentConnectionsHref(agent: AgentLinkOwner): string {
  const query = new URLSearchParams({ agentProfile: agent.profile })

  if (agent.connectionId) {
    query.set('connection', agent.connectionId)
  }

  return `${CONNECTIONS_ROUTE}?${query}`
}

function resolveConfigSettingsSection(section: string, page: string | null): AgentSettingsSection | null {
  if (
    page &&
    !(section === 'model' && page === 'fallbacks') &&
    !CONFIG_SUBPAGES[section]?.some(candidate => candidate.id === page)
  ) {
    return null
  }

  if (section === 'advanced') {
    return page === 'tools' ? 'tools-advanced' : page === 'desktop' ? null : 'limits'
  }

  return isSection(section) && AGENT_SETTINGS_PAGES[section].configLink ? section : null
}

export function agentSettingsSearch(search: string, section: AgentSettingsSection): string {
  const params = new URLSearchParams(search)

  for (const key of ['page', 'field', 'setting', 'key', 'pview', 'kview', 'plugin', 'agent', 'toolset']) {
    params.delete(key)
  }

  params.set('panel', 'settings')
  params.set('tab', AGENT_SETTINGS_PAGES[section].configLink ? `config:${section}` : `agent:${section}`)

  return `?${params}`
}

/** One section of an agent's Settings tab, for links that start outside the agent page (the global
 *  Settings menu). The agent page's own sub-nav uses `agentSettingsSearch` against the live URL. */
export function agentSettingsHref(agent: AgentLinkOwner, section: AgentSettingsSection) {
  const params = new URLSearchParams(agentSettingsSearch('', section).slice(1))
  params.set('agentProfile', agent.profile)

  if (agent.connectionId) {
    params.set('connection', agent.connectionId)
  }

  return `${SETTINGS_ROUTE}?${params}`
}

/** The same section link, opening its full editor instead of a one-row choice sheet (the escape
 *  hatch the sheets and collection pages offer). */
export function agentSettingsFullHref(agent: AgentLinkOwner, section: AgentSettingsSection) {
  const params = new URLSearchParams(agentSettingsSearch('', section).slice(1))
  params.set('agentProfile', agent.profile)
  params.set('full', '1')

  if (agent.connectionId) {
    params.set('connection', agent.connectionId)
  }

  return `${SETTINGS_ROUTE}?${params}`
}

/** One child subpage of an agent's config section (e.g. `model` → `delegation` or `auxiliary`). */
export function agentSettingsSubpageHref(agent: AgentLinkOwner, section: AgentSettingsSection, page: string) {
  const params = new URLSearchParams(agentSettingsSearch('', section).slice(1))
  params.set('agentProfile', agent.profile)
  params.set('page', page)

  if (agent.connectionId) {
    params.set('connection', agent.connectionId)
  }

  return `${SETTINGS_ROUTE}?${params}`
}
