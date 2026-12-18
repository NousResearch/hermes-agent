import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** Agent › Settings › Tools / Skills / Connectors & MCP / Plugins (Figma 895:13886, 895:14967,
 *  895:15892, 895:16810): the page summary, the catalog banner and each section's one-line note. */
export interface AgentCapabilityCopy {
  showAll: (count: number) => string
  moreTools: (count: number) => string
  less: string
  notAdded: string
  notAddedDesc: string
  tools: {
    summary: (toolsets: number, tools: number) => string
    bannerTitle: string
    bannerBody: string
    onDesc: string
    offDesc: (shown: number, total: number) => string
    /** Tools › Advanced: keys no toolset on this agent calls. */
    otherKeys: string
  }
  skills: {
    summary: (count: number) => string
    bannerTitle: string
    /** `count` arrives formatted for the locale. */
    bannerBody: (count: string) => string
    browse: string
    builtIn: string
    builtInDesc: (shown: number, total: number) => string
    added: string
    addedDesc: string
  }
  connectors: {
    bannerTitle: string
    bannerBody: string
    browse: string
    connected: string
    connectedDesc: string
    servers: string
    serversDesc: string
    addServer: string
  }
  plugins: {
    bannerTitle: string
    bannerBody: (count: string) => string
    browse: string
    onAgent: string
    onAgentDesc: string
    inApp: string
    inAppDesc: string
  }
}
const en: AgentCapabilityCopy = {
    showAll: count => `Show all ${count}`,
    moreTools: count => `+${count} more`,
    less: 'Less',
    notAdded: 'Not added to this agent',
    notAddedDesc: 'In the catalog, not on this agent yet.',
    tools: {
      summary: (toolsets, tools) =>
        `${toolsets} ${toolsets === 1 ? 'toolset' : 'toolsets'} on · ${tools} ${tools === 1 ? 'tool' : 'tools'}. Turn off any this agent shouldn’t use.`,
      bannerTitle: 'More toolsets in the catalog',
      bannerBody: 'Search, media, desktop control and more. All built in.',
      onDesc: 'A toolset switches all of its tools on or off together.',
      offDesc: (shown, total) =>
        shown < total
          ? `Showing ${shown} of ${total}. Turn one on to give this agent its tools.`
          : 'Turn one on to give this agent its tools.',
      otherKeys: 'Other'
    },
    skills: {
      summary: count =>
        `${count} ${count === 1 ? 'skill' : 'skills'} on for this agent. Turn off any it shouldn’t use.`,
      bannerTitle: 'Give this agent new expertise',
      bannerBody: count => `${count} ready-made skills, one click to add.`,
      browse: 'Browse the skill catalog',
      builtIn: 'Built in',
      builtInDesc: (shown, total) =>
        shown < total ? `Ship with every agent. Showing ${shown} of ${total}.` : 'Ship with every agent.',
      added: 'Added from the catalog',
      addedDesc: 'Installed for this agent only. Removing one doesn’t affect other agents.'
    },
    connectors: {
      bannerTitle: 'Bring your apps into chat',
      bannerBody: 'Sign in once, use it in every agent.',
      browse: 'Connect apps & add MCP servers',
      connected: 'Connected apps',
      connectedDesc: 'Signed in once for every agent. Turn off any this agent shouldn’t use.',
      servers: 'MCP servers',
      serversDesc: 'Installed for this agent only, with its own server address and arguments.',
      addServer: 'Add MCP server'
    },
    plugins: {
      bannerTitle: 'Extend Hermes with plugins',
      bannerBody: count => `${count} plugins from Nous and the community.`,
      browse: 'Browse the plugin catalog',
      onAgent: 'On this agent',
      onAgentDesc: 'This agent’s copy of each plugin. Removing one here doesn’t affect other agents.',
      inApp: 'Runs in the app',
      inAppDesc: 'Desktop plugins work for every agent at once. Switching or removing one here applies to all of them.'
    }
  }
async function loadAgentCapabilityCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<AgentCapabilityCopy> {
  const mod = await import('./agent-capability-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const agentCapabilityCopy = redesignCopyLazy('agentCapability', en, loadAgentCapabilityCopyLocale)

export function useAgentCapabilityCopy(): AgentCapabilityCopy {
  return agentCapabilityCopy(useI18n().locale)
}
