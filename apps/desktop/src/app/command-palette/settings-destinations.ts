import { codiconIcon } from '@/components/ui/codicon'
import type { Translations } from '@/i18n'
import {
  Activity,
  Archive,
  BarChart3,
  Globe,
  type IconComponent,
  Info,
  KeyRound,
  Settings2,
  SlidersHorizontal,
  Zap
} from '@/lib/icons'

import { SECTIONS } from '../settings/constants'
import { redesignSettingsLabels, type RedesignSettingsSection } from '../settings/redesign-navigation'
import type { RedesignNavigationCopy } from '../settings/redesign-navigation-copy'
import { configSectionAliases, settingsDestinationAliases } from '../settings/settings-search-keywords'

/** Standalone Settings destinations, the ones that are not config sections. */
type SettingsDestinationKey =
  | 'about'
  | 'archivedChats'
  | 'billing'
  | 'gateway'
  | 'keysCustom'
  | 'keysSettings'
  | 'keysTools'
  | 'plugins'
  | 'providerAccounts'
  | 'providerApiKeys'
  | 'system'
  | 'usage'

interface SettingsDestination {
  icon: IconComponent
  keywords?: string[]
  key: SettingsDestinationKey
  /** Redesign-only destination (its page does not exist in classic). */
  portalOnly?: boolean
  tab: string
}

const DESTINATIONS: readonly SettingsDestination[] = [
  {
    icon: BarChart3,
    keywords: ['account', 'plan', 'subscription', 'credits', 'upgrade', 'usage', 'account & plan'],
    key: 'billing',
    tab: 'billing'
  },
  {
    icon: Zap,
    keywords: ['accounts', 'sign in', 'oauth', 'login', 'subscription', 'models', 'anthropic', 'openai'],
    key: 'providerAccounts',
    tab: 'providers&pview=accounts'
  },
  {
    icon: KeyRound,
    keywords: ['providers', 'api key', 'keys', 'secrets', 'tokens', 'egress', 'iron proxy', 'sandbox proxy'],
    key: 'providerApiKeys',
    tab: 'providers&pview=keys'
  },
  // Connections live as Machines; their search terms come from the shell-aware Connections rows.
  { icon: Globe, key: 'gateway', tab: 'gateway' },
  {
    icon: KeyRound,
    keywords: ['api', 'secrets', 'tokens', 'credentials', 'browser', 'search'],
    key: 'keysTools',
    tab: 'keys&kview=tools'
  },
  {
    icon: Settings2,
    keywords: ['gateway', 'proxy', 'server', 'webhook', 'env', 'egress proxy', 'iron proxy'],
    key: 'keysSettings',
    tab: 'keys&kview=settings'
  },
  // Search indexes only custom keys already on disk, so the first one needs this row to be found.
  {
    icon: SlidersHorizontal,
    keywords: ['custom', 'env', '.env', 'environment', 'variables', 'secrets', 'keys', 'add key'],
    key: 'keysCustom',
    tab: 'keys&kview=custom'
  },
  {
    icon: Archive,
    keywords: ['history', 'archived', 'chats', 'chats & history'],
    key: 'archivedChats',
    tab: 'sessions'
  },
  {
    icon: BarChart3,
    keywords: ['command center', 'usage', 'tokens', 'cost', 'analytics', 'models'],
    key: 'usage',
    portalOnly: true,
    tab: 'usage'
  },
  {
    icon: Activity,
    keywords: ['command center', 'system', 'logs', 'maintenance', 'doctor', 'status', 'troubleshooting', 'health'],
    key: 'system',
    portalOnly: true,
    tab: 'system'
  },
  {
    icon: codiconIcon('extensions'),
    keywords: ['plugins', 'plugin settings', 'plugin options', 'addons', 'add-ons', 'extensions'],
    key: 'plugins',
    tab: 'plugins'
  },
  { icon: Info, keywords: ['version', 'about', 'updates', 'about & updates'], key: 'about', tab: 'about' }
]

/** Redesign destinations whose classic name differs; the rail's own label table supplies the words. */
const REDESIGN_SECTIONS: Partial<Record<SettingsDestinationKey, RedesignSettingsSection>> = {
  about: 'about',
  archivedChats: 'sessions',
  billing: 'billing',
  gateway: 'gateway',
  system: 'system',
  usage: 'usage'
}

export interface SettingsDestinationItem {
  aliases: readonly string[]
  icon: IconComponent
  id: string
  keywords: string[]
  label: string
  tab: string
}

interface SettingsDestinationItemsOptions {
  /** Keywords the two Connections rows own in this shell (the redesigned Capabilities page claims them). */
  gatewayKeywords: string[]
  /** `set` in the root list, `sp` on the Settings-scoped page. */
  idPrefix: string
  portal: boolean
  t: Translations
  copy: RedesignNavigationCopy
}

/**
 * ⌘K's Settings group. Each row wears the name the rail gives its destination in this shell, while
 * the other shell's name stays a keyword so a classic term still finds a renamed page.
 */
export function settingsDestinationItems({
  copy,
  gatewayKeywords,
  idPrefix,
  portal,
  t
}: SettingsDestinationItemsOptions): SettingsDestinationItem[] {
  const redesignLabels = redesignSettingsLabels(t, copy)

  return [
    ...SECTIONS.map(section => {
      const classic = t.settings.sections[section.id] ?? section.label
      const tab = `config:${section.id}`
      const redesigned = portal && tab === 'config:model' ? redesignLabels['config:model'] : undefined

      return {
        aliases: configSectionAliases(section.id),
        icon: section.icon,
        id: `${idPrefix}-config-${section.id}`,
        keywords: ['settings', section.label, classic, ...(redesigned ? [redesigned] : [])],
        label: redesigned ?? classic,
        tab
      }
    }),
    ...DESTINATIONS.filter(entry => portal || !entry.portalOnly).map(entry => {
      const classic = t.settings.nav[entry.key]
      const redesign = REDESIGN_SECTIONS[entry.key]

      return {
        aliases: settingsDestinationAliases(entry.key),
        icon: entry.icon,
        id: `${idPrefix}-${entry.tab}`,
        keywords: ['settings', classic, ...(entry.key === 'gateway' ? gatewayKeywords : (entry.keywords ?? []))],
        label: portal && redesign ? redesignLabels[redesign] : classic,
        tab: entry.tab
      }
    })
  ]
}
