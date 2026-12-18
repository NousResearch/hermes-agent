import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'

/** Every destination row on the full-page Settings home (HADESK-440), keyed by destination. */
export type SettingsHomeRowId =
  | 'billing'
  | 'usage'
  | 'sessions'
  | 'models'
  | 'backup'
  | 'providers'
  | 'appearance'
  | 'notifications'
  | 'keybinds'
  | 'gateway'
  | 'system'
  | 'about'
  | 'documentation'
  | 'plugins'
  | 'advanced'

/**
 * The Settings home's own copy: the page's description (first visit and after the banner is
 * dismissed), the one-time banner, the home's section headings, and one accurate line per row.
 * Labels stay in the existing catalogs; this module only adds what the landing never needed.
 */
export interface SettingsHomeCopy {
  /** The description under the H1, before and after the first-visit banner is dismissed. */
  description: { firstVisit: string; dismissed: string }
  /** The quiet header link that replaced the sidebar menu's Agent settings row. */
  agentSettingsLink: string
  banner: {
    title: string
    body: string
    dismiss: string
    agentSettings: string
  }
  sections: {
    account: { title: string; description: string }
    models: { title: string; description: string }
    look: { title: string; description: string }
    computers: { title: string; description: string }
    help: { title: string; description: string }
  }
  modelsRowLabel: string
  rows: Record<SettingsHomeRowId, string>
}
const en: SettingsHomeCopy = {
    description: {
      firstVisit:
        'How Hermes works for you, across every agent. Settings for a single agent live on that agent’s page.',
      dismissed:
        'These settings apply to all your agents. Each agent has its own settings for the model it uses and the providers it connects to.'
    },
    agentSettingsLink: 'Go to agent settings',
    banner: {
      title: 'These settings apply to every agent',
      body: 'Each agent also has its own settings: its AI model, instructions, tools, and when it asks you first. Change those on the agent’s page.',
      dismiss: 'Got it',
      agentSettings: 'Go to agent settings'
    },
    sections: {
      account: {
        title: 'Your account and data',
        description: 'Who is signed in, your plan, what you have used, and your past chats.'
      },
      models: {
        title: 'Models',
        description: 'Choose the main model, backup fallbacks, subagents, and provider keys.'
      },
      look: {
        title: 'Look and feel',
        description: 'How Hermes looks, and how it gets your attention.'
      },
      computers: {
        title: 'Your computers',
        description: 'Where your agents run, and whether Hermes is running well there.'
      },
      help: {
        title: 'Help and advanced',
        description: 'Updates, guides, and options for power users. Most people never need Advanced.'
      }
    },
    modelsRowLabel: 'Models & fallbacks',
    rows: {
      billing: 'Your Nous account, plan and billing',
      usage: 'How much AI you have used, by model and by agent',
      sessions: 'Archiving old chats, and where new chats start',
      models: 'Main model, fallback chain, subagent delegation, and auxiliary models',
      backup: 'Back up your settings, or move them to another computer',
      providers: 'Manage the accounts and API keys the active agent uses to access AI models.',
      appearance: 'Light or dark, text size, language and background',
      notifications: 'Alerts when Hermes needs you, and its sounds',
      keybinds: 'Keys for common actions, and how to change them',
      gateway: 'Computers your agents run on, and connecting more of them',
      system: 'Check that Hermes is running well on this computer, and fix problems',
      about: 'Your version, and getting the latest one',
      documentation: 'Guides and answers on the Hermes website',
      plugins: 'Settings pages added by your installed plugins',
      advanced: 'Startup, limits, import and export, and other technical options'
    }
  }
async function loadSettingsHomeCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<SettingsHomeCopy> {
  const mod = await import('./settings-home-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const settingsHomeCopy = redesignCopyLazy('settingsHome', en, loadSettingsHomeCopyLocale)

export function useSettingsHomeCopy(): SettingsHomeCopy {
  const { locale } = useI18n()

  return settingsHomeCopy(locale)
}
