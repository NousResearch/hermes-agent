import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import { hostHas } from '@/lib/host-capabilities'

/** Copy the redesigned global Settings pages draw that classic never shows (Figma 856:*, 895:*):
 *  page descriptions, section names and the few row labels that differ from classic. */
export interface SettingsPagesCopy {
  archive: string
  newSessions: string
  intro: { account: string; gateways: string; sessions: string; about: string }
  /** Device-scoped pages, worded for where this renderer runs (Figma web note 832:2953). */
  hostIntro: { notifications: HostWording; keybinds: HostWording }
  /** The quiet note on a section whose settings live in this renderer's storage (856:2641). */
  savedHere: HostWording
  archiveChats: {
    period: string
    off: string
    afterDays: (days: number) => string
    archived: string
    archivedDesc: string
    view: string
    hide: string
  }
  gateway: {
    connectionMode: string
    thisHost: string
    saved: string
    savedDesc: string
    manage: string
    advancedDesc: string
    /** A saved connection's agent count, after its address (18563:12580 "[host] · [n] agents"). */
    agents: (count: number) => string
  }
  about: {
    whatsNew: string
    checkForUpdates: string
    detailsDesc: string
  }
  keybinds: { bindings: string; all: string; allDesc: string; reset: string }
  /** `browserAlerts` names the alerts group in a browser tab (856:4096); the app keeps its own. */
  notifications: { advancedDesc: string; browserAlerts: string; completionSound: string }
  account: { planCredits: string }
  schedules: { scheduled: string; scheduledDesc: string }
  model: { fallbacks: string; fallbacksDesc: string }
  providers: { addKey: string }
  messaging: { channels: string; channelsDesc: string; addChannel: string; manage: string; reconnect: string }
  /** `offline`: the vault is read over the gateway socket, so nothing loads until it reconnects. */
  vault: { credentials: string; credentialsDesc: string; managers: string; managersDesc: string; offline: string }
  /** Export / import / reset of the profile's config, which classic keeps as rail-footer icons. */
  configuration: {
    title: string
    exportDesc: string
    importDesc: string
    resetDesc: string
    export: string
    import: string
    reset: string
  }
}

interface HostWording {
  browser: string
  device: string
}

/** The wording for where this renderer runs: a browser tab (the Webapp) or the desktop app. */
export function forHost(wording: HostWording): string {
  return hostHas('webappCopy') ? wording.browser : wording.device
}
const en: SettingsPagesCopy = {
    archive: 'Archive',
    newSessions: 'New chats',
    hostIntro: {
      notifications: {
        browser: 'Alerts from this browser when Hermes needs you while the tab is in the background.',
        device: 'Alerts from this computer when Hermes needs you while the app is in the background.'
      },
      keybinds: {
        browser: 'Key bindings for this browser. Click a shortcut to change it.',
        device: 'Key bindings for this computer. Click a shortcut to change it.'
      }
    },
    savedHere: { browser: 'Saved to this browser', device: 'Saved on this computer' },
    archiveChats: {
      period: 'Archive after',
      off: 'Never',
      afterDays: days => (days === 1 ? 'After 1 day' : `After ${days} days`),
      archived: 'Archived chats',
      archivedDesc: 'Unarchive chats or delete them permanently.',
      view: 'View archive',
      hide: 'Hide archive'
    },
    intro: {
      account: 'Your Nous account: plan, credits and payment. The same on every device you sign in to.',
      gateways:
        'Where your agents run, and the machines Hermes can reach. Agents are discovered from the machines you connect.',
      sessions: 'Chat history and where new chats start, across all agents.',
      about: 'Version details for this app and your machines.'
    },
    gateway: {
      connectionMode: 'Connection mode',
      thisHost: 'This machine',
      saved: 'Saved connections',
      savedDesc: 'Every machine running Hermes that this app can reach.',
      manage: 'Manage',
      advancedDesc: 'Remote updates, startup and diagnostics',
      agents: count => (count === 1 ? '1 agent' : `${count} agents`)
    },
    about: {
      whatsNew: 'What’s new',
      checkForUpdates: 'Check for updates',
      detailsDesc: 'Build, runtime and install details'
    },
    keybinds: {
      bindings: 'Key bindings',
      all: 'All shortcuts',
      allDesc: 'The full, editable list of key bindings.',
      reset: 'Reset shortcuts to defaults'
    },
    notifications: {
      advancedDesc: 'Less common alerts',
      browserAlerts: 'Browser notifications',
      completionSound: 'Completion sound'
    },
    account: { planCredits: 'Plan & credits' },
    schedules: { scheduled: 'Scheduled', scheduledDesc: 'Each run starts fresh and posts where you choose.' },
    model: {
      fallbacks: 'Fallback models',
      fallbacksDesc: 'Backup provider and model pairs tried in order if the main model fails or hits a rate limit.'
    },
    providers: { addKey: 'Add key' },
    messaging: {
      channels: 'Channels',
      channelsDesc: 'Messages sent here reach this agent.',
      addChannel: 'Add channel',
      manage: 'Manage',
      reconnect: 'Reconnect'
    },
    vault: {
      credentials: 'Saved credentials',
      credentialsDesc: 'Logins, cards and addresses, stored encrypted. The model never sees the password.',
      managers: 'Password managers',
      managersDesc: 'Unlock once per session to let the agent use them.',
      offline: 'Hermes is offline. Saved credentials appear once it reconnects.'
    },
    configuration: {
      title: 'Configuration',
      exportDesc: "Download this agent's settings as a JSON file.",
      importDesc: 'Replace settings with a previously exported JSON file.',
      resetDesc: 'Return every setting to Hermes defaults. This cannot be undone.',
      export: 'Export',
      import: 'Import',
      reset: 'Reset…'
    }
  }
async function loadSettingsPagesCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<SettingsPagesCopy> {
  const mod = await import('./settings-pages-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const settingsPagesCopy = redesignCopyLazy('settingsPages', en, loadSettingsPagesCopyLocale)

export function useSettingsPagesCopy(): SettingsPagesCopy {
  return settingsPagesCopy(useI18n().locale)
}
