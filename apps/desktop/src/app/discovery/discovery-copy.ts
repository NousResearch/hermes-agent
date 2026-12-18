import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'
import type { OldNameAlias } from '@/lib/old-name-aliases'

/** The redesign's discovery surfaces (notifications tray, rename splash, new-version notice, the
 *  palette's old-word rows). Only the redesign renders them. The new nouns (Chats, Agents, ...)
 *  are the rail's own labels, read from the catalog where the rail reads them; this module holds
 *  only the classic words they replace and the surfaces' own sentences. */
export interface DiscoveryCopy {
  /** The words the classic interface used, as it showed them: the rename splash names them, and
   *  ⌘K matches them in this language. */
  classicNames: Record<OldNameAlias['code'], string>
  tray: {
    /** The bell's accessible name and the tray's heading. */
    title: string
    /** The bell's accessible description while something in the tray is new. */
    unseen: string
    empty: string
    /** Marks every listed notice read. */
    markAllRead: string
    /** A card's ×, in its tooltip. */
    dismissNotification: string
    /** The ×'s accessible name, which names the card it removes. */
    dismissNamed: (headline: string) => string
    /** The header's ×, in its tooltip and accessible name. */
    closeTray: string
    /** Exposed to assistive tech on a card the person has not read yet. */
    unread: string
    /** The footer's undismissed total. */
    notifications: (count: number) => string
    /** The tray's two section headings. */
    appUpdates: string
    fromHermes: string
    /** Announced after an external action's label. */
    opensInNewTab: string
    /** Reopens the welcome screen (the rename splash, or the first-time one for a newcomer). */
    openIntroduction: string
  }
  renameItem: { title: string; description: string; action: string }
  updateItem: { title: string; description: string; action: string }
  /** A routine finished with a result: the card's title is the routine's name, this its line. */
  routineResult: { description: (agent: string, when: string) => string; action: string }
  /** Hermes Mobile is out. The Cloud lines show only to a person on a paid Nous Portal plan. */
  mobileApp: {
    title: string
    description: string
    action: string
    cloudDescription: string
    cloudAction: string
    qrLabel: string
    qrCaption: string
  }
  newVersion: {
    eyebrow: string
    title: string
    description: string
    notice: string
    refresh: string
    /** Puts the notice in the chat away; the tray keeps it. */
    later: string
  }
  renameSplash: {
    eyebrow: string
    title: string
    subtitle: string
    /** The rows' list, for assistive tech. */
    listLabel: string
    /** The row's accessible name, as its arrow shows it. */
    renamed: (classic: string, current: string) => string
    lines: Record<'agents' | 'chats' | 'library' | 'machines' | 'routines', string>
    /** A count with more beyond the loaded page ("128+"). */
    atLeast: (count: string) => string
    footnote: string
    done: string
  }
  /** A ⌘K row's second line for a renamed place, found by its classic word ("Formerly Sessions"). */
  formerlyLine: (classic: string) => string
}

const en: DiscoveryCopy = {
  classicNames: {
    sessions: 'Sessions',
    profiles: 'Profiles',
    artifacts: 'Artifacts',
    cron: 'Cron jobs',
    gateways: 'Gateways'
  },
  tray: {
    title: 'Notifications',
    unseen: 'Something new',
    empty: 'Nothing new right now.',
    markAllRead: 'Mark all read',
    dismissNotification: 'Dismiss notification',
    dismissNamed: headline => `Dismiss notification: ${headline}`,
    closeTray: 'Close tray',
    unread: 'Unread',
    notifications: count => `${count} ${count === 1 ? 'notification' : 'notifications'}`,
    appUpdates: 'App updates',
    fromHermes: 'From Hermes',
    opensInNewTab: 'opens in a new tab',
    openIntroduction: 'Open introduction'
  },
  renameItem: {
    title: 'Hermes got a new look',
    description: 'See the new names and where your work lives',
    action: 'Open'
  },
  updateItem: { title: 'Update available', description: 'Install when you’re ready', action: 'Update' },
  routineResult: { description: (agent, when) => `${agent} · finished ${when}`, action: 'Open' },
  mobileApp: {
    title: 'Hermes Mobile app is here!',
    description: 'Chat with your agents from your phone, on iOS and Android.',
    action: 'Get the app',
    cloudDescription: 'Chat with your agents from your phone. Your plan includes Hermes Cloud: copy your agents there and they’re always on, ready in the app.',
    cloudAction: 'Transfer your agents to Hermes Cloud',
    qrLabel: 'QR code to download the Hermes mobile app',
    qrCaption: 'Scan on your phone to download'
  },
  newVersion: {
    eyebrow: 'Update ready',
    title: 'A new version of Hermes is ready',
    description: 'It loads when you start a new chat. Nothing you’re doing is lost.',
    notice: 'A new Hermes is ready. It loads when you start a new chat.',
    refresh: 'Refresh now',
    later: 'Later'
  },
  renameSplash: {
    eyebrow: 'Welcome back / What moved',
    title: 'Hermes got a new look',
    subtitle: 'New names, familiar concepts. Select a row to find its new home.',
    listLabel: 'What was renamed',
    renamed: (classic, current) => `${classic}, now ${current}`,
    lines: {
      chats: 'Each chat sits under the agent that ran it',
      agents: 'Your experts, with their settings and memory',
      library: 'Everything your agents make',
      routines: 'Tasks that keep running on a schedule',
      machines: 'Where your agents run'
    },
    atLeast: count => `${count}+`,
    footnote: 'Click a navigation item or press Esc to close. Reopen from Notifications.',
    done: 'Let’s get to work'
  },
  formerlyLine: classic => `Formerly ${classic}`
}


async function loadLocale(locale: Exclude<BundledLocale, 'en'>): Promise<DiscoveryCopy> {
  const mod = await import('./discovery-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const discoveryCopy = redesignCopyLazy('discovery', en, loadLocale)

export function useDiscoveryCopy(): DiscoveryCopy {
  return discoveryCopy(useI18n().locale)
}
