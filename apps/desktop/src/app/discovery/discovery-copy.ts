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
    /** The bell's accessible name. */
    title: string
    /** The tray's own heading. */
    heading: string
    /** The bell's accessible description while something in the tray is new. */
    unseen: string
    empty: string
    newBadge: string
    /** Clears the New marks the tray opened with. */
    markAllRead: string
    /** A row's ×: takes it out of the tray until it has news again. */
    dismiss: string
    footnote: string
    /** Reopens the welcome screen (the rename splash, or the first-time one for a newcomer). */
    openIntroduction: string
  }
  renameItem: { title: string; description: string; action: string }
  updateItem: { title: string; description: string; action: string }
  /** A routine finished with a result: the card's title is the routine's name, this its line. */
  routineResult: { description: (agent: string, when: string) => string; action: string }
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
    heading: 'Notifications & updates',
    unseen: 'Something new',
    empty: 'Nothing new right now.',
    newBadge: 'New',
    markAllRead: 'Mark all read',
    dismiss: 'Dismiss',
    footnote: 'Updates stay here until you clear them.',
    openIntroduction: 'Open introduction'
  },
  renameItem: {
    title: 'Hermes got a new look',
    description: 'See the new names and where your work lives',
    action: 'Open'
  },
  updateItem: { title: 'Update available', description: 'Install when you’re ready', action: 'Update' },
  routineResult: { description: (agent, when) => `${agent} · finished ${when}`, action: 'Open' },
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
