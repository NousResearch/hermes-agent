import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The redesign's usage-stats offer (Figma 1335:32952, 1365:34379): the sidebar card, its short
 *  dialog and its tray entry. Classic keeps the composer strip and the long dialog
 *  (`t.sharedMetrics`). The promise is "a random ID", never "anonymous": that is what the
 *  product can truthfully say. */
export interface UsageStatsCopy {
  card: {
    title: string
    /** Followed by the Details link, inside the same sentence. */
    body: string
    details: string
    share: string
    decline: string
    /** The ×: it puts the card away into the notifications tray without answering. */
    later: string
  }
  dialog: {
    title: string
    intro: string
    sending: string
    seeShared: string
    share: string
    notNow: string
  }
  tray: {
    title: string
    description: string
    action: string
    /** The ×: the person asked not to be offered it here again. */
    clear: string
  }
}

const en: UsageStatsCopy = {
  card: {
    title: 'Share usage stats?',
    body: 'Help improve your experience by sharing Hermes usage.',
    details: 'Details',
    share: 'Share with Nous',
    decline: 'No thanks',
    later: 'Move to notifications'
  },
  dialog: {
    title: 'Help improve Hermes',
    intro: 'Share usage stats so we can find bugs and see what works. Your chats and files are never shared.',
    sending:
      'Includes your Desktop layout, sidebar style and spacing, even at defaults. Sent once a day with a random ID. Turn it off anytime in Settings.',
    seeShared: 'See what’s shared',
    share: 'Share stats',
    notNow: 'Not now'
  },
  tray: {
    title: 'Share usage stats?',
    description: 'Help improve Hermes. Your chats and files are never shared.',
    action: 'Review',
    clear: 'Clear'
  }
}


async function loadLocale(locale: Exclude<BundledLocale, 'en'>): Promise<UsageStatsCopy> {
  const mod = await import('./usage-stats-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const usageStatsCopy = redesignCopyLazy('usageStats', en, loadLocale)

export function useUsageStatsCopy(): UsageStatsCopy {
  return usageStatsCopy(useI18n().locale)
}
