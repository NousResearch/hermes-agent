import type { BundledLocale } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'

export interface AppearanceOverviewCopy {
  intro: string
  reading: string
  size: string
  sizeDescription: string
  defaultBadge: string
  languageDescription: string
  tips: string
  tipsDescription: string
  artwork: string
  artworkDescription: string
  artworkDisabledNote: string
  switchToPortal: string
  advancedDescription: string
}
const en: AppearanceOverviewCopy = {
    intro: 'Choose how Hermes looks. The basics are below; everything else lives in Advanced.',
    reading: 'Reading & display',
    size: 'Text size',
    sizeDescription: 'Scales chat text and the composer.',
    defaultBadge: 'Default',
    languageDescription: 'Interface language. Chats stay in whatever language you write.',
    tips: 'Tips & guided tours',
    tipsDescription: 'Occasional hints while you learn the app. Turns off after 30 days.',
    artwork: 'Background artwork',
    artworkDescription: 'Paints an artwork behind the app. Off leaves the plain background and its grain.',
    artworkDisabledNote: 'Background artwork is only available on the default Portal theme.',
    switchToPortal: 'Switch to Portal',
    advancedDescription: 'Themes, scale, fonts, chat details and window layout'
  }
async function loadAppearanceOverviewCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<AppearanceOverviewCopy> {
  const mod = await import('./appearance-overview-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const appearanceOverviewCopy = redesignCopyLazy('appearanceOverview', en, loadAppearanceOverviewCopyLocale)
