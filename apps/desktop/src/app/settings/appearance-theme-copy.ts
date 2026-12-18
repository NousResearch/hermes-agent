import type { BundledLocale } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { PortalSidebarStyle } from '@/store/portal-sidebar-style'

type Row = readonly [title: string, description: string]

/** Settings › Appearance › Theme (HADESK-644): color mode, accent and sidebar view as titled rows. */
export interface AppearanceThemeCopy {
  colorMode: Row
  accent: Row
  sidebarView: string
  /** Each look's name under its thumbnail, and the one-liner the row shows while it is pointed at or chosen. */
  sidebarViews: Record<PortalSidebarStyle, Row>
}
const en: AppearanceThemeCopy = {
    colorMode: ['Color mode', 'Use light or dark colors, or follow your system setting.'],
    accent: ['Accent', 'Set the color for highlights and selected controls.'],
    sidebarView: 'Sidebar view',
    sidebarViews: {
      cards: ['Default', 'Spacious cards, best if you run a few agents on one device.'],
      slim: ['Compact', 'Slimmer rows that still leave comfortable breathing room.'],
      rows: ['Extra compact', 'Maximum density to fit as many chats on screen as possible.']
    }
  }
async function loadAppearanceThemeCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<AppearanceThemeCopy> {
  const mod = await import('./appearance-theme-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const appearanceThemeCopy = redesignCopyLazy('appearanceTheme', en, loadAppearanceThemeCopyLocale)
