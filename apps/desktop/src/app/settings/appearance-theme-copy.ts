import { redesignCopy } from '@/i18n/redesign-copy'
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

const COPY: { en: AppearanceThemeCopy } = {
  en: {
    colorMode: ['Color mode', 'Use light or dark colors, or follow your system setting.'],
    accent: ['Accent', 'Set the color for highlights and selected controls.'],
    sidebarView: 'Sidebar view',
    sidebarViews: {
      cards: ['Default', 'Spacious cards, best if you run a few agents on one device.'],
      slim: ['Compact', 'Slimmer rows that still leave comfortable breathing room.'],
      rows: ['Extra compact', 'Maximum density to fit as many chats on screen as possible.']
    }
  }
}

export const appearanceThemeCopy = redesignCopy('appearanceTheme', COPY)
