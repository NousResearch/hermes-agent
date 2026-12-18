import type { BundledLocale } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'

type Row = readonly [title: string, description: string]

/** Redesigned Appearance › Advanced (Figma 829:2712): three groups of rows, plus this device's extras. */
export interface AppearanceAdvancedCopy {
  groups: { text: string; chat: string; layout: string; device: string }
  interfaceScale: Row
  chatFont: Row
  textDirection: Row
  toolCalls: Row
  hideCodeDiffs: Row
  linkPreviews: Row
  reactions: Row
  vibeHearts: Row
  bubble: Row
  collapseThinking: Row
  density: Row
  readingWidth: Row
  timeline: Row
  pricing: Row
  welcome: Row
}
const en: AppearanceAdvancedCopy = {
    groups: { text: 'Text', chat: 'Chat', layout: 'Layout', device: 'This device' },
    interfaceScale: ['Interface scale', 'Sizes menus and controls. Ctrl/Cmd + and − work too.'],
    chatFont: ['Chat font', 'Swap in a readability face such as OpenDyslexic.'],
    textDirection: ['Text direction', 'Auto follows each paragraph’s first letter. Code stays left-to-right.'],
    toolCalls: ['Tool calls', 'Simple hides raw payloads; Technical shows full input and output.'],
    hideCodeDiffs: ['Hide code diffs', 'Show file edits as a one-line summary of lines added and removed.'],
    linkPreviews: ['Link previews', 'Rich embeds from sites like YouTube and X.'],
    reactions: ['Message reactions', 'Emoji tapbacks on messages, both ways.'],
    vibeHearts: ['Vibe hearts', 'Floating hearts when you say thanks.'],
    bubble: ['Message bubble transparency', 'Solid at 0%; outline only at 100%.'],
    collapseThinking: ['Collapse thinking', 'Keep Hermes’s reasoning tucked away until you open it.'],
    density: ['Spacing', 'How much room rows take in lists and the sidebar.'],
    readingWidth: ['Reading width', 'How wide chat messages and the composer stretch on large monitors.'],
    timeline: ['Thread timeline', 'Navigation bars along the right edge of a conversation.'],
    pricing: ['Model pricing', 'Show per-million-token prices in the model picker.'],
    welcome: ['Welcome screen', 'Wordmark and prompt on an empty chat.']
  }

async function loadAppearanceAdvancedLocale(locale: Exclude<BundledLocale, 'en'>): Promise<AppearanceAdvancedCopy> {
  const mod = await import('./appearance-advanced-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}
export const appearanceAdvancedCopy = redesignCopyLazy('appearanceAdvanced', en, loadAppearanceAdvancedLocale)
export type ReadingWidthLabels = { comfortable: string; wide: string; full: string }

const enReadingWidth: ReadingWidthLabels = { comfortable: 'Comfortable', wide: 'Wide', full: 'Full' }

async function loadReadingWidthLocale(locale: Exclude<BundledLocale, 'en'>): Promise<ReadingWidthLabels> {
  const mod = await import('./appearance-advanced-copy-locales')

  return mod.readingWidthLocales[locale]
}
export const readingWidthLabels = redesignCopyLazy('readingWidthLabels', enReadingWidth, loadReadingWidthLocale)
