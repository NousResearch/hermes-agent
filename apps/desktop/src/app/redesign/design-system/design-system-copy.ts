import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

import type { GalleryGroup } from './registry/types'

/** The design system page's chrome. What it documents (token names, values, the source comments, the
 *  primitives' one-line uses, DESIGN.md's table) is the code's own text and stays as written. */
export interface DesignSystemCopy {
  title: string
  description: string
  /** The page panel's title. */
  contents: string
  preview: string
  previewNote: string
  mode: string
  light: string
  dark: string
  accent: string
  tokens: string
  tokensIntro: string
  tokenCount: (count: number) => string
  /** Token families, by token file (`raw` for raw.css). A file without a name shows its file name. */
  families: Record<string, string>
  copyName: (name: string) => string
  components: string
  componentsIntro: string
  contentSystem: string
  contentSystemIntro: string
  groups: Record<GalleryGroup, string>
  notShown: string
  notShownIntro: string
  stillToUnify: string
  stillToUnifyIntro: string
}

const en: DesignSystemCopy = {
  title: 'Design system',
  description:
    'The tokens and primitives the redesign is built from, drawn from the code that ships them. Figma sets the direction; this page, the tokens and DESIGN.md are the reference.',
  contents: 'Contents',
  preview: 'Preview',
  previewNote: 'These change your appearance setting.',
  mode: 'Mode',
  light: 'Light',
  dark: 'Dark',
  accent: 'Accent',
  tokens: 'Tokens',
  tokensIntro:
    'Every token in src/app/redesign/tokens, read from the CSS. Values are resolved in the current theme; select a name to copy it.',
  tokenCount: count => `${count} ${count === 1 ? 'token' : 'tokens'}`,
  families: {
    raw: 'Primitives',
    color: 'Colour',
    type: 'Type',
    space: 'Space and layout',
    shape: 'Shape',
    motion: 'Motion',
    layers: 'Layers',
    bridge: 'Bridge',
    sidebar: 'Chat sidebar',
    tailwind: 'Utilities'
  },
  copyName: name => `Copy ${name}`,
  components: 'Components',
  componentsIntro:
    'The primitives in src/components/ui and the page frame, rendered live in their variants and states.',
  groups: {
    actions: 'Actions',
    inputs: 'Inputs',
    overlays: 'Overlays',
    feedback: 'Feedback',
    layout: 'Layout',
    text: 'Text',
    icons: 'Icons'
  },
  notShown: 'Not shown',
  notShownIntro: 'Files in src/components/ui this page does not render, and why.',
  contentSystem: 'Content system',
  contentSystemIntro:
    'How a section, its rows, a notice and a usage row share one text edge, one family and two sizes.',
  stillToUnify: 'Still to unify',
  stillToUnifyIntro: 'Where the implementation still differs from the language, from DESIGN.md, which owns the list.'
}
async function loadDesignSystemCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<DesignSystemCopy> {
  const mod = await import('./design-system-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const designSystemCopy = redesignCopyLazy('designSystem', en, loadDesignSystemCopyLocale)

export function useDesignSystemCopy(): DesignSystemCopy {
  return designSystemCopy(useI18n().locale)
}
