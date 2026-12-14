import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** The redesigned Capabilities heading's description (Figma 919:9095). */
// What the page is, then the hand-off to one agent's switches: the sentence is split around the
// inline "Agent settings" link, so each locale supplies what surrounds it.
const DESCRIPTION_BASE: Record<Exclude<BundledLocale, 'it'>, readonly [what: string, before: string, after: string]> = {
  en: [
    'Everything Hermes can use: what exists, what’s allowed, and what’s signed in.',
    ' To turn something on or off for one agent, open ',
    '.'
  ],
  fr: [
    'Tout ce que Hermes peut utiliser : ce qui existe, ce qui est autorisé et ce qui est connecté.',
    ' Pour activer ou désactiver un élément pour un agent, ouvrez ',
    '.'
  ],
  de: [
    'Alles, was Hermes nutzen kann: was es gibt, was erlaubt und wo du angemeldet bist.',
    ' Um etwas für einen Agenten ein- oder auszuschalten, öffne ',
    '.'
  ],
  es: [
    'Todo lo que Hermes puede usar: lo que existe, lo que está permitido y dónde has iniciado sesión.',
    ' Para activar o desactivar algo en un agente, abre ',
    '.'
  ],
  ja: [
    'Hermes が使えるもの：存在するもの、許可されているもの、サインイン済みのもの。',
    '特定のエージェントでオン・オフするには、',
    ' を開いてください。'
  ],
  zh: ['Hermes 能使用的一切：现有的、已允许的和已登录的。', '要为某个智能体开启或关闭某项内容，请打开', '。'],
  'zh-hant': [
    'Hermes 能使用的一切：現有的、已允許的和已登入的。',
    '若要為某個智慧體開啟或關閉某項內容，請開啟',
    '。'
  ],
  ru: [
    'Всё, что может использовать Hermes: что есть, что разрешено и где выполнен вход.',
    ' Чтобы включить или выключить что-то для одного агента, откройте ',
    '.'
  ],
  ar: [
    'كل ما يمكن لـ Hermes استخدامه: ما هو موجود، وما هو مسموح، وما تم تسجيل الدخول إليه.',
    ' لتشغيل شيء أو إيقافه لوكيل واحد، افتح ',
    '.'
  ]
}

// `it` rides on the English copy until the dedicated pass translates the redesign modules.
const DESCRIPTION: Record<BundledLocale, readonly [what: string, before: string, after: string]> = {
  ...DESCRIPTION_BASE,
  it: DESCRIPTION_BASE.en
}

export interface CapabilitiesPageCopy {
  what: string
  /** Text before the inline "Agent settings" link; absent where the switches are on this page. */
  beforeAgentSettings?: string
  /** Text after the link (the sentence's full stop, or its locale's equivalent). */
  afterAgentSettings?: string
}

export const capabilitiesPageDescription = redesignCopy('capabilitiesPage', DESCRIPTION)

export function useCapabilitiesPageCopy(managedHere = false): CapabilitiesPageCopy {
  const { locale } = useI18n()
  const [what, before, after] = capabilitiesPageDescription(locale)

  return managedHere ? { what } : { what, beforeAgentSettings: before, afterAgentSettings: after }
}
