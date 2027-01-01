import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** The redesigned Capabilities heading's description (Figma 919:9095). */
// What the page is, then the hand-off to one agent's switches: the sentence is split around the
// inline "Agent settings" link, so each locale supplies what surrounds it.
const DESCRIPTION_BASE: Record<
  Exclude<BundledLocale, 'it'>,
  readonly [what: string, before: string, after: string, agents: (target: string) => string, thisDevice: string]
> = {
  en: [
    'Everything Hermes can use: what exists, what’s allowed, and what’s signed in.',
    ' To turn something on or off for one agent, open ',
    '.',
    target => `Add independent agents to ${target}. Each has its own chats, tools, and instructions.`,
    'this device'
  ],
  fr: [
    'Tout ce que Hermes peut utiliser : ce qui existe, ce qui est autorisé et ce qui est connecté.',
    ' Pour activer ou désactiver un élément pour un agent, ouvrez ',
    '.',
    target =>
      `Ajoutez des agents indépendants sur ${target}. Chacun a ses propres conversations, outils et instructions.`,
    'cet appareil'
  ],
  de: [
    'Alles, was Hermes nutzen kann: was es gibt, was erlaubt und wo du angemeldet bist.',
    ' Um etwas für einen Agenten ein- oder auszuschalten, öffne ',
    '.',
    target => `Füge auf ${target} unabhängige Agenten hinzu. Jeder hat eigene Chats, Werkzeuge und Anweisungen.`,
    'diesem Gerät'
  ],
  es: [
    'Todo lo que Hermes puede usar: lo que existe, lo que está permitido y dónde has iniciado sesión.',
    ' Para activar o desactivar algo en un agente, abre ',
    '.',
    target =>
      `Añade agentes independientes a ${target}. Cada uno tiene sus propios chats, herramientas e instrucciones.`,
    'este dispositivo'
  ],
  ja: [
    'Hermes が使えるもの：存在するもの、許可されているもの、サインイン済みのもの。',
    '特定のエージェントでオン・オフするには、',
    ' を開いてください。',
    target =>
      `${target} に独立したエージェントを追加します。各エージェントには専用のチャット、ツール、指示があります。`,
    'このデバイス'
  ],
  zh: [
    'Hermes 能使用的一切：现有的、已允许的和已登录的。',
    '要为某个智能体开启或关闭某项内容，请打开',
    '。',
    target => `向${target}添加独立的智能体。每个智能体都有自己的对话、工具和指令。`,
    '此设备'
  ],
  'zh-hant': [
    'Hermes 能使用的一切：現有的、已允許的和已登入的。',
    '若要為某個智慧體開啟或關閉某項內容，請開啟',
    '。',
    target => `在${target}上新增獨立的智慧體。每個智慧體都有自己的對話、工具和指令。`,
    '此裝置'
  ],
  ru: [
    'Всё, что может использовать Hermes: что есть, что разрешено и где выполнен вход.',
    ' Чтобы включить или выключить что-то для одного агента, откройте ',
    '.',
    target => `Добавьте независимых агентов на ${target}. У каждого свои чаты, инструменты и инструкции.`,
    'это устройство'
  ],
  ar: [
    'كل ما يمكن لـ Hermes استخدامه: ما هو موجود، وما هو مسموح، وما تم تسجيل الدخول إليه.',
    ' لتشغيل شيء أو إيقافه لوكيل واحد، افتح ',
    '.',
    target => `أضف وكلاء مستقلين إلى ${target}. لكل وكيل محادثاته وأدواته وتعليماته الخاصة.`,
    'هذا الجهاز'
  ]
}

// `it` rides on the English copy until the dedicated pass translates the redesign modules.
const DESCRIPTION: Record<BundledLocale, (typeof DESCRIPTION_BASE)['en']> = {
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
