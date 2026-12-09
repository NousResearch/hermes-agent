import { type BundledLocale, isBundledLocale, useI18n } from '@/i18n'

interface MainChatCopy {
  section: string
  useActive: string
  disable: string
}

const COPY: Record<BundledLocale, MainChatCopy> = {
  en: { section: 'Main chats', useActive: 'Use active agent as main', disable: 'Turn off main chats' },
  es: {
    section: 'Chats principales',
    useActive: 'Usar el agente activo como principal',
    disable: 'Desactivar chats principales'
  },
  fr: {
    section: 'Discussions principales',
    useActive: 'Utiliser l’agent actif comme principal',
    disable: 'Désactiver les discussions principales'
  },
  de: {
    section: 'Hauptchats',
    useActive: 'Aktiven Agenten als Hauptagent verwenden',
    disable: 'Hauptchats ausschalten'
  },
  ru: { section: 'Основные чаты', useActive: 'Сделать активного агента основным', disable: 'Отключить основные чаты' },
  ja: {
    section: 'メインチャット',
    useActive: '現在のエージェントをメインにする',
    disable: 'メインチャットをオフにする'
  },
  zh: { section: '主要对话', useActive: '将当前智能体设为主要智能体', disable: '关闭主要对话' },
  'zh-hant': { section: '主要對話', useActive: '將目前代理設為主要代理', disable: '關閉主要對話' },
  ar: {
    section: 'المحادثات الرئيسية',
    useActive: 'استخدام الوكيل النشط كوكيل رئيسي',
    disable: 'إيقاف المحادثات الرئيسية'
  }
}

export function useMainChatCopy(): MainChatCopy {
  const { locale } = useI18n()

  return COPY[isBundledLocale(locale) ? locale : 'en']
}
