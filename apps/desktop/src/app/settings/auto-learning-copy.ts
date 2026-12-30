import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** `auxiliary.background_review.level`: the level names, the short note beside each in the open
 *  list, and the row's description while that level is chosen. The row's title is a field label. */
const en = {
  labels: { low: 'Low', medium: 'Medium', high: 'High' },
  hints: { low: 'only your corrections', medium: 'proven, reusable lessons', high: 'most chats' },
  descriptions: {
    low: 'Saves only your corrections and what you ask it to remember.',
    medium: 'Saves your corrections and proven lessons that will help again.',
    high: 'Looks for something to save in most chats.'
  },
  disabled: 'Automatic reviews are turned off in the config, so this has no effect right now.'
}

type AutoLearningCopy = typeof en

const copy = {
  en,
  fr: {
    labels: { low: 'Faible', medium: 'Moyen', high: 'Élevé' },
    hints: { low: 'vos corrections uniquement', medium: 'leçons éprouvées et réutilisables', high: 'la plupart des discussions' },
    descriptions: {
      low: 'Enregistre uniquement vos corrections et ce que vous lui demandez de retenir.',
      medium: 'Enregistre vos corrections et les leçons éprouvées qui resserviront.',
      high: 'Cherche quelque chose à enregistrer dans la plupart des discussions.'
    },
    disabled: 'Les analyses automatiques sont désactivées dans la configuration : ce réglage est sans effet pour le moment.'
  },
  de: {
    labels: { low: 'Wenig', medium: 'Mittel', high: 'Viel' },
    hints: { low: 'nur deine Korrekturen', medium: 'bewährte, wiederverwendbare Lehren', high: 'aus den meisten Chats' },
    descriptions: {
      low: 'Speichert nur deine Korrekturen und was du dir merken lässt.',
      medium: 'Speichert deine Korrekturen und bewährte Lehren, die wieder helfen.',
      high: 'Sucht in den meisten Chats nach etwas zum Speichern.'
    },
    disabled: 'Automatische Auswertungen sind in der Konfiguration ausgeschaltet, daher wirkt diese Einstellung gerade nicht.'
  },
  es: {
    labels: { low: 'Poco', medium: 'Medio', high: 'Mucho' },
    hints: { low: 'solo tus correcciones', medium: 'lecciones probadas y reutilizables', high: 'la mayoría de los chats' },
    descriptions: {
      low: 'Guarda solo tus correcciones y lo que le pides que recuerde.',
      medium: 'Guarda tus correcciones y las lecciones probadas que volverán a servir.',
      high: 'Busca algo que guardar en la mayoría de los chats.'
    },
    disabled: 'Las revisiones automáticas están desactivadas en la configuración, así que ahora no tiene efecto.'
  },
  ja: {
    labels: { low: '少なめ', medium: '標準', high: '多め' },
    hints: { low: '訂正した内容のみ', medium: '実証済みで再利用できる学び', high: 'ほとんどのチャット' },
    descriptions: {
      low: 'あなたの訂正と、覚えるよう頼んだことだけを保存します。',
      medium: 'あなたの訂正と、今後も役立つ実証済みの学びを保存します。',
      high: 'ほとんどのチャットで保存できることを探します。'
    },
    disabled: '設定で自動レビューがオフになっているため、現在この設定は効果がありません。'
  },
  zh: {
    labels: { low: '少', medium: '中', high: '多' },
    hints: { low: '仅限你的纠正', medium: '经过验证、可复用的经验', high: '大多数对话' },
    descriptions: {
      low: '只保存你的纠正和你要求记住的内容。',
      medium: '保存你的纠正，以及经过验证、以后还用得上的经验。',
      high: '在大多数对话中寻找可保存的内容。'
    },
    disabled: '配置中已关闭自动复盘，因此此设置目前不起作用。'
  },
  'zh-hant': {
    labels: { low: '少', medium: '中', high: '多' },
    hints: { low: '僅限你的糾正', medium: '經過驗證、可重複使用的經驗', high: '大多數對話' },
    descriptions: {
      low: '只儲存你的糾正和你要求記住的內容。',
      medium: '儲存你的糾正，以及經過驗證、日後還用得上的經驗。',
      high: '在大多數對話中尋找可儲存的內容。'
    },
    disabled: '設定檔已關閉自動回顧，因此此設定目前沒有作用。'
  },
  ru: {
    labels: { low: 'Мало', medium: 'Средне', high: 'Много' },
    hints: { low: 'только ваши правки', medium: 'полезное и проверенное', high: 'почти каждый чат' },
    descriptions: {
      low: 'Сохраняет только ваши правки и то, что вы попросили запомнить.',
      medium: 'Сохраняет ваши правки и проверенные приёмы, которые пригодятся снова.',
      high: 'Ищет, что сохранить, почти в каждом чате.'
    },
    disabled: 'Автоматический разбор чатов выключен в конфиге, поэтому сейчас настройка не действует.'
  },
  ar: {
    labels: { low: 'قليل', medium: 'متوسط', high: 'كثير' },
    hints: { low: 'تصحيحاتك فقط', medium: 'دروس مجرّبة قابلة لإعادة الاستخدام', high: 'معظم المحادثات' },
    descriptions: {
      low: 'يحفظ تصحيحاتك وما تطلب منه تذكّره فقط.',
      medium: 'يحفظ تصحيحاتك والدروس المجرّبة التي ستفيد مجددًا.',
      high: 'يبحث عما يستحق الحفظ في معظم المحادثات.'
    },
    disabled: 'المراجعات التلقائية معطّلة في الإعدادات، لذا لا تأثير لهذا الخيار حاليًا.'
  }
} satisfies Record<BundledLocale, AutoLearningCopy>

export const autoLearningCopy = redesignCopy('autoLearning', copy)

export function useAutoLearningCopy(): AutoLearningCopy {
  const { locale } = useI18n()

  return autoLearningCopy(locale)
}
