import { ruFields, ruPlatformDescriptions, ruPlatformIntro, ruPlatformNames } from './ru-messaging'
import type { BundledLocale } from './types'

// Server-provided identifiers are open-ended. Keep metadata overrides sparse
// so unknown platforms and new fields retain the server's copy.
interface MessagingMetadata {
  descriptions: Record<string, string>
  names?: Record<string, string>
  intros?: Record<string, string>
  fields?: Record<string, { label?: string; help: string }>
}

const metadata: Partial<Record<BundledLocale, MessagingMetadata>> = {
  ru: { descriptions: ruPlatformDescriptions, names: ruPlatformNames, intros: ruPlatformIntro, fields: ruFields },
  de: {
    descriptions: { telegram: 'Direktnachrichten, Gruppen und Themen in Telegram.' },
    intros: {
      telegram:
        'Schreibe @BotFather in Telegram, führe /newbot aus und kopiere den Token. Frage @userinfobot nach deiner numerischen Benutzer-ID.'
    },
    fields: {
      TELEGRAM_WEBHOOK_SECRET: {
        label: 'Webhook-Geheimnis',
        help: 'Telegram sendet dieses Token mit jedem Update. Bei Verwendung von TELEGRAM_WEBHOOK_URL ist es erforderlich.'
      }
    }
  },
  fr: {
    descriptions: { telegram: 'Messages privés, groupes et sujets Telegram.' },
    intros: {
      telegram:
        'Dans Telegram, envoyez /newbot à @BotFather et copiez le jeton. Demandez votre identifiant numérique à @userinfobot.'
    }
  },
  es: {
    descriptions: { telegram: 'Mensajes directos, grupos y temas de Telegram.' },
    intros: {
      telegram:
        'En Telegram, envía /newbot a @BotFather y copia el token. Pide tu identificador numérico a @userinfobot.'
    }
  },
  ja: {
    descriptions: { telegram: 'Telegram のダイレクトメッセージ、グループ、トピック。' },
    intros: {
      telegram:
        'Telegram で @BotFather に /newbot を送信し、トークンをコピーします。@userinfobot に数字のユーザー ID を問い合わせてください。'
    }
  },
  ar: {
    descriptions: { telegram: 'الرسائل الخاصة والمجموعات والمواضيع في تيليجرام.' },
    intros: {
      telegram: 'أرسل /newbot إلى @BotFather في تيليجرام وانسخ الرمز. اطلب معرّف المستخدم الرقمي من @userinfobot.'
    }
  },
  zh: { descriptions: { telegram: 'Telegram 私信、群组和话题。' } },
  'zh-hant': {
    descriptions: { telegram: 'Telegram 私訊、群組和話題。' },
    intros: { telegram: '在 Telegram 向 @BotFather 傳送 /newbot 並複製權杖，再向 @userinfobot 查詢數字使用者 ID。' }
  }
}

export function messagingMetadata(locale: string): MessagingMetadata | undefined {
  return Object.hasOwn(metadata, locale) ? metadata[locale as BundledLocale] : undefined
}
