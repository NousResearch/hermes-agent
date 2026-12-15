import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** A live chat whose missing updates are being fetched; `time` is when it last advanced. */
interface SessionCatchUpCopy {
  catchingUp: (time: string) => string
  catchingUpUnknown: string
}

const copy = {
  en: {
    catchingUp: (time: string) => `Catching up · last confirmed ${time}`,
    catchingUpUnknown: 'Catching up on missed updates'
  },
  fr: {
    catchingUp: (time: string) => `Rattrapage en cours · dernière confirmation ${time}`,
    catchingUpUnknown: 'Rattrapage des mises à jour manquées'
  },
  de: {
    catchingUp: (time: string) => `Wird aufgeholt · zuletzt bestätigt ${time}`,
    catchingUpUnknown: 'Verpasste Aktualisierungen werden nachgeholt'
  },
  es: {
    catchingUp: (time: string) => `Poniéndose al día · última confirmación ${time}`,
    catchingUpUnknown: 'Recuperando actualizaciones perdidas'
  },
  ja: {
    catchingUp: (time: string) => `追いついています · 最終確認 ${time}`,
    catchingUpUnknown: '取りこぼした更新を取得しています'
  },
  zh: {
    catchingUp: (time: string) => `正在同步 · 最后确认于 ${time}`,
    catchingUpUnknown: '正在补齐遗漏的更新'
  },
  'zh-hant': {
    catchingUp: (time: string) => `正在同步 · 最後確認於 ${time}`,
    catchingUpUnknown: '正在補齊遺漏的更新'
  },
  ru: {
    catchingUp: (time: string) => `Догоняем · последнее подтверждение ${time}`,
    catchingUpUnknown: 'Загружаем пропущенные обновления'
  },
  ar: {
    catchingUp: (time: string) => `جارٍ اللحاق · آخر تأكيد ${time}`,
    catchingUpUnknown: 'جارٍ جلب التحديثات الفائتة'
  }
} satisfies Record<BundledLocale, SessionCatchUpCopy>

export const sessionCatchUpCopy = redesignCopy('sessionCatchUp', copy)

export function useSessionCatchUpCopy(): SessionCatchUpCopy {
  const { locale } = useI18n()

  return sessionCatchUpCopy(locale)
}
