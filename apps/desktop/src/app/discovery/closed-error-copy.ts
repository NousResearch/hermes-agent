import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface ClosedErrorCopy {
  /** The heading in Notifications over errors and warnings that closed by themselves. */
  title: string
  /** Under a message that came up more than once (`count` is 2 or more). */
  happened: (count: number) => string
}

const copy: Record<BundledLocale, ClosedErrorCopy> = {
  en: {
    title: 'Errors and warnings',
    happened: count => `Happened ${count} times`
  },
  'pt-br': {
    title: 'Erros e avisos',
    happened: count => `Aconteceu ${count} vezes`
  },
  de: {
    title: 'Fehler und Warnungen',
    happened: count => `${count}-mal aufgetreten`
  },
  es: {
    title: 'Errores y avisos',
    happened: count => `Ha ocurrido ${count} veces`
  },
  fr: {
    title: 'Erreurs et avertissements',
    happened: count => `Survenu ${count} fois`
  },
  ja: {
    title: 'エラーと警告',
    happened: count => `${count} 回発生しました`
  },
  ru: {
    title: 'Ошибки и предупреждения',
    happened: count => `Повторов: ${count}`
  },
  zh: {
    title: '错误和警告',
    happened: count => `已发生 ${count} 次`
  },
  'zh-hant': {
    title: '錯誤和警告',
    happened: count => `已發生 ${count} 次`
  },
  ar: {
    title: 'الأخطاء والتحذيرات',
    happened: count => `عدد مرات الحدوث: ${count}`
  }
}

export const closedErrorCopy = redesignCopy('closedErrors', copy)
