import { redesignCopy } from '@/i18n/redesign-copy'
import { RU_PLURAL } from '@/i18n/ru_plural'
import type { BundledLocale } from '@/i18n/types'

interface RareFieldsCopy {
  notShown: (count: number) => string
}

const COPY: Record<BundledLocale, RareFieldsCopy> = {
  en: {
    notShown: count =>
      count === 1 ? '1 less common setting is not shown.' : `${count} less common settings are not shown.`
  },
  fr: {
    notShown: count =>
      count === 1
        ? '1 réglage moins courant n’est pas affiché.'
        : `${count} réglages moins courants ne sont pas affichés.`
  },
  de: {
    notShown: count =>
      count === 1
        ? '1 seltener genutzte Einstellung wird nicht angezeigt.'
        : `${count} seltener genutzte Einstellungen werden nicht angezeigt.`
  },
  es: {
    notShown: count =>
      count === 1 ? 'No se muestra 1 ajuste menos habitual.' : `No se muestran ${count} ajustes menos habituales.`
  },
  ja: { notShown: count => `あまり使わない設定 ${count} 件は表示していません。` },
  zh: { notShown: count => `有 ${count} 项不常用的设置未显示。` },
  'zh-hant': { notShown: count => `有 ${count} 項不常用的設定未顯示。` },
  ru: {
    notShown: count =>
      `Не ${RU_PLURAL(count, 'показана', 'показаны', 'показано')} ${count} ${RU_PLURAL(count, 'редкая настройка', 'редкие настройки', 'редких настроек')}.`
  },
  ar: { notShown: count => `عدد الإعدادات الأقل استخدامًا غير المعروضة: ${count}.` }
}

export const rareFieldsCopy = redesignCopy('rareFields', COPY)
