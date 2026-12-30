import { redesignCopy } from '@/i18n/redesign-copy'
import { RU_PLURAL } from '@/i18n/ru_plural'
import type { BundledLocale } from '@/i18n/types'

interface RareFieldsCopy {
  notShown: (count: number) => string
  show: string
}

const COPY: Record<BundledLocale, RareFieldsCopy> = {
  en: {
    show: 'Show',
    notShown: count =>
      count === 1 ? '1 less common setting is not shown.' : `${count} less common settings are not shown.`
  },
  fr: {
    show: 'Afficher',
    notShown: count =>
      count === 1
        ? '1 réglage moins courant n’est pas affiché.'
        : `${count} réglages moins courants ne sont pas affichés.`
  },
  de: {
    show: 'Anzeigen',
    notShown: count =>
      count === 1
        ? '1 seltener genutzte Einstellung wird nicht angezeigt.'
        : `${count} seltener genutzte Einstellungen werden nicht angezeigt.`
  },
  es: {
    show: 'Mostrar',
    notShown: count =>
      count === 1 ? 'No se muestra 1 ajuste menos habitual.' : `No se muestran ${count} ajustes menos habituales.`
  },
  ja: { show: '表示', notShown: count => `あまり使わない設定 ${count} 件は表示していません。` },
  zh: { show: '显示', notShown: count => `有 ${count} 项不常用的设置未显示。` },
  'zh-hant': { show: '顯示', notShown: count => `有 ${count} 項不常用的設定未顯示。` },
  ru: {
    show: 'Показать',
    notShown: count =>
      `Не ${RU_PLURAL(count, 'показана', 'показаны', 'показано')} ${count} ${RU_PLURAL(count, 'редкая настройка', 'редкие настройки', 'редких настроек')}.`
  },
  ar: { show: 'إظهار', notShown: count => `عدد الإعدادات الأقل استخدامًا غير المعروضة: ${count}.` },
  cs: {
    show: 'Zobrazit',
    notShown: count =>
      count === 1
        ? '1 méně běžné nastavení je skryté.'
        : count >= 2 && count <= 4
          ? `${count} méně běžná nastavení jsou skrytá.`
          : `${count} méně běžných nastavení je skryto.`
  }
}

export const rareFieldsCopy = redesignCopy('rareFields', COPY)
