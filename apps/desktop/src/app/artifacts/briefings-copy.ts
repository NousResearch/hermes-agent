import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** Words for the briefing series strip above the Artifacts tables. */
export interface BriefingsCopy {
  title: string
  current: string
  previous: string
  opened: (time: string) => string
  neverOpened: string
  unread: string
  gone: string
  openPrevious: string
  noneAvailable: string
}

const en: BriefingsCopy = {
  title: 'Briefings',
  current: 'Current edition',
  previous: 'Previous editions',
  opened: time => `Opened ${time}`,
  neverOpened: 'Not opened yet',
  unread: 'New',
  gone: 'This edition is no longer available.',
  openPrevious: 'Open previous edition',
  noneAvailable: 'No edition of this briefing is available.'
}

const fr: BriefingsCopy = {
  title: 'Briefings',
  current: 'Édition actuelle',
  previous: 'Éditions précédentes',
  opened: time => `Ouvert ${time}`,
  neverOpened: 'Pas encore ouvert',
  unread: 'Nouveau',
  gone: 'Cette édition n’est plus disponible.',
  openPrevious: 'Ouvrir l’édition précédente',
  noneAvailable: 'Aucune édition de ce briefing n’est disponible.'
}

const de: BriefingsCopy = {
  title: 'Briefings',
  current: 'Aktuelle Ausgabe',
  previous: 'Frühere Ausgaben',
  opened: time => `Geöffnet ${time}`,
  neverOpened: 'Noch nicht geöffnet',
  unread: 'Neu',
  gone: 'Diese Ausgabe ist nicht mehr verfügbar.',
  openPrevious: 'Vorherige Ausgabe öffnen',
  noneAvailable: 'Keine Ausgabe dieses Briefings ist verfügbar.'
}

const es: BriefingsCopy = {
  title: 'Informes',
  current: 'Edición actual',
  previous: 'Ediciones anteriores',
  opened: time => `Abierto ${time}`,
  neverOpened: 'Aún no abierto',
  unread: 'Nuevo',
  gone: 'Esta edición ya no está disponible.',
  openPrevious: 'Abrir la edición anterior',
  noneAvailable: 'No hay ninguna edición disponible de este informe.'
}

const ja: BriefingsCopy = {
  title: 'ブリーフィング',
  current: '最新版',
  previous: '過去の版',
  opened: time => `${time} に開きました`,
  neverOpened: '未読',
  unread: '新着',
  gone: 'この版は利用できなくなりました。',
  openPrevious: '前の版を開く',
  noneAvailable: 'このブリーフィングで利用できる版はありません。'
}

const zh: BriefingsCopy = {
  title: '简报',
  current: '当前版本',
  previous: '以前的版本',
  opened: time => `打开于 ${time}`,
  neverOpened: '尚未打开',
  unread: '新',
  gone: '此版本已不可用。',
  openPrevious: '打开上一版本',
  noneAvailable: '此简报没有可用的版本。'
}

const zhHant: BriefingsCopy = {
  title: '簡報',
  current: '目前版本',
  previous: '先前的版本',
  opened: time => `開啟於 ${time}`,
  neverOpened: '尚未開啟',
  unread: '新',
  gone: '此版本已無法使用。',
  openPrevious: '開啟上一版本',
  noneAvailable: '此簡報沒有可用的版本。'
}

const ru: BriefingsCopy = {
  title: 'Сводки',
  current: 'Текущий выпуск',
  previous: 'Предыдущие выпуски',
  opened: time => `Открыто ${time}`,
  neverOpened: 'Ещё не открыто',
  unread: 'Новое',
  gone: 'Этот выпуск больше недоступен.',
  openPrevious: 'Открыть предыдущий выпуск',
  noneAvailable: 'Нет доступных выпусков этой сводки.'
}

const ar: BriefingsCopy = {
  title: 'الموجزات',
  current: 'الإصدار الحالي',
  previous: 'الإصدارات السابقة',
  opened: time => `فُتح ${time}`,
  neverOpened: 'لم يُفتح بعد',
  unread: 'جديد',
  gone: 'هذا الإصدار لم يعد متاحًا.',
  openPrevious: 'فتح الإصدار السابق',
  noneAvailable: 'لا يتوفر أي إصدار من هذا الموجز.'
}

const COPY: Record<BundledLocale, BriefingsCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar }

export const briefingsCopy = redesignCopy('briefings', COPY)

export function useBriefingsCopy(): BriefingsCopy {
  return briefingsCopy(useI18n().locale)
}
