import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

const en = {
  notice: 'Some updates may be missing from this chat. Reloading its history failed.',
  reload: 'Reload history',
  reloading: 'Reloading…'
}

type TileHistoryGapCopy = { [Key in keyof typeof en]: string }

const copy = {
  en,
  fr: {
    notice: 'Des mises à jour peuvent manquer dans cette discussion. Le rechargement de son historique a échoué.',
    reload: 'Recharger l’historique',
    reloading: 'Rechargement…'
  },
  de: {
    notice: 'In diesem Chat fehlen möglicherweise Aktualisierungen. Der Verlauf konnte nicht neu geladen werden.',
    reload: 'Verlauf neu laden',
    reloading: 'Wird neu geladen…'
  },
  es: {
    notice: 'Puede que falten actualizaciones en este chat. No se pudo recargar su historial.',
    reload: 'Recargar historial',
    reloading: 'Recargando…'
  },
  ja: {
    notice: 'このチャットには一部の更新が欠けている可能性があります。履歴を再読み込みできませんでした。',
    reload: '履歴を再読み込み',
    reloading: '再読み込み中…'
  },
  zh: {
    notice: '此对话可能缺少部分更新。重新加载历史记录失败。',
    reload: '重新加载历史记录',
    reloading: '正在重新加载…'
  },
  'zh-hant': {
    notice: '此對話可能缺少部分更新。重新載入歷史記錄失敗。',
    reload: '重新載入歷史記錄',
    reloading: '正在重新載入…'
  },
  ru: {
    notice: 'В этом чате могут отсутствовать обновления. Не удалось перезагрузить историю.',
    reload: 'Перезагрузить историю',
    reloading: 'Перезагрузка…'
  },
  ar: {
    notice: 'قد تكون بعض التحديثات مفقودة من هذه المحادثة. تعذّرت إعادة تحميل سجلها.',
    reload: 'إعادة تحميل السجل',
    reloading: 'جارٍ إعادة التحميل…'
  }
} satisfies Record<BundledLocale, TileHistoryGapCopy>

export const tileHistoryGapCopy = redesignCopy('tileHistoryGap', copy)

export function useTileHistoryGapCopy(): TileHistoryGapCopy {
  const { locale } = useI18n()

  return tileHistoryGapCopy(locale)
}
