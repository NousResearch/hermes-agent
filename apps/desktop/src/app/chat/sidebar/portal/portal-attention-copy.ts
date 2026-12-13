import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** Sidebar section and filter labels. Working reuses the status filter's label. */
interface AttentionCopy {
  active: string
  done: string
  earlier: string
  empty: string
  owners: string
  toggle: string
  undo: string
}

const copy = {
  en: {
    active: 'Your turn',
    done: 'Mark done (archive)',
    earlier: 'Earlier',
    empty: 'You’re all caught up',
    owners: 'Devices and agents',
    toggle: 'Your turn and Working sections',
    undo: 'Undo'
  },
  fr: {
    active: 'À vous',
    done: 'Marquer comme terminé (archiver)',
    earlier: 'Plus tôt',
    empty: 'Vous êtes à jour',
    owners: 'Appareils et agents',
    toggle: 'Sections À vous et En cours',
    undo: 'Annuler'
  },
  de: {
    active: 'Du bist dran',
    done: 'Als erledigt markieren (archivieren)',
    earlier: 'Früher',
    empty: 'Alles erledigt',
    owners: 'Geräte und Agenten',
    toggle: 'Bereiche „Du bist dran“ und „In Arbeit“',
    undo: 'Rückgängig'
  },
  es: {
    active: 'Tu turno',
    done: 'Marcar como terminado (archivar)',
    earlier: 'Anteriores',
    empty: 'Estás al día',
    owners: 'Dispositivos y agentes',
    toggle: 'Secciones Tu turno y Trabajando',
    undo: 'Deshacer'
  },
  zh: {
    active: '轮到你了',
    done: '标为完成（归档）',
    earlier: '更早',
    empty: '已全部处理',
    owners: '设备和智能体',
    toggle: '轮到你了与运行中分区',
    undo: '撤销'
  },
  'zh-hant': {
    active: '輪到你了',
    done: '標記為完成（封存）',
    earlier: '更早',
    empty: '已全部處理',
    owners: '裝置與代理程式',
    toggle: '輪到你了與運作中分區',
    undo: '復原'
  },
  ja: {
    active: 'あなたの番',
    done: '完了にする（アーカイブ）',
    earlier: '以前',
    empty: 'すべて対応済みです',
    owners: 'デバイスとエージェント',
    toggle: '「あなたの番」と「実行中」のセクション',
    undo: '元に戻す'
  },
  ru: {
    active: 'Ваш ход',
    done: 'Отметить как завершённый (архивировать)',
    earlier: 'Ранее',
    empty: 'Всё готово',
    owners: 'Устройства и агенты',
    toggle: 'Разделы «Ваш ход» и «В работе»',
    undo: 'Отменить'
  },
  ar: {
    active: 'دورك',
    done: 'تحديد كمكتملة (أرشفة)',
    earlier: 'سابقًا',
    empty: 'أنت على اطّلاع بكل جديد',
    owners: 'الأجهزة والوكلاء',
    toggle: 'قسما دورك وقيد العمل',
    undo: 'تراجع'
  }
} satisfies Record<BundledLocale, AttentionCopy>

export const portalAttentionCopy = redesignCopy('portalAttention', copy)

export function usePortalAttentionCopy() {
  return portalAttentionCopy(useI18n().locale)
}
