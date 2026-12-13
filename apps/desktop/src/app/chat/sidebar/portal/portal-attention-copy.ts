import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** Sidebar section and filter labels. Working reuses the status filter's label. */
const copy = {
  en: {
    active: 'Active',
    owners: 'Devices and agents',
    recent: 'Limit Active to the last 3 days',
    toggle: 'Active and Working sections'
  },
  fr: {
    active: 'Actives',
    owners: 'Appareils et agents',
    recent: 'Limiter les actives aux 3 derniers jours',
    toggle: 'Sections Actives et En cours'
  },
  de: {
    active: 'Aktiv',
    owners: 'Geräte und Agenten',
    recent: 'Aktiv auf die letzten 3 Tage begrenzen',
    toggle: 'Bereiche Aktiv und In Arbeit'
  },
  es: {
    active: 'Activos',
    owners: 'Dispositivos y agentes',
    recent: 'Limitar Activos a los últimos 3 días',
    toggle: 'Secciones Activos y Trabajando'
  },
  zh: { active: '活跃', owners: '设备和智能体', recent: '仅显示最近 3 天的活跃聊天', toggle: '活跃与运行中分区' },
  'zh-hant': {
    active: '活躍',
    owners: '裝置與代理程式',
    recent: '僅顯示最近 3 天的活躍聊天',
    toggle: '活躍與運作中分區'
  },
  ja: {
    active: 'アクティブ',
    owners: 'デバイスとエージェント',
    recent: 'アクティブを過去3日間に限定',
    toggle: 'アクティブと実行中のセクション'
  },
  ru: {
    active: 'Активные',
    owners: 'Устройства и агенты',
    recent: 'Активные только за последние 3 дня',
    toggle: 'Разделы «Активные» и «В работе»'
  },
  ar: {
    active: 'نشطة',
    owners: 'الأجهزة والوكلاء',
    recent: 'قصر المحادثات النشطة على آخر 3 أيام',
    toggle: 'قسما النشطة وقيد العمل'
  }
} satisfies Record<BundledLocale, { active: string; owners: string; recent: string; toggle: string }>

export const portalAttentionCopy = redesignCopy('portalAttention', copy)

export function usePortalAttentionCopy() {
  return portalAttentionCopy(useI18n().locale)
}
