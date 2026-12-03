import { type BundledLocale, isBundledLocale } from '@/i18n'

export interface DensityFilterStripCopy {
  groupLabel: string
  all: string
  needsAttention: string
  active: string
  unread: string
}

const COPY: Record<BundledLocale, DensityFilterStripCopy> = {
  en: {
    groupLabel: 'Quick session filters',
    all: 'All',
    needsAttention: 'Attention',
    active: 'Active',
    unread: 'Unread'
  },
  zh: {
    groupLabel: '快速会话筛选',
    all: '全部',
    needsAttention: '待处理',
    active: '运行中',
    unread: '未读'
  },
  'zh-hant': {
    groupLabel: '快速工作階段篩選',
    all: '全部',
    needsAttention: '待處理',
    active: '執行中',
    unread: '未讀'
  },
  ja: {
    groupLabel: 'クイックセッションフィルター',
    all: 'すべて',
    needsAttention: '要対応',
    active: '実行中',
    unread: '未読'
  },
  ar: {
    groupLabel: 'تصفية سريعة للمحادثات',
    all: 'الكل',
    needsAttention: 'يتطلب انتباهًا',
    active: 'نشط',
    unread: 'غير مقروء'
  },
  ru: {
    groupLabel: 'Быстрый фильтр сессий',
    all: 'Все',
    needsAttention: 'Внимание',
    active: 'Активные',
    unread: 'Непрочит.'
  },
  fr: {
    groupLabel: 'Filtres rapides des sessions',
    all: 'Tout',
    needsAttention: 'Attention',
    active: 'Actives',
    unread: 'Non lues'
  },
  de: {
    groupLabel: 'Schnellfilter für Sitzungen',
    all: 'Alle',
    needsAttention: 'Achtung',
    active: 'Aktiv',
    unread: 'Ungelesen'
  },
  es: {
    groupLabel: 'Filtros rápidos de sesiones',
    all: 'Todo',
    needsAttention: 'Atención',
    active: 'Activas',
    unread: 'Sin leer'
  }
}

export function densityFilterStripCopy(locale: string): DensityFilterStripCopy {
  return COPY[isBundledLocale(locale) ? locale : 'en']
}
