import { type BundledLocale, isBundledLocale, useI18n } from '@/i18n'
import { RU_NOUN } from '@/i18n/ru_plural'

/** Branched chat sidebar & transcript copy across all 9 bundled desktop locales. */
export interface PortalBranchCopy {
  /** Overflow button under a parent chat with > 2 branches ("3 more branches"). */
  moreBranches: (count: number) => string
  /** Inline fork boundary label wrapping the parent chat title button. */
  branchedFrom: { before: string; after: string }
  /** Accessible label for clicking the parent chat title in the fork marker. */
  openParentChat: (parentTitle: string) => string
  /** Fallback when a parent session carries no title yet. */
  untitledChat: string
}

const COPY: Record<BundledLocale, PortalBranchCopy> = {
  en: {
    moreBranches: count => (count === 1 ? '1 more branch' : `${count} more branches`),
    branchedFrom: { before: 'Branched from ', after: '' },
    openParentChat: parentTitle => `Open parent chat: ${parentTitle}`,
    untitledChat: 'Untitled chat'
  },
  zh: {
    moreBranches: count => `还有 ${count} 个分支`,
    branchedFrom: { before: '分支自 ', after: '' },
    openParentChat: parentTitle => `打开父对话：${parentTitle}`,
    untitledChat: '未命名对话'
  },
  'zh-hant': {
    moreBranches: count => `還有 ${count} 個分支`,
    branchedFrom: { before: '分支自 ', after: '' },
    openParentChat: parentTitle => `開啟父對話：${parentTitle}`,
    untitledChat: '未命名對話'
  },
  ja: {
    moreBranches: count => `他 ${count} 件のブランチ`,
    branchedFrom: { before: '', after: ' から分岐' },
    openParentChat: parentTitle => `親チャットを開く: ${parentTitle}`,
    untitledChat: '無題のチャット'
  },
  ar: {
    moreBranches: count => {
      if (count === 1) {
        return 'فرع إضافي واحد'
      }

      if (count === 2) {
        return 'فرعان إضافيان'
      }

      return count % 100 >= 3 && count % 100 <= 10 ? `${count} فروع إضافية` : `${count} فرعًا إضافيًا`
    },
    branchedFrom: { before: 'متفرّع من ', after: '' },
    openParentChat: parentTitle => `فتح المحادثة الأصلية: ${parentTitle}`,
    untitledChat: 'محادثة بدون عنوان'
  },
  ru: {
    moreBranches: count => `Ещё ${count} ${RU_NOUN(count, 'ветка', 'ветки', 'веток')}`,
    branchedFrom: { before: 'Ответвление от ', after: '' },
    openParentChat: parentTitle => `Открыть исходный чат: ${parentTitle}`,
    untitledChat: 'Чат без названия'
  },
  fr: {
    moreBranches: count => (count === 1 ? '1 autre branche' : `${count} autres branches`),
    branchedFrom: { before: 'Dérivé de ', after: '' },
    openParentChat: parentTitle => `Ouvrir la discussion parente : ${parentTitle}`,
    untitledChat: 'Discussion sans titre'
  },
  de: {
    moreBranches: count => (count === 1 ? '1 weiterer Branch' : `${count} weitere Branches`),
    branchedFrom: { before: 'Abgezweigt von ', after: '' },
    openParentChat: parentTitle => `Übergeordneten Chat öffnen: ${parentTitle}`,
    untitledChat: 'Unbenannter Chat'
  },
  es: {
    moreBranches: count => (count === 1 ? '1 rama más' : `${count} ramas más`),
    branchedFrom: { before: 'Ramificado desde ', after: '' },
    openParentChat: parentTitle => `Abrir el chat principal: ${parentTitle}`,
    untitledChat: 'Chat sin título'
  }
}

export function portalBranchCopyFor(locale: string): PortalBranchCopy {
  return isBundledLocale(locale) ? COPY[locale] : COPY.en
}

export function usePortalBranchCopy(): PortalBranchCopy {
  return portalBranchCopyFor(useI18n().locale)
}
