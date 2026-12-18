import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'

/** Branched chat sidebar & transcript copy across all 9 bundled desktop locales. */
export interface PortalBranchCopy {
  /** Overflow button under a parent chat with > 2 branches ("3 more branches"). */
  moreBranches: (count: number) => string
  /** Spoken qualifier on a nested branch row: "branch of <parent title>". */
  branchOf: (parentTitle: string) => string
  /** Inline fork boundary label wrapping the parent chat title button. */
  branchedFrom: { before: string; after: string }
  /** Accessible label for clicking the parent chat title in the fork marker. */
  openParentChat: (parentTitle: string) => string
  /** Fallback when a parent session carries no title yet. */
  untitledChat: string
}
const en: PortalBranchCopy = {
    moreBranches: count => (count === 1 ? '1 more branch' : `${count} more branches`),
    branchOf: parentTitle => `branch of ${parentTitle}`,
    branchedFrom: { before: 'Branched from ', after: '' },
    openParentChat: parentTitle => `Open parent chat: ${parentTitle}`,
    untitledChat: 'Untitled chat'
  }
async function loadPortalBranchCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<PortalBranchCopy> {
  const mod = await import('./portal-branch-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const portalBranchCopyFor = redesignCopyLazy('portalBranch', en, loadPortalBranchCopyLocale)

export function usePortalBranchCopy(): PortalBranchCopy {
  return portalBranchCopyFor(useI18n().locale)
}
