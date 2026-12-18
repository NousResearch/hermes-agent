import { RU_NOUN } from '@/i18n/ru_plural'

import type { PortalBranchCopy } from './portal-branch-copy'

export const zh: PortalBranchCopy = {
    moreBranches: count => `还有 ${count} 个分支`,
    branchOf: parentTitle => `分支自 ${parentTitle}`,
    branchedFrom: { before: '分支自 ', after: '' },
    openParentChat: parentTitle => `打开父对话：${parentTitle}`,
    untitledChat: '未命名对话'
  }

export const zhHant: PortalBranchCopy = {
    moreBranches: count => `還有 ${count} 個分支`,
    branchOf: parentTitle => `分支自 ${parentTitle}`,
    branchedFrom: { before: '分支自 ', after: '' },
    openParentChat: parentTitle => `開啟父對話：${parentTitle}`,
    untitledChat: '未命名對話'
  }

export const ja: PortalBranchCopy = {
    moreBranches: count => `他 ${count} 件のブランチ`,
    branchOf: parentTitle => `${parentTitle} から分岐`,
    branchedFrom: { before: '', after: ' から分岐' },
    openParentChat: parentTitle => `親チャットを開く: ${parentTitle}`,
    untitledChat: '無題のチャット'
  }

export const ar: PortalBranchCopy = {
    moreBranches: count => {
      if (count === 1) {
        return 'فرع إضافي واحد'
      }

      if (count === 2) {
        return 'فرعان إضافيان'
      }

      return count % 100 >= 3 && count % 100 <= 10 ? `${count} فروع إضافية` : `${count} فرعًا إضافيًا`
    },
    branchOf: parentTitle => `متفرّع من ${parentTitle}`,
    branchedFrom: { before: 'متفرّع من ', after: '' },
    openParentChat: parentTitle => `فتح المحادثة الأصلية: ${parentTitle}`,
    untitledChat: 'محادثة بدون عنوان'
  }

export const ru: PortalBranchCopy = {
    moreBranches: count => `Ещё ${count} ${RU_NOUN(count, 'ветка', 'ветки', 'веток')}`,
    branchOf: parentTitle => `ответвление от ${parentTitle}`,
    branchedFrom: { before: 'Ответвление от ', after: '' },
    openParentChat: parentTitle => `Открыть исходный чат: ${parentTitle}`,
    untitledChat: 'Чат без названия'
  }

export const fr: PortalBranchCopy = {
    moreBranches: count => (count === 1 ? '1 autre branche' : `${count} autres branches`),
    branchOf: parentTitle => `branche de ${parentTitle}`,
    branchedFrom: { before: 'Dérivé de ', after: '' },
    openParentChat: parentTitle => `Ouvrir la discussion parente : ${parentTitle}`,
    untitledChat: 'Discussion sans titre'
  }

export const de: PortalBranchCopy = {
    moreBranches: count => (count === 1 ? '1 weiterer Branch' : `${count} weitere Branches`),
    branchOf: parentTitle => `Branch von ${parentTitle}`,
    branchedFrom: { before: 'Abgezweigt von ', after: '' },
    openParentChat: parentTitle => `Übergeordneten Chat öffnen: ${parentTitle}`,
    untitledChat: 'Unbenannter Chat'
  }

export const es: PortalBranchCopy = {
    moreBranches: count => (count === 1 ? '1 rama más' : `${count} ramas más`),
    branchOf: parentTitle => `rama de ${parentTitle}`,
    branchedFrom: { before: 'Ramificado desde ', after: '' },
    openParentChat: parentTitle => `Abrir el chat principal: ${parentTitle}`,
    untitledChat: 'Chat sin título'
  }
