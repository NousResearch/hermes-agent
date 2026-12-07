import type { ReviewContextCopy } from './types_review_context'

export const ruReviewContext: ReviewContextCopy = {
  scopeUncommitted: 'Незакоммиченные',
  scopeBranch: 'Ветка',
  scopeLastTurn: 'Последний ход',
  readOnlyScope: 'Режим только для чтения — индексация, откат и коммит доступны только для «Незакоммиченные»',
  turnDiffLabel: 'Diff хода · Только чтение',
  readOnlyTurnDiff: 'Diff хода только для чтения — зафиксирован по правкам этого хода',
  returnToChatFolder: 'Вернуться к папке чата',
  switchRepo: 'Переключить репозиторий'
}
