import type { ReviewCompareCopy } from './types_review_compare'

export const ruReviewCompare: ReviewCompareCopy = {
  menu: 'Сравнить…',
  pastTurns: 'Прошлые ходы',
  noTurns: 'В этой папке пока нет записанных ходов',
  turnNotRecorded: prompt => `${prompt} (не записан)`,
  untitledTurn: 'Ход без запроса',
  chooseBase: 'Ветка, тег или коммит…',
  refLabel: 'Сравнить с',
  refPlaceholder: 'release/1.2, v2.0 или коммит',
  modeMergeBase: 'Место, где эта ветка от неё отошла',
  modeCommit: 'Именно этот коммит',
  compare: 'Сравнить',
  cancel: 'Отмена',
  errorInvalid: 'Введите имя ветки, тега или коммита.',
  errorUnknown: ref => `Нет ветки, тега или коммита с именем ${ref}.`,
  errorUnrelated: ref => `У ${ref} нет общей истории с этой веткой.`,
  pinnedTurn: prompt => `Ход: ${prompt}`,
  pinnedTarget: (ref, sha) => `С ${ref} (${sha})`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: 'Только чтение',
  committedDuringTurn: 'Включает коммиты, сделанные во время этого хода.',
  changedBeforeTurn: 'До начала этого хода файлы менялись вне агента; эти изменения не показаны.',
  movedSameBase: (ref, target) => `${ref} теперь указывает на ${target}; база сравнения не изменилась.`,
  movedNewBase: (ref, sha) => `${ref} сдвинулась; её база теперь была бы ${sha}. Показывается закреплённая база.`,
  refGone: ref => `${ref} больше не разрешается. Показывается закреплённая база.`,
  useNewBase: 'Использовать новую базу',
  unavailable: 'Этот диапазон больше недоступен: git удалил его снимок. Ничего другого вместо него не показывается.',
  clear: 'Сбросить сравнение',
  askReview: 'Попросить агента о ревью',
  askReviewPrompt: (repo, base, head, what) =>
    `Проверь ${what} в ${repo}: изменения с ${base} по ${head} (git diff ${base} ${head}). Только чтение: не изменяй файлы. Критерии: `
}
