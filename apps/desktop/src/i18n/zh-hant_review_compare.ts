import type { ReviewCompareCopy } from './types_review_compare'

export const zhHantReviewCompare: ReviewCompareCopy = {
  menu: '比較…',
  pastTurns: '先前的輪次',
  noTurns: '此資料夾尚未記錄任何輪次',
  turnNotRecorded: prompt => `${prompt}（未記錄）`,
  untitledTurn: '沒有提示的輪次',
  chooseBase: '分支、標籤或提交…',
  refLabel: '比較對象',
  refPlaceholder: 'release/1.2、v2.0 或某個提交',
  modeMergeBase: '此分支從它分出的位置',
  modeCommit: '就是這個提交',
  compare: '比較',
  cancel: '取消',
  errorInvalid: '請輸入分支、標籤或提交的名稱。',
  errorUnknown: ref => `沒有名為 ${ref} 的分支、標籤或提交。`,
  errorUnrelated: ref => `${ref} 與此分支沒有共同歷史。`,
  pinnedTurn: prompt => `輪次：${prompt}`,
  pinnedTarget: (ref, sha) => `自 ${ref}（${sha}）以來`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: '唯讀',
  committedDuringTurn: '包含本輪期間產生的提交。',
  changedBeforeTurn: '本輪開始前有檔案在代理程式之外被修改；這些修改不會顯示。',
  movedSameBase: (ref, target) => `${ref} 已移動到 ${target}；比較基點不變。`,
  movedNewBase: (ref, sha) => `${ref} 已移動；其基點現在會是 ${sha}。仍顯示固定的基點。`,
  refGone: ref => `${ref} 已無法解析。仍顯示固定的基點。`,
  useNewBase: '使用新基點',
  unavailable: '此範圍已無法使用：git 已清理其快照。不會顯示其他內容來代替。',
  clear: '清除比較',
  askReview: '請代理程式審查',
  askReviewPrompt: (repo, base, head, what) =>
    `請審查 ${repo} 中的${what}：從 ${base} 到 ${head} 的變更（git diff ${base} ${head}）。唯讀：不要修改任何檔案。標準：`
}
