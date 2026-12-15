import type { ReviewCompareCopy } from './types_review_compare'

export const zhReviewCompare: ReviewCompareCopy = {
  menu: '比较…',
  pastTurns: '之前的轮次',
  noTurns: '此文件夹尚未记录任何轮次',
  turnNotRecorded: prompt => `${prompt}（未记录）`,
  untitledTurn: '没有提示的轮次',
  chooseBase: '分支、标签或提交…',
  refLabel: '比较对象',
  refPlaceholder: 'release/1.2、v2.0 或某个提交',
  modeMergeBase: '此分支从它分出的位置',
  modeCommit: '就是这个提交',
  compare: '比较',
  cancel: '取消',
  errorInvalid: '请输入分支、标签或提交的名称。',
  errorUnknown: ref => `没有名为 ${ref} 的分支、标签或提交。`,
  errorUnrelated: ref => `${ref} 与此分支没有共同历史。`,
  pinnedTurn: prompt => `轮次：${prompt}`,
  pinnedTarget: (ref, sha) => `自 ${ref}（${sha}）以来`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: '只读',
  committedDuringTurn: '包含本轮期间产生的提交。',
  changedBeforeTurn: '本轮开始前有文件在智能体之外被修改；这些修改不会显示。',
  movedSameBase: (ref, target) => `${ref} 已移动到 ${target}；比较基点不变。`,
  movedNewBase: (ref, sha) => `${ref} 已移动；其基点现在会是 ${sha}。仍显示固定的基点。`,
  refGone: ref => `${ref} 已无法解析。仍显示固定的基点。`,
  useNewBase: '使用新基点',
  unavailable: '此范围已不可用：git 已清理其快照。不会显示其他内容来代替。',
  clear: '清除比较',
  askReview: '请智能体审查',
  askReviewPrompt: (repo, base, head, what) =>
    `请审查 ${repo} 中的${what}：从 ${base} 到 ${head} 的更改（git diff ${base} ${head}）。只读：不要修改任何文件。标准：`
}
