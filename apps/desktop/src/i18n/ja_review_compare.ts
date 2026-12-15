import type { ReviewCompareCopy } from './types_review_compare'

export const jaReviewCompare: ReviewCompareCopy = {
  menu: '比較…',
  pastTurns: '過去のターン',
  noTurns: 'このフォルダーではまだターンが記録されていません',
  turnNotRecorded: prompt => `${prompt}（未記録）`,
  untitledTurn: 'プロンプトのないターン',
  chooseBase: 'ブランチ、タグ、コミット…',
  refLabel: '比較対象',
  refPlaceholder: 'release/1.2、v2.0、またはコミット',
  modeMergeBase: 'このブランチが分岐した地点',
  modeCommit: 'そのコミットそのもの',
  compare: '比較',
  cancel: 'キャンセル',
  errorInvalid: 'ブランチ、タグ、またはコミットの名前を入力してください。',
  errorUnknown: ref => `${ref} という名前のブランチ、タグ、コミットはありません。`,
  errorUnrelated: ref => `${ref} はこのブランチと共通の履歴がありません。`,
  pinnedTurn: prompt => `ターン: ${prompt}`,
  pinnedTarget: (ref, sha) => `${ref}（${sha}）以降`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: '読み取り専用',
  committedDuringTurn: 'このターン中に作成されたコミットを含みます。',
  changedBeforeTurn: 'このターンの開始前にエージェント以外がファイルを変更しました。その変更は表示されません。',
  movedSameBase: (ref, target) => `${ref} は ${target} に移動しました。比較の基点は変わりません。`,
  movedNewBase: (ref, sha) => `${ref} が移動しました。基点は現在 ${sha} になります。固定した基点のまま表示しています。`,
  refGone: ref => `${ref} を解決できなくなりました。固定した基点のまま表示しています。`,
  useNewBase: '新しい基点を使う',
  unavailable: 'この範囲は利用できなくなりました。git がスナップショットを整理しました。代わりのものは表示しません。',
  clear: '比較を解除',
  askReview: 'エージェントにレビューを依頼',
  askReviewPrompt: (repo, base, head, what) =>
    `${repo} の${what}をレビューしてください: ${base} から ${head} までの変更 (git diff ${base} ${head})。読み取り専用: ファイルは変更しないでください。基準: `
}
