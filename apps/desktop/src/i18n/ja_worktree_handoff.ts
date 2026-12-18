import type { WorktreeHandoffCopy } from './types_worktree_handoff'

export const jaWorktreeHandoff: WorktreeHandoffCopy = {
  moveToMain: '作業をメインのチェックアウトへ移す',
  moveBack: name => `作業を ${name} に戻す`,
  titleToMain: '作業をメインのチェックアウトへ移す',
  description: (branch, to) =>
    `${branch} を未コミットの変更ごと ${to} にチェックアウトし、このチャットもそこへ移します。移動元のフォルダーはクリーンな状態になります。`,
  thisCommit: 'このコミット',
  ahead: count => `${count} 件のコミットが先行`,
  changes: count => `${count} 件の未コミットの変更も一緒に移ります`,
  noChanges: '未コミットの変更はありません',
  stagedKept: 'ステージ済みの変更はステージされたまま移ります。',
  ignoredStay: '無視されたファイル（.env やビルド出力など）は元の場所に残ります。',
  status: { added: '新規', deleted: '削除', modified: '変更', untracked: '未追跡' },
  checking: '両方のチェックアウトを確認しています…',
  checkFailed: 'チェックアウトを確認できませんでした',
  move: '作業を移す',
  moving: '移動中…',
  blockDestinationDirty: where =>
    `${where} に未コミットの変更があります。そちらでコミットするか stash してから、もう一度移してください。何も変更していません。`,
  blockOverlap: paths => `両方で変更されています: ${paths}`,
  blockOperation: (where, operation) => `${where} で ${operation} が進行中です。先に完了するか中止してください。`,
  blockHandoffRunning:
    '別の Hermes ウィンドウがこのリポジトリで作業を移動中です。終わるのを待ってから、もう一度お試しください。何も変更されていません。',
  blockLocked: where => `${where} で Git が使用中です（index.lock）。終わるのを待ってから、もう一度お試しください。`,
  blockDifferentRepo: 'これらのフォルダーは別々のリポジトリに属しています。',
  blockSameCheckout: 'このチャットはすでにそのチェックアウトで作業しています。',
  blockNoCommit: 'このチェックアウトにはまだコミットがありません。',
  blockBusyChat: 'これらのフォルダーのどちらかで、まだチャットが作業中です。終わるまでお待ちください。',
  movedTitle: '作業を移しました',
  movedBody: (branch, to) => `${branch} とその変更は ${to} に移りました。`,
  unwoundTitle: '何も移動していません',
  unwoundBody: reason => `移動に失敗したため、両方のチェックアウトを元に戻しました。${reason}`,
  unwindFailedTitle: '移動が途中で止まりました',
  unwindFailedBody: (ref, where) =>
    `作業は ${ref} に保存されています。${where} に戻すには次を実行してください: git restore --source=${ref} --worktree -- .`,
  rebindFailedTitle: '作業を元に戻しました',
  rebindFailedBody: 'チャットのフォルダーを切り替えられなかったため、作業を元の場所に戻しました。',
  returnFailedTitle: '作業を元に戻せませんでした',
  returnFailedBody: (where, reason) =>
    `チャットのフォルダーを切り替えられず、作業を元に戻すこともできませんでした。作業は ${where} に残っています。${reason}`,
  seedToggle: '未コミットの変更を持っていく',
  seedHint: 'チェックしたファイルを新しいワークツリーにコピーします。このチェックアウトは変更されません。',
  seedUntrackedHint: '新しいファイルはチェックしたときだけコピーされます。無視されたファイルはコピーされません。',
  seedNone: 'このチェックアウトに未コミットの変更はありません。',
  seedCount: (selected, total) => `${total} 件中 ${selected} 件のファイル`,
  seedConflict: 'チェックした変更がこのベースにきれいに適用できないため、ワークツリーは作成されませんでした。'
}
