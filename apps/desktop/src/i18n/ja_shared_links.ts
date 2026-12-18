import type { Translations } from './types'

// Settings → Sessions → Shared links: chats published with a sharing plugin.
export const jaSharedLinks: Translations['settings']['sessions']['sharedLinks'] = {
  title: '共有リンク',
  intro:
    'このエージェントが共有プラグインで公開したチャットです。「取り消す」は公開コピーを削除します。「忘れる」はこの一覧から記録を消すだけで、リンクは引き続き開けます。',
  emptyTitle: '共有リンクはありません',
  emptyDesc: '/share（Session Share プラグイン）で共有したチャットがここに表示されます。',
  unsupported: 'この Hermes はまだ共有リンクを一覧できません。ここで管理するには更新してください。',
  failedLoad: '共有リンクを読み込めませんでした',
  selectAll: '有効なリンクをすべて選択',
  revoke: '取り消す',
  retry: '再試行',
  retryFailed: '失敗分を再試行',
  check: '確認',
  checkFailed: 'リンクを確認できませんでした',
  forget: '忘れる',
  forgetTitle: 'この記録を忘れますか？',
  forgetBody: '忘れるのはこの一覧だけです。リンクを知っている人は引き続き開けます。',
  forgetFailed: '記録を忘れられませんでした',
  revokeFailed: 'リンクを取り消せませんでした',
  recipientCopies: 'すでにリンクを開いた人はコピーを保存している可能性があり、取り消してもそれは削除できません。',
  statusShared: '共有中',
  statusRevoked: '取り消し済み',
  verifiedLive: 'リンクは開けます',
  verifiedGone: 'リンクはもう開けません',
  audienceLink: 'リンクを知っている全員',
  revokeConfirmTitle: n => `共有リンク ${n} 件を取り消しますか？`,
  revokeSelected: n => `${n} 件を取り消す`,
  revokedCount: n => `${n} 件のリンクを取り消しました。`,
  partialFailure: (failed, total) =>
    `${total} 件中 ${failed} 件を取り消せませんでした。まだ共有中です。サービスに接続できるようになったら再試行してください。`,
  lastError: message => `前回の試行は失敗しました: ${message}`,
  chats: n => `チャット ${n} 件`,
  select: id => `${id} を選択`
}
