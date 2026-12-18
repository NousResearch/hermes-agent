import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const jaPublish: TranslationOverride<Translations['preview']['publish']> = {
  button: '公開',
  tip: '選んだ公開範囲でこのアプリを公開',
  title: 'このアプリを公開',
  description:
    '開ける人を選びます。インストール済みのホストが制御できる公開範囲だけを選べます。それ以外はこのコンピューター上の非公開プレビューのままです。',
  loading: 'インストール済みの公開ホストを確認しています…',
  loadFailed: r => `公開状態を確認できませんでした: ${r}`,
  noHost:
    '公開ホストがインストールされていないため、このコンピューターから何も送信されません。ここで非公開プレビューのままです。',
  audienceLegend: '開ける人',
  audiences: {
    only_me: '自分のみ',
    named_people: '指定した人',
    organization: '自分の組織',
    public: 'リンクを知っている全員'
  },
  enforcedBy: h => `${h} が制御`,
  notEnforced: 'この公開範囲を制御できるホストがありません',
  hostLegend: 'ホスト',
  viewersLabel: '開ける人',
  viewersPlaceholder: 'name@example.com, other@example.com',
  disclosure: (f, s, d, h) => `${d} から ${f} 個のファイル（${s}）を ${h} にアップロードします。`,
  publish: '公開',
  releaseUpdate: '同じリンクに更新を公開',
  working: '処理中…',
  checkStatus: '状態を確認',
  withdraw: '公開を取り下げ',
  liveBadge: '公開中',
  draftBadge: '未公開の変更',
  withdrawnBadge: '取り下げ済み',
  recordLine: (h, r, a) => `${h} · リビジョン ${r} · ${a}`,
  viewersLine: v => `${v} と共有`,
  draftNote: r => `公開後に編集されています。リンクはまだリビジョン ${r} を配信しています。`,
  withdrawnNote: 'ホストが配信停止を確認しました。ファイルは変更されていません。',
  lastError: m => `前回の試行に失敗しました: ${m}`
}
