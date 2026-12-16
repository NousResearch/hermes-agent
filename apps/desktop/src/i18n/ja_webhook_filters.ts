import type { WebhookFiltersCopy } from './types_webhook_filters'

export const jaWebhookFilters: WebhookFiltersCopy = {
  title: 'フィルター',
  hint: 'すべてのフィルターに一致したイベントだけが実行を開始します。空欄ならすべて受け付けます。',
  slackStarter: '特定の作成者の Slack ルートメッセージ',
  add: 'フィルターを追加',
  remove: 'フィルターを削除',
  field: 'フィールド',
  check: '条件',
  value: '値',
  sample: 'サンプルイベント',
  preview: 'サンプルでテスト',
  previewHint: '実際のイベントと同じフィルター判定を、伏せ字のサンプルで実行します。スクリプト・エージェント・ツールは実行されず、何も保存されません。',
  previewFailed: 'フィルターをプレビューできませんでした',
  previewTimeout: '正規表現の確認に時間がかかりすぎました。より単純なパターンをお試しください。',
  previewBusy: '他のプレビューを実行中です。少し待ってからもう一度お試しください。',
  updateRequired: 'フィルターを保存するには、このバックエンドの Hermes を更新してください。サブスクリプションは作成されていません。',
  wouldRun: 'フィルターに一致',
  wouldIgnore: 'フィルターに不一致',
  count: (n: number) => `フィルター ${n} 件`,
  fields: {
    author: '作成者（ユーザー ID）',
    channel: 'チャンネル',
    thread: '親スレッド',
    type: 'イベント種別'
  },
  ops: {
    contains: 'を含む',
    equals: 'と等しい',
    exists: 'がある',
    missing: 'がない',
    not_equals: 'と等しくない',
    regex: '正規表現に一致'
  },
  samples: {
    noAuthor: '作成者のないメッセージ',
    reply: 'スレッドの返信',
    root: 'ルートメッセージ'
  },
  reasons: {
    field_present: '不一致: サンプルにこのフィールドがありますが、ない必要があります',
    group_failed: '不一致: グループ条件を満たしていません',
    invalid: '不一致: フィルターが不完全です',
    matched: '一致',
    missing_field: '不一致: サンプルにこのフィールドの値がありません',
    not_previewable: 'プレビュー対象外: この条件はディスク上のファイルを読みます',
    value_mismatch: '不一致: 値が異なります'
  }
}
